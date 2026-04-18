"""
╔══════════════════════════════════════════════════════════════╗
║        AQUAH-CC: Intelligence Suite API                      ║
║        PI-AtGRU + Real-Time Data + Gemini Advisory          ║
║        FastAPI Production Server                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import openmeteo_requests
import requests_cache
import requests
from google import genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta
from retry_requests import retry
import warnings

warnings.filterwarnings("ignore")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
LAT, LON      = 34.0837, 74.7973
SEQ_LEN       = 30
FORECAST_DAYS = 7
WARMUP_DAYS   = 80


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "PI_AtGRU_Best_Model.pth")
SCALER_X_PATH = os.path.join(BASE_DIR, "final_scaler_x.pkl")
SCALER_Y_PATH = os.path.join(BASE_DIR, "final_scaler_y.pkl")
GEMINI_KEY    = os.getenv("GEMINI_API_KEY", "")

FEATURES = [
    'pr', 'pr_lag1', 'pr_lag3', 'soil_storage', 'snow_storage',
    'tmean', 'sfcwind', 'rsds', 'hurs', 'PET', 'wetness',
    'sin_doy', 'cos_doy', 'Q_lag1'
]
IDX_PR    = 0
IDX_Q_LAG = 13

# =====================================================================
# 2. FASTAPI APP SETUP
# =====================================================================
app = FastAPI(
    title="AQUAH-CC Intelligence Suite",
    description="Real-time Jhelum River flow forecast + Crop Advisory API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# 3. PI-AtGRU MODEL ARCHITECTURE
# =====================================================================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return torch.sum(weights * x, dim=1)

class PublicationPINN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gru       = nn.GRU(input_dim, 128, num_layers=2, batch_first=True, dropout=0.3)
        self.attention = AttentionLayer(128)
        self.fc        = nn.Sequential(
            nn.Linear(130, 64), nn.ELU(), nn.Dropout(0.2),
            nn.Linear(64, 32),  nn.ELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _  = self.gru(x)
        attn    = self.attention(out)
        skip    = x[:, -1, [IDX_PR, IDX_Q_LAG]]
        return self.fc(torch.cat([attn, skip], dim=1))

# =====================================================================
# 4. CROP DATABASE
# =====================================================================
CROP_DB = {
    "Kharif (Jun-Oct)": {
        "Rice":       dict(flow_min=80,  flow_opt=120, t_min=22, t_max=35, ph=(5.5,7.0), textures=["Clay","Loam","Heavy Clay"], tolerance="High",   note="High water demand"),
        "Maize":      dict(flow_min=50,  flow_opt=80,  t_min=18, t_max=32, ph=(5.8,7.5), textures=["Loam","Sandy Loam","Clay"], tolerance="Medium", note="Avoid waterlogging"),
        "Soybean":    dict(flow_min=45,  flow_opt=75,  t_min=20, t_max=30, ph=(6.0,7.0), textures=["Loam","Sandy Loam"],        tolerance="Medium", note="Nitrogen-fixing"),
    },
    "Rabi (Nov-Mar)": {
        "Wheat":      dict(flow_min=40,  flow_opt=70,  t_min=10, t_max=25, ph=(6.0,7.5), textures=["Loam","Clay","Sandy Loam"], tolerance="Low",    note="Kashmir's staple"),
        "Mustard":    dict(flow_min=30,  flow_opt=55,  t_min=12, t_max=28, ph=(5.8,7.5), textures=["Sandy Loam","Loam"],        tolerance="Low",    note="Drought-tolerant"),
        "Potato":     dict(flow_min=35,  flow_opt=65,  t_min=8,  t_max=20, ph=(5.0,6.5), textures=["Sandy Loam","Loam"],        tolerance="Low",    note="Sensitive to rot"),
    },
    "Zaid (Apr-May)": {
        "Vegetables": dict(flow_min=35,  flow_opt=65,  t_min=18, t_max=32, ph=(6.0,7.0), textures=["Loam","Sandy Loam"],        tolerance="Low",    note="Short-season crops"),
        "Fodder":     dict(flow_min=30,  flow_opt=55,  t_min=15, t_max=35, ph=(5.5,7.5), textures=["Loam","Sandy Loam","Clay","Sandy"], tolerance="High", note="Highly resilient"),
    }
}

# =====================================================================
# 5. DATA FETCHING
# =====================================================================
def fetch_soil_data(lat: float, lon: float) -> dict:
    """Fetch real soil properties from ISRIC SoilGrids API."""
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    try:
        r = requests.get(url, params={
            "lon": lon, "lat": lat,
            "property": ["phh2o", "clay", "sand", "soc", "bdod"],
            "depth": "0-5cm", "value": "mean"
        }, timeout=20)
        r.raise_for_status()
        raw = {l["name"]: l["depths"][0]["values"]["mean"] for l in r.json()["properties"]["layers"]}
        soil = {
            "ph":             (raw.get("phh2o") or 65)  / 10,
            "clay_pct":       (raw.get("clay")  or 250) / 10,
            "sand_pct":       (raw.get("sand")  or 350) / 10,
            "organic_carbon": (raw.get("soc")   or 150) / 10,
            "bulk_density":   (raw.get("bdod")  or 135) / 100,
        }
        c, s = soil["clay_pct"], soil["sand_pct"]
        if   c > 40:              soil["texture"] = "Heavy Clay"
        elif c > 27:              soil["texture"] = "Clay"
        elif s > 70:              soil["texture"] = "Sandy"
        elif c > 18 and s < 55:  soil["texture"] = "Loam"
        else:                     soil["texture"] = "Sandy Loam"
        return soil
    except Exception:
        return {"ph": 6.5, "clay_pct": 25.0, "sand_pct": 35.0,
                "organic_carbon": 15.0, "bulk_density": 1.35, "texture": "Loam"}


def fetch_meteorology(past_days: int, forecast_days: int) -> pd.DataFrame:
    """Fetch weather data from Open-Meteo (cached 1 hr)."""
    cache_session  = requests_cache.CachedSession(".cache", expire_after=3600)
    retry_session  = retry(cache_session, retries=5, backoff_factor=0.2)
    om             = openmeteo_requests.Client(session=retry_session)
    resp           = om.weather_api("https://api.open-meteo.com/v1/forecast", params={
        "latitude":  LAT, "longitude": LON,
        "daily": [
            "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "wind_speed_10m_max",
            "shortwave_radiation_sum", "relative_humidity_2m_max"
        ],
        "past_days": past_days, "forecast_days": forecast_days,
        "timezone":  "Asia/Kolkata"
    })[0].Daily()

    start = pd.to_datetime(resp.Time(), unit="s", utc=True) \
              .tz_convert("Asia/Kolkata").tz_localize(None)
    idx   = pd.date_range(start=start, periods=past_days + forecast_days, freq="D")

    df = pd.DataFrame({
        "tasmax": resp.Variables(0).ValuesAsNumpy(),
        "tasmin": resp.Variables(1).ValuesAsNumpy(),
        "pr":     resp.Variables(2).ValuesAsNumpy(),
        "sfcwind":resp.Variables(3).ValuesAsNumpy(),
        "rsds":   resp.Variables(4).ValuesAsNumpy() / 1e6,
        "hurs":   resp.Variables(5).ValuesAsNumpy(),
    }, index=idx)
    return df


def fetch_glofas_history(lat: float, lon: float, days: int) -> pd.DataFrame:
    """Fetch observed river discharge from GloFAS via Open-Meteo Flood API."""
    om  = openmeteo_requests.Client()
    end = datetime.now() - timedelta(days=5)
    start = end - timedelta(days=days)
    try:
        resp = om.weather_api("https://flood-api.open-meteo.com/v1/flood", params={
            "latitude": lat, "longitude": lon, "daily": "river_discharge",
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date":   end.strftime("%Y-%m-%d"),
        })[0].Daily()
        discharge = resp.Variables(0).ValuesAsNumpy()
        start_dt  = pd.to_datetime(resp.Time(), unit="s", utc=True).tz_localize(None)
        idx       = pd.date_range(start=start_dt, periods=len(discharge), freq="D")
        return pd.DataFrame({"Q_obs": discharge}, index=idx).dropna()
    except Exception:
        return pd.DataFrame(columns=["Q_obs"])

# =====================================================================
# 6. FEATURE ENGINEERING
# =====================================================================
def _calc_pet(tmax: np.ndarray, tmin: np.ndarray, dates) -> np.ndarray:
    doy   = pd.to_datetime(dates).dayofyear
    lat_r = np.deg2rad(LAT)
    dr    = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    decl  = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws    = np.arccos(np.clip(-np.tan(lat_r) * np.tan(decl), -1, 1))
    Ra    = 37.6 * dr * (ws * np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.sin(ws))
    tmean  = (tmax + tmin) / 2
    trange = np.maximum(tmax - tmin, 0.1)
    return 0.0023 * Ra * (tmean + 17.8) * np.sqrt(trange)


def engineer_features(met_df: pd.DataFrame, q_series=None) -> pd.DataFrame:
    df              = met_df.copy()
    df["pr"]        = df["pr"].clip(lower=0)
    df["tmean"]     = (df["tasmax"] + df["tasmin"]) / 2
    df["pr_lag1"]   = df["pr"].shift(1)
    df["pr_lag3"]   = df["pr"].rolling(3).sum()
    df["soil_storage"] = df["pr"].rolling(14).sum()
    df["snow_storage"] = np.maximum(0, -df["tmean"])
    df["PET"]       = _calc_pet(df["tasmax"].values, df["tasmin"].values, df.index)
    df["wetness"]   = df["pr"].rolling(30).sum() / (df["PET"] + 1)
    doy             = df.index.dayofyear
    df["sin_doy"]   = np.sin(2 * np.pi * doy / 365)
    df["cos_doy"]   = np.cos(2 * np.pi * doy / 365)
    df["Q_lag1"]    = q_series.reindex(df.index).ffill() if q_series is not None else np.nan
    return df.ffill().fillna(0)

# =====================================================================
# 7. FORECASTING ENGINE
# =====================================================================
def run_forecast(model, sx, sy, feat_df: pd.DataFrame, forecast_start) -> list:
    device     = next(model.parameters()).device
    feat_array = feat_df[FEATURES].values.copy()
    y_mean     = torch.tensor(sy.mean_,  dtype=torch.float32)
    y_std      = torch.tensor(sy.scale_, dtype=torch.float32)

    forecast_dates = feat_df.index[feat_df.index >= forecast_start][:FORECAST_DAYS]
    results, prev_q = [], None

    for date in forecast_dates:
        curr_idx = feat_df.index.get_loc(date)
        if prev_q is not None:
            feat_array[curr_idx, IDX_Q_LAG] = prev_q

        seq   = feat_array[curr_idx - SEQ_LEN: curr_idx]
        seq_s = sx.transform(seq)
        X     = torch.tensor(seq_s[np.newaxis], dtype=torch.float32).to(device)

        with torch.no_grad():
            pred_log = model(X)
            pred_q   = torch.expm1(pred_log * y_std + y_mean).item()

        pred_q = float(np.clip(pred_q, 0.0, 800.0))
        prev_q = pred_q
        results.append({"date": str(date.date()), "flow_m3s": round(pred_q, 2)})

    return results

# =====================================================================
# 8. CROP SCORING
# =====================================================================
def _score_crop(crop_info: dict, avg_flow: float, avg_temp: float,
                soil: dict, flood_risk: str) -> tuple:
    limits = []

    # Flow (40 pts)
    f_min, f_opt = crop_info["flow_min"], crop_info["flow_opt"]
    if avg_flow < f_min:
        flow_score = 0; limits.append("Low flow")
    elif avg_flow >= f_opt:
        flow_score = 40
    else:
        flow_score = 40 * (avg_flow - f_min) / (f_opt - f_min)

    # Temperature (20 pts)
    t_min, t_max = crop_info["t_min"], crop_info["t_max"]
    if t_min <= avg_temp <= t_max:
        temp_score = 20
    else:
        gap = min(abs(avg_temp - t_min), abs(avg_temp - t_max))
        temp_score = max(0, 20 - gap * 3)
        if temp_score < 10: limits.append("Temp mismatch")

    # pH (15 pts) & Texture (15 pts)
    ph_score  = 15 if crop_info["ph"][0] <= soil.get("ph", 6.5) <= crop_info["ph"][1] else 5
    tex_score = 15 if soil.get("texture", "Loam") in crop_info["textures"] else 5
    if tex_score < 10: limits.append("Texture mismatch")

    # Organic Carbon bonus (10 pts)
    oc_score  = min(10, soil.get("organic_carbon", 15) / 2)

    raw = flow_score + temp_score + ph_score + tex_score + oc_score

    # Flood penalty
    tol = crop_info.get("tolerance", "Medium")
    if flood_risk == "HIGH":
        if tol == "High":   raw *= 0.90; limits.append("High flow (Tolerated)")
        elif tol == "Medium": raw *= 0.65; limits.append("Flood risk")
        else:               raw *= 0.40; limits.append("Severe flood risk")
    elif flood_risk == "MODERATE":
        if tol == "Medium": raw *= 0.85
        elif tol == "Low":  raw *= 0.70; limits.append("Moderate flood risk")

    label = ("Excellent" if raw >= 80 else "Good" if raw >= 60
             else "Marginal" if raw >= 40 else "Poor")
    return round(min(100, raw), 1), label, limits


def build_crop_advisory(forecasts: list, soil: dict, avg_temp: float) -> dict:
    flows      = [f["flow_m3s"] for f in forecasts]
    avg_flow   = float(np.mean(flows))
    max_jump   = max(abs(flows[i] - flows[i-1]) for i in range(1, len(flows)))
    max_flow   = max(flows)
    flood_risk = ("HIGH"     if max_jump > 80 or max_flow > 350 else
                  "MODERATE" if max_jump > 40 or max_flow > 220 else "LOW")

    advisory = {}
    for season, crops in CROP_DB.items():
        advisory[season] = {}
        for crop, info in crops.items():
            score, label, limits = _score_crop(info, avg_flow, avg_temp, soil, flood_risk)
            advisory[season][crop] = {
                "score":      score,
                "rating":     label,
                "note":       info["note"],
                "constraints": limits,
            }

    return advisory, avg_flow, flood_risk

# =====================================================================
# 9. GEMINI AI ADVISORY
# =====================================================================
def generate_ai_advisory(avg_flow: float, flood_risk: str, advisory: dict,
                         soil: dict, avg_temp: float) -> str:
    if not GEMINI_KEY:
        return "AI advisory unavailable: GEMINI_API_KEY not set."
    try:
        client = genai.Client(api_key=GEMINI_KEY)

        # Build top crops summary
        top_crops = []
        for season, crops in advisory.items():
            for crop, info in crops.items():
                top_crops.append((info["score"], crop, season, info["rating"]))
        top_crops.sort(reverse=True)
        crop_summary = "; ".join(f"{c} ({s}): {r}" for _, c, s, r in top_crops[:5])

        prompt = f"""
You are an expert hydrologist and agronomist specializing in the Kashmir Valley / Jhelum Basin.

HYDROLOGICAL DATA:
- Predicted 7-day average river flow: {avg_flow:.1f} m³/s
- Flood Risk Level: {flood_risk}
- Average Temperature: {avg_temp:.1f}°C

SOIL CONDITIONS (Srinagar region):
- Texture: {soil.get('texture', 'Loam')}
- pH: {soil.get('ph', 6.5):.1f}
- Organic Carbon: {soil.get('organic_carbon', 15):.1f} g/kg

TOP CROP SUITABILITY SCORES (out of 100):
{crop_summary}

Task: Write a concise, actionable 3-paragraph advisory for Jhelum Basin farmers.
"""

        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"AI advisory generation failed: {str(e)}"

# =====================================================================
# 10. MODEL & SCALER — LOADED AT STARTUP
# =====================================================================
# =====================================================================
# 10. MODEL & SCALER — LOADED AT STARTUP (FIXED)
# =====================================================================
_model, _sx, _sy = None, None, None

MODEL_URL = os.getenv("MODEL_URL")
SCALER_X_URL = os.getenv("SCALER_X_URL")
SCALER_Y_URL = os.getenv("SCALER_Y_URL")

def download_file(url, path):
    print(f"🔗 Downloading from: {url}")
    try:
        r = requests.get(url, timeout=60)
        print(f"Status: {r.status_code}")

        if r.status_code != 200:
            print(f"❌ Failed to download {path}")
            return False

        with open(path, "wb") as f:
            f.write(r.content)

        print(f"✅ Saved: {path}")
        return True

    except Exception as e:
        print(f"❌ Error downloading {path}: {e}")
        return False


@app.on_event("startup")
def load_assets():
    global _model, _sx, _sy

    print("🚀 Starting model setup...")

    # Download files if missing
    if not os.path.exists(MODEL_PATH):
        download_file(MODEL_URL, MODEL_PATH)

    if not os.path.exists(SCALER_X_PATH):
        download_file(SCALER_X_URL, SCALER_X_PATH)

    if not os.path.exists(SCALER_Y_PATH):
        download_file(SCALER_Y_URL, SCALER_Y_PATH)

    # Check files
    print("📂 Checking files...")
    print("Model exists:", os.path.exists(MODEL_PATH))
    print("Scaler X exists:", os.path.exists(SCALER_X_PATH))
    print("Scaler Y exists:", os.path.exists(SCALER_Y_PATH))

    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model file missing")

        if not os.path.exists(SCALER_X_PATH):
            raise FileNotFoundError("Scaler X missing")

        if not os.path.exists(SCALER_Y_PATH):
            raise FileNotFoundError("Scaler Y missing")

        _sx = joblib.load(SCALER_X_PATH)
        _sy = joblib.load(SCALER_Y_PATH)

        _model = PublicationPINN(len(FEATURES))
        _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        _model.eval()

        print("✅ MODEL LOADED SUCCESSFULLY")

    except Exception as e:
        print(f"❌ MODEL LOAD FAILED: {e}")
        _model = None
# =====================================================================
# 11. API ENDPOINTS
# =====================================================================

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "AQUAH-CC Intelligence Suite",
        "version": "2.0.0",
        "status":  "online",
        "endpoints": ["/full_report", "/weather", "/soil", "/forecast", "/crop_advisory", "/docs"]
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "model_loaded": _model is not None, "timestamp": datetime.now().isoformat()}


@app.get("/weather", tags=["Data"])
def get_weather():
    """Fetch latest Open-Meteo weather data for Srinagar."""
    try:
        df = fetch_meteorology(past_days=7, forecast_days=7)
        records = df.reset_index().rename(columns={"index": "date"})
        records["date"] = records["date"].astype(str)
        return {"source": "Open-Meteo", "location": {"lat": LAT, "lon": LON}, "data": records.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Weather fetch failed: {e}")


@app.get("/soil", tags=["Data"])
def get_soil():
    """Fetch soil properties from ISRIC SoilGrids for Srinagar."""
    try:
        soil = fetch_soil_data(LAT, LON)
        return {"source": "ISRIC SoilGrids", "location": {"lat": LAT, "lon": LON}, "soil": soil}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Soil fetch failed: {e}")


@app.get("/forecast", tags=["Prediction"])
def get_forecast():
    """Run PI-AtGRU 7-day river flow forecast using real-time data."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check model file paths.")
    try:
        met_df    = fetch_meteorology(WARMUP_DAYS, FORECAST_DAYS)
        glofas_df = fetch_glofas_history(LAT, LON, WARMUP_DAYS + 10)
        q_series  = glofas_df["Q_obs"] if not glofas_df.empty else None
        feat_df   = engineer_features(met_df, q_series)

        q_seed = glofas_df["Q_obs"].iloc[-1] if not glofas_df.empty else 45.0
        feat_df["Q_lag1"] = feat_df["Q_lag1"].replace(0, q_seed)

        forecast_start = pd.Timestamp((datetime.now() + timedelta(days=1)).date())
        forecasts      = run_forecast(_model, _sx, _sy, feat_df, forecast_start)
        avg_flow       = round(float(np.mean([f["flow_m3s"] for f in forecasts])), 2)
        max_flow       = max(f["flow_m3s"] for f in forecasts)
        risk           = ("HIGH"     if max_flow > 350 else
                          "MODERATE" if max_flow > 220 else "LOW")

        return {
            "model":      "PI-AtGRU",
            "forecast":   forecasts,
            "summary":    {"avg_flow_m3s": avg_flow, "max_flow_m3s": max_flow, "flood_risk": risk}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/crop_advisory", tags=["Advisory"])
def get_crop_advisory():
    """Generate crop suitability scores for current hydrological conditions."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        met_df    = fetch_meteorology(WARMUP_DAYS, FORECAST_DAYS)
        glofas_df = fetch_glofas_history(LAT, LON, WARMUP_DAYS + 10)
        q_series  = glofas_df["Q_obs"] if not glofas_df.empty else None
        feat_df   = engineer_features(met_df, q_series)

        q_seed = glofas_df["Q_obs"].iloc[-1] if not glofas_df.empty else 45.0
        feat_df["Q_lag1"] = feat_df["Q_lag1"].replace(0, q_seed)

        forecast_start = pd.Timestamp((datetime.now() + timedelta(days=1)).date())
        forecasts      = run_forecast(_model, _sx, _sy, feat_df, forecast_start)
        soil           = fetch_soil_data(LAT, LON)

        f_dates  = pd.DatetimeIndex([f["date"] for f in forecasts])
        avg_temp = float(met_df.loc[met_df.index.isin(f_dates), "tasmax"].mean())

        advisory, avg_flow, flood_risk = build_crop_advisory(forecasts, soil, avg_temp)

        return {
            "avg_flow_m3s": round(avg_flow, 2),
            "flood_risk":   flood_risk,
            "avg_temp_c":   round(avg_temp, 1),
            "soil":         soil,
            "advisory":     advisory
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/full_report", tags=["Advisory"])
def get_full_report():
    """
    Master endpoint — fetches all data, runs PI-AtGRU forecast,
    scores all crops, and generates a Gemini AI advisory.
    Response time: ~15-30 seconds (real-time data + inference + LLM).
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        # Step 1: Fetch all data
        met_df    = fetch_meteorology(WARMUP_DAYS, FORECAST_DAYS)
        glofas_df = fetch_glofas_history(LAT, LON, WARMUP_DAYS + 10)
        soil      = fetch_soil_data(LAT, LON)

        # Step 2: Engineer features
        q_series = glofas_df["Q_obs"] if not glofas_df.empty else None
        feat_df  = engineer_features(met_df, q_series)
        q_seed   = glofas_df["Q_obs"].iloc[-1] if not glofas_df.empty else 45.0
        feat_df["Q_lag1"] = feat_df["Q_lag1"].replace(0, q_seed)

        # Step 3: Run forecast
        forecast_start = pd.Timestamp((datetime.now() + timedelta(days=1)).date())
        forecasts      = run_forecast(_model, _sx, _sy, feat_df, forecast_start)

        # Step 4: Temperature for forecast window
        f_dates  = pd.DatetimeIndex([f["date"] for f in forecasts])
        avg_temp = float(met_df.loc[met_df.index.isin(f_dates), "tasmax"].mean())

        # Step 5: Crop advisory
        advisory, avg_flow, flood_risk = build_crop_advisory(forecasts, soil, avg_temp)

        # Step 6: Gemini AI narrative
        ai_text = generate_ai_advisory(avg_flow, flood_risk, advisory, soil, avg_temp)

        return {
            "generated_at": datetime.now().isoformat(),
            "location":     {"lat": LAT, "lon": LON, "name": "Srinagar, J&K"},
            "hydrology": {
                "forecast":     forecasts,
                "avg_flow_m3s": round(avg_flow, 2),
                "max_flow_m3s": round(max(f["flow_m3s"] for f in forecasts), 2),
                "flood_risk":   flood_risk,
            },
            "meteorology": {
                "avg_temp_c": round(avg_temp, 1),
            },
            "soil":          soil,
            "agriculture":   advisory,
            "ai_advisory":   ai_text,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
