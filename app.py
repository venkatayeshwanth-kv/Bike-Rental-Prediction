"""Interactive Streamlit interface for the bike rental demand model.

Place best_bike_rental_model.pkl beside this file, install requirements.txt,
and start the app with: streamlit run app.py
"""
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_bike_rental_model.pkl"
FEATURE_COLUMNS = [
    "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos",
]
SEASONS = ["springer", "summer", "fall", "winter"]
WEATHER_OPTIONS = ["Clear", "Mist", "Light Snow", "Heavy Rain"]

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
  --ink: #102a43;
  --muted: #52677d;
  --teal: #12b8a6;
  --blue: #2264a8;
  --line: rgba(27, 68, 99, .13);
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse at 90% 0%, rgba(18,184,166,.10), transparent 35%),
    linear-gradient(180deg, #f5f9fc 0%, #eef4f8 100%);
}
.block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #102a43, #163d59); }
[data-testid="stSidebar"] * { color: #f4f8fb; }
.hero {
  position: relative; overflow: hidden; padding: 2rem 2.2rem; margin-bottom: 1.25rem;
  border-radius: 24px; color: white;
  background: linear-gradient(118deg, #102a43 0%, #15547a 60%, #117c83 100%);
  box-shadow: 0 16px 40px rgba(16,42,67,.16);
}
.hero:after {
  content: ""; position: absolute; right: -45px; top: -95px; width: 290px; height: 290px;
  border: 1px solid rgba(255,255,255,.17); border-radius: 50%;
  box-shadow: 0 0 0 34px rgba(255,255,255,.035), 0 0 0 72px rgba(255,255,255,.025);
}
.hero-kicker { color: #8de7dc; text-transform: uppercase; letter-spacing: .17em; font-size: .76rem; font-weight: 800; }
.hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.15rem); line-height: 1.08; margin: .45rem 0 .65rem; }
.hero p { color: #e2f0f5; max-width: 760px; font-size: 1.05rem; margin: 0; }
.pill-row { display: flex; gap: .55rem; flex-wrap: wrap; margin-top: 1.2rem; }
.pill { border: 1px solid rgba(255,255,255,.25); background: rgba(255,255,255,.11); border-radius: 999px; padding: .35rem .72rem; color: white; font-size: .82rem; }
.section-heading { color: var(--ink); font-size: 1.25rem; font-weight: 800; margin: .5rem 0 .2rem; }
.section-help { color: var(--muted); font-size: .9rem; margin: 0 0 .7rem; }
[data-testid="stForm"] {
  background: rgba(255,255,255,.9); border: 1px solid var(--line); border-radius: 20px;
  padding: 1.35rem 1.5rem 1rem; box-shadow: 0 10px 30px rgba(26,58,83,.06);
}
[data-testid="stForm"] label p { font-weight: 650; color: #193b56; }
[data-testid="stSlider"] [data-baseweb="slider"] { padding-top: .2rem; }
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  border: 0; border-radius: 12px; min-height: 3rem; padding: .55rem 1.2rem;
  color: white; font-weight: 750; letter-spacing: .01em;
  background: linear-gradient(110deg, #087f8c, #13aa98);
  box-shadow: 0 8px 18px rgba(12,143,145,.2); transition: transform .16s ease, box-shadow .16s ease;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-2px); box-shadow: 0 11px 23px rgba(12,143,145,.28); color: white;
}
[data-testid="stMetric"] {
  background: white; border: 1px solid var(--line); border-radius: 16px;
  padding: 1rem 1.1rem; box-shadow: 0 8px 22px rgba(26,58,83,.05);
}
[data-testid="stMetricLabel"] { color: #52677d; font-weight: 650; }
[data-testid="stMetricValue"] { color: #0c777e; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: rgba(255,255,255,.8); }
div[data-testid="stAlert"] { border-radius: 14px; }
footer { visibility: hidden; }
@media (max-width: 700px) { .hero { padding: 1.5rem; } .block-container { padding-top: 1rem; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path: str):
    """Load the fitted preprocessing and LightGBM pipeline once per session."""
    return joblib.load(model_path)


st.markdown("""
<div class="hero">
  <div class="hero-kicker">Bike-share operations | hourly forecast</div>
  <h1>Bike Rental Demand Predictor</h1>
  <p>Explore how calendar conditions and weather shape hourly rental demand, then generate an estimate with the project's tuned LightGBM pipeline.</p>
  <div class="pill-row">
    <span class="pill">14 model features</span>
    <span class="pill">Time-aware training split</span>
    <span class="pill">Prediction target: total rentals</span>
  </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🚲 Forecast guide")
    st.markdown(
        "Set a date and hour, select the season and weather, and enter normalized "
        "weather readings. Submit to estimate total rentals for that hour."
    )
    st.markdown("---")
    st.markdown("### Model context")
    st.markdown("**Selected model:** LightGBM")
    st.markdown("**Target:** `cnt` - total hourly rentals")
    st.markdown("**Training period:** 2011-2012")
    st.caption("The model is a planning aid. It does not guarantee bike availability.")

if not MODEL_PATH.exists():
    st.error("The trained model file was not found beside app.py.")
    st.info("Run the notebook's model-saving cell and place `best_bike_rental_model.pkl` in this app folder.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("The saved model could not be loaded.")
    st.caption("Install dependencies with `pip install -r requirements.txt`. The artifact was saved with scikit-learn 1.6.1 and requires LightGBM.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

st.markdown('<div class="section-heading">Configure a forecast</div>', unsafe_allow_html=True)
st.markdown('<div class="section-help">Use normalized weather values on the same 0-1 scales as the project dataset.</div>', unsafe_allow_html=True)

with st.form("prediction_inputs"):
    st.markdown("#### 01 / Calendar and time")
    date_col, hour_col, season_col = st.columns([1.25, 1, 1])
    with date_col:
        selected_date = st.date_input(
            "Rental date", value=date(2012, 5, 1), min_value=date(2011, 1, 1),
            help="The notebook's training data covers 2011 and 2012.",
        )
    with hour_col:
        hour = st.slider("Hour of day", min_value=0, max_value=23, value=8, format="%d:00")
    with season_col:
        season = st.selectbox(
            "Season label", SEASONS, index=1,
            help="Uses the source labels, including 'springer'.",
        )
    holiday = st.checkbox("This date is a holiday")

    st.markdown("#### 02 / Weather conditions")
    weather_col, temp_col, feel_col, humidity_col, wind_col = st.columns([1.15, 1, 1, 1, 1])
    with weather_col:
        weather = st.selectbox("Weather", WEATHER_OPTIONS, index=0)
    with temp_col:
        temp = st.slider("Temperature", 0.0, 1.0, 0.50, 0.01, help="Normalized dataset value")
    with feel_col:
        feels_like = st.slider("Feels-like", 0.0, 1.0, 0.48, 0.01, help="Normalized dataset value")
    with humidity_col:
        humidity = st.slider("Humidity", 0.0, 1.0, 0.63, 0.01, help="Normalized dataset value")
    with wind_col:
        windspeed = st.slider("Wind speed", 0.0, 1.0, 0.19, 0.01, help="Normalized dataset value")

    submitted = st.form_submit_button("Generate hourly demand estimate", type="primary", use_container_width=True)

if submitted:
    # The dataset numbers weekdays Sunday=0 through Saturday=6.
    weekday_sunday_zero = (selected_date.weekday() + 1) % 7
    is_working_day = selected_date.weekday() < 5 and not holiday
    input_row = pd.DataFrame([{
        "season": season,
        "yr": selected_date.year,
        "mnth": selected_date.month,
        "hr": hour,
        "holiday": "Yes" if holiday else "No",
        "weekday": weekday_sunday_zero,
        "workingday": "Working Day" if is_working_day else "No work",
        "weathersit": weather,
        "temp": temp,
        "atemp": feels_like,
        "hum": humidity,
        "windspeed": windspeed,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
    }], columns=FEATURE_COLUMNS)

    try:
        prediction = float(model.predict(input_row)[0])
    except Exception as exc:
        st.error("Prediction failed for this input.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    estimate = max(0, int(round(prediction)))
    st.session_state["last_forecast"] = {
        "estimate": estimate,
        "date": selected_date.isoformat(),
        "hour": hour,
        "weather": weather,
        "season": season,
        "input": input_row,
    }

forecast = st.session_state.get("last_forecast")
if forecast:
    st.markdown('<div class="section-heading">Your forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">A model estimate for the submitted calendar and weather conditions.</div>', unsafe_allow_html=True)
    result_col, period_col, weather_result_col = st.columns([1.2, 1, 1])
    result_col.metric("Estimated rentals", f"{forecast['estimate']:,} bikes")
    period_col.metric("Rental period", f"{forecast['hour']:02d}:00", forecast["date"])
    weather_result_col.metric("Conditions", forecast["weather"], forecast["season"])

    observed_max = 977
    st.markdown("**Position relative to the largest hourly count in the training data**")
    st.progress(min(forecast["estimate"] / observed_max, 1.0))
    st.caption("Reference only: 977 was the largest observed hourly count in the project dataset; it is not a station capacity.")
    if date.fromisoformat(forecast["date"]).year not in (2011, 2012):
        st.warning("This date is outside the model's 2011-2012 training period. Treat the estimate as unvalidated.")
    with st.expander("Inspect model input features"):
        st.dataframe(forecast["input"], hide_index=True, use_container_width=True)
else:
    st.markdown("<div class='section-help'>Your result will appear here after you submit a forecast.</div>", unsafe_allow_html=True)

st.divider()
st.caption("Bike Rental Regression project | Estimates support planning and should be reviewed alongside local operating conditions.")
