import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Battery Intelligence", page_icon="🔋", layout="wide")
ROOT = Path(__file__).parent
MODEL = ROOT / "models/best_battery_capacity_model.pkl"
FEATURES = ROOT / "models/feature_names.json"
DATA = ROOT / "data/battery_processed_dataset.csv"
COMPARE = ROOT / "data/model_comparison.csv"
PREDS = ROOT / "data/model_predictions.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap');
.stApp{background:radial-gradient(circle at 10% 0%,#16334b 0%,#07111f 42%,#07111f 100%);color:#edf5ff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
h1,h2,h3{font-family:'Space Grotesk',sans-serif}
[data-testid="stSidebar"]{background:#091727;border-right:1px solid #233b53}
.hero{padding:28px 30px;border:1px solid #29435c;border-radius:22px;background:linear-gradient(120deg,#16334b,#0d1c2e);margin-bottom:20px}
.kicker{color:#42e6c3;font-size:12px;font-weight:700;letter-spacing:2px;text-transform:uppercase}
.hero-title{font-size:36px;font-weight:700;line-height:1.15;margin:9px 0;color:#f5f9ff}
.hero-sub{color:#a9bfd5;font-size:14px}
.metric{background:linear-gradient(145deg,#13263c,#0d1b2b);border:1px solid #29415b;border-radius:17px;padding:18px;min-height:110px}
.m-label{color:#91a9c2;font-size:12px;letter-spacing:1px;text-transform:uppercase}
.m-value{font-size:27px;font-weight:700;color:#f5f9ff;margin-top:8px}
.m-note{font-size:12px;color:#42e6c3}
.stButton>button{background:#42e6c3;color:#06121e;border:0;border-radius:10px;font-weight:700}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return joblib.load(MODEL)

@st.cache_data
def get_df():
    return pd.read_csv(DATA)

missing = [str(p.name) for p in [MODEL, FEATURES, DATA] if not p.exists()]
if missing:
    st.error("Missing required files: " + ", ".join(missing))
    st.markdown("Place the model in **models/** and the processed CSV in **data/**. Check README.md.")
    st.stop()

try:
    model = get_model()
    df = get_df()
    feature_names = json.loads(FEATURES.read_text(encoding="utf-8"))
    comparison = pd.read_csv(COMPARE) if COMPARE.exists() else pd.DataFrame()
    predictions = pd.read_csv(PREDS) if PREDS.exists() else pd.DataFrame()
except Exception as err:
    st.error(f"File loading problem: {err}")
    st.stop()

needed = set(feature_names + ["Battery_ID", "Cycle_Number", "Capacity_Ah"])
if not needed.issubset(df.columns):
    st.error("The processed CSV does not contain all model/dataset columns.")
    st.stop()

def card(label, value, note):
    st.markdown(f'<div class="metric"><div class="m-label">{label}</div><div class="m-value">{value}</div><div class="m-note">{note}</div></div>', unsafe_allow_html=True)

def health(s):
    if s >= 90: return "Excellent"
    if s >= 80: return "Good"
    if s >= 70: return "Moderate"
    return "Degraded"

st.sidebar.markdown("## 🔋 BATTERY INTELLIGENCE")
st.sidebar.caption("NASA battery aging • ML analytics")
page = st.sidebar.radio("DASHBOARD", ["Overview", "Live Prediction", "Battery Analytics", "Model Performance", "Dataset Explorer", "About Project"])
st.sidebar.divider()
st.sidebar.success("Trained model loaded")
st.sidebar.caption(f"{df.Battery_ID.nunique()} batteries · {len(df):,} records")

if page == "Overview":
    st.markdown('<div class="hero"><div class="kicker">AI-powered energy analytics</div><div class="hero-title">Smart Battery<br>Degradation & Capacity Prediction</div><div class="hero-sub">Explore aging trends, state of health, model performance and live capacity estimates from the NASA battery dataset.</div></div>', unsafe_allow_html=True)
    avg_soh = df["SOH_Percentage"].mean() if "SOH_Percentage" in df else np.nan
    c = st.columns(4)
    with c[0]: card("Battery units", str(df.Battery_ID.nunique()), "Selected NASA batteries")
    with c[1]: card("Discharge records", f"{len(df):,}", "Processed cycles")
    with c[2]: card("Mean capacity", f"{df.Capacity_Ah.mean():.3f} Ah", "Across records")
    with c[3]: card("Mean SOH", f"{avg_soh:.1f}%" if pd.notna(avg_soh) else "N/A", "Calculated indicator")
    fig = px.line(df.sort_values("Cycle_Number"), x="Cycle_Number", y="Capacity_Ah", color="Battery_ID", markers=True, template="plotly_dark", title="Capacity degradation by cycle")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=440)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Trend view uses the real processed dataset. Battery aging profiles may differ.")

elif page == "Live Prediction":
    st.title("⚡ Live Battery Capacity Prediction")
    st.write("Adjust the discharge measurements and run the saved model.")
    battery = st.selectbox("Reference battery", sorted(df.Battery_ID.unique()))
    bdf = df[df.Battery_ID == battery]
    initial = float(bdf.Capacity_Ah.iloc[0])
    st.info("For meaningful estimates, keep inputs within the observed dataset ranges. This is an academic prediction, not a safety diagnostic.")
    vals = {}
    cols = st.columns(2)
    for i, name in enumerate(feature_names):
        s = pd.to_numeric(df[name], errors="coerce").dropna()
        lo, hi = float(s.min()), float(s.max())
        default = float(bdf[name].median()) if name in bdf else float(s.median())
        default = min(max(default, lo), hi)
        with cols[i % 2]:
            if hi > lo:
                vals[name] = st.slider(name.replace("_"," "), lo, hi, default, help=f"Observed range {lo:.3f}–{hi:.3f}")
            else:
                vals[name] = st.number_input(name.replace("_"," "), value=default)
    if st.button("Predict Capacity", use_container_width=True):
        inp = pd.DataFrame([vals], columns=feature_names)
        cap = float(model.predict(inp)[0])
        soh = max(0.0, min(120.0, cap / initial * 100))
        out = st.columns(3)
        with out[0]: card("Predicted capacity", f"{cap:.4f} Ah", "Model estimate")
        with out[1]: card("Estimated SOH", f"{soh:.1f}%", "Relative to initial record")
        with out[2]: card("Health category", health(soh), "Illustrative classification")
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=soh, number={"suffix":"%"}, title={"text":"Estimated State of Health"}, gauge={"axis":{"range":[0,100]}, "bar":{"color":"#42e6c3"}, "steps":[{"range":[0,70],"color":"#492d3b"},{"range":[70,80],"color":"#51402a"},{"range":[80,90],"color":"#234353"},{"range":[90,100],"color":"#1d4a43"}]}))
        gauge.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=320)
        st.plotly_chart(gauge,use_container_width=True)
        st.caption("SOH estimate = predicted capacity / first recorded capacity of selected battery × 100. Model error can produce values above 100%.")

elif page == "Battery Analytics":
    st.title("Battery Analytics")
    chosen = st.multiselect("Choose batteries", sorted(df.Battery_ID.unique()), default=sorted(df.Battery_ID.unique()))
    view = df[df.Battery_ID.isin(chosen)]
    a,b = st.columns(2)
    with a:
        f=px.line(view.sort_values("Cycle_Number"),x="Cycle_Number",y="Capacity_Ah",color="Battery_ID",markers=True,template="plotly_dark",title="Capacity vs cycle")
        st.plotly_chart(f,use_container_width=True)
    with b:
        if "SOH_Percentage" in view:
            f=px.line(view.sort_values("Cycle_Number"),x="Cycle_Number",y="SOH_Percentage",color="Battery_ID",markers=True,template="plotly_dark",title="SOH vs cycle")
            st.plotly_chart(f,use_container_width=True)
    a,b=st.columns(2)
    with a:
        if {"Average_Temperature","Capacity_Ah"}.issubset(view.columns):
            f=px.scatter(view,x="Average_Temperature",y="Capacity_Ah",color="Battery_ID",template="plotly_dark",title="Temperature vs capacity")
            st.plotly_chart(f,use_container_width=True)
    with b:
        corr=view.select_dtypes(include=np.number).corr()
        f=px.imshow(corr,text_auto=".2f",color_continuous_scale="Teal",template="plotly_dark",title="Feature correlation")
        st.plotly_chart(f,use_container_width=True)

elif page == "Model Performance":
    st.title("Model Performance")
    if comparison.empty:
        st.warning("model_comparison.csv not found in data folder.")
    else:
        st.dataframe(comparison,use_container_width=True,hide_index=True)
        if "RMSE" in comparison:
            f=px.bar(comparison.sort_values("RMSE"),x="Model",y="RMSE",color="RMSE",color_continuous_scale="Teal",template="plotly_dark",title="RMSE comparison · lower is better")
            st.plotly_chart(f,use_container_width=True)
    if not predictions.empty and {"Actual_Capacity","Predicted_Capacity","Model"}.issubset(predictions.columns):
        selected=st.selectbox("Actual vs predicted model",sorted(predictions.Model.unique()))
        p=predictions[predictions.Model==selected]
        f=px.scatter(p,x="Actual_Capacity",y="Predicted_Capacity",template="plotly_dark",title=f"Actual vs predicted · {selected}")
        st.plotly_chart(f,use_container_width=True)
    st.caption("Scores come from the validation approach in Notebook 2; the small number of battery units limits generalization.")

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    battery=st.selectbox("Filter battery",["All batteries"]+sorted(df.Battery_ID.unique()))
    view=df if battery=="All batteries" else df[df.Battery_ID==battery]
    st.write(f"Showing **{len(view):,} rows**")
    st.dataframe(view,use_container_width=True,height=450)
    st.download_button("Download this view as CSV",view.to_csv(index=False).encode(),file_name="battery_data.csv",mime="text/csv")

else:
    st.title("About the Project")
    st.markdown("""
    ### Smart Battery Degradation and Capacity Prediction Using Machine Learning
    **Problem:** Lithium-ion battery capacity decreases with repeated cycling.

    **Objectives**
    - Analyze discharge-cycle data.
    - Explore capacity, voltage, current and temperature.
    - Calculate State of Health (SOH).
    - Compare regression models using MAE, MSE, RMSE and R².
    - Provide interactive capacity estimation.

    **Technology:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Plotly

    **Dataset:** NASA lithium-ion battery aging data, processed for this academic project.

    **Limitation:** This prototype is for academic demonstration only and is not a certified battery safety or engineering system.
    """)
    st.success("Battery Intelligence Dashboard · Academic project")
