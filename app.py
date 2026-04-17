import streamlit as st
import requests
import pandas as pd
import json

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Drug Prediction Dashboard",
    page_icon="💊",
    layout="wide"
)

# --- Custom CSS for premium look ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 12px 24px;
        font-weight: 600;
        font-size: 16px;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        border-radius: 16px;
        padding: 24px;
        color: white;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .metric-card h3 {
        margin: 0;
        font-size: 14px;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card h1 {
        margin: 8px 0 0 0;
        font-size: 36px;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Drug info cards */
    .drug-card {
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        border-left: 4px solid;
        background: rgba(30, 41, 59, 0.5);
    }
    .drug-card-a { border-left-color: #f472b6; background: linear-gradient(90deg, rgba(244,114,182,0.1), transparent); }
    .drug-card-b { border-left-color: #fb923c; background: linear-gradient(90deg, rgba(251,146,60,0.1), transparent); }
    .drug-card-c { border-left-color: #a78bfa; background: linear-gradient(90deg, rgba(167,139,250,0.1), transparent); }
    .drug-card-x { border-left-color: #38bdf8; background: linear-gradient(90deg, rgba(56,189,248,0.1), transparent); }
    .drug-card-y { border-left-color: #4ade80; background: linear-gradient(90deg, rgba(74,222,128,0.1), transparent); }
    
    /* Predict button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        color: white;
        height: 3em;
        width: 100%;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(37, 99, 235, 0.5);
    }
    
    /* Result card */
    .result-card {
        background: linear-gradient(135deg, #065f46, #047857);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 20px rgba(4, 120, 87, 0.3);
    }
    .result-card h2 {
        margin: 0;
        font-size: 28px;
        font-weight: 700;
    }
    
    /* Header */
    .app-header {
        text-align: center;
        padding: 10px 0 20px 0;
    }
    .app-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .app-header p {
        color: #94a3b8;
        font-size: 1.1rem;
    }
    
    /* Table styling */
    .dataframe {
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div class="app-header">
    <h1>💊 Drug Prediction Platform</h1>
    <p>AI-powered drug classification using patient health metrics</p>
</div>
""", unsafe_allow_html=True)

# Drug information mapping
DRUG_INFO = {
    "drugA": {"name": "Drug A", "color": "#f472b6", "icon": "🔴", "desc": "Typically prescribed for patients with HIGH blood pressure and older age groups."},
    "drugB": {"name": "Drug B", "color": "#fb923c", "icon": "🟠", "desc": "Common for patients with LOW blood pressure in older age groups."},
    "drugC": {"name": "Drug C", "color": "#a78bfa", "icon": "🟣", "desc": "Suited for patients with LOW blood pressure in younger age groups."},
    "drugX": {"name": "Drug X", "color": "#38bdf8", "icon": "🔵", "desc": "General-purpose drug for patients with moderate Na-to-K ratios."},
    "drugY": {"name": "Drug Y", "color": "#4ade80", "icon": "🟢", "desc": "Recommended for patients with HIGH Na-to-K ratios across all profiles."},
}

# --- Tabs ---
tab_predict, tab_dashboard = st.tabs(["🔬 Predict", "📊 Dashboard"])

# =============================================================================
# TAB 1: PREDICTION
# =============================================================================
with tab_predict:
    st.markdown("### Patient Information")
    st.markdown("Fill in the patient details below to predict the suitable drug classification.")
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        age = st.number_input("🎂 Age", min_value=0, max_value=120, value=30, help="Age of the patient")
        sex_map = {"Female": 0, "Male": 1}
        sex_input = st.selectbox("👤 Sex", options=list(sex_map.keys()), help="Biological sex of the patient")
        sex = sex_map[sex_input]
        na_to_k = st.number_input("🧪 Na_to_K Ratio", min_value=0.0, max_value=50.0, value=15.0, step=0.1, help="Sodium to Potassium Ratio in Blood")

    with col2:
        bp_map = {"Low": 0, "Normal": 1, "High": 2}
        bp_input = st.selectbox("💓 Blood Pressure", options=list(bp_map.keys()))
        bp = bp_map[bp_input]
        cholesterol_map = {"Normal": 0, "High": 1}
        chol_input = st.selectbox("🫀 Cholesterol", options=list(cholesterol_map.keys()))
        cholesterol = cholesterol_map[chol_input]

    st.markdown("---")
    
    if st.button("🔬 Predict Drug Formulation", use_container_width=True):
        data = {"Age": age, "Sex": sex, "BP": bp, "Cholesterol": cholesterol, "Na_to_K": na_to_k}
        
        with st.spinner("Analyzing patient records..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=data, timeout=5)
                if response.status_code == 200:
                    prediction = response.json().get("prediction", "Unknown")
                    drug = DRUG_INFO.get(prediction, {"name": prediction, "icon": "💊", "desc": "No description available.", "color": "#94a3b8"})
                    
                    st.markdown("---")
                    
                    col_r1, col_r2 = st.columns([1, 2])
                    with col_r1:
                        st.markdown(f"""
                        <div class="result-card">
                            <p style="font-size: 48px; margin: 0;">{drug['icon']}</p>
                            <h2>{drug['name']}</h2>
                            <p style="margin: 4px 0 0 0; opacity: 0.8;">Recommended</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_r2:
                        st.markdown(f"#### About {drug['name']}")
                        st.info(drug['desc'])
                        st.markdown("**Patient Summary:**")
                        summary_cols = st.columns(5)
                        with summary_cols[0]:
                            st.metric("Age", age)
                        with summary_cols[1]:
                            st.metric("Sex", sex_input)
                        with summary_cols[2]:
                            st.metric("BP", bp_input)
                        with summary_cols[3]:
                            st.metric("Cholesterol", chol_input)
                        with summary_cols[4]:
                            st.metric("Na/K", f"{na_to_k:.1f}")
                    
                    st.balloons()
                else:
                    st.error(f"Prediction Failed: {response.json().get('detail', 'Unknown error from server')}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend server. Is FastAPI running on http://127.0.0.1:8000?")
            except Exception as e:
                st.error(f"❌ An unexpected error occurred: {e}")

# =============================================================================
# TAB 2: DASHBOARD
# =============================================================================
with tab_dashboard:
    st.markdown("### 📊 Prediction Analytics Dashboard")
    st.markdown("Real-time analytics from all predictions made during this session.")
    
    # Refresh button
    col_refresh, col_clear, _ = st.columns([1, 1, 4])
    with col_refresh:
        refresh = st.button("🔄 Refresh Data", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear History", use_container_width=True):
            try:
                requests.delete(f"{API_URL}/history", timeout=3)
                st.success("History cleared!")
                st.rerun()
            except Exception:
                st.error("Could not clear history.")
    
    # Fetch stats and history
    try:
        stats_resp = requests.get(f"{API_URL}/stats", timeout=3)
        history_resp = requests.get(f"{API_URL}/history", timeout=3)
        
        if stats_resp.status_code == 200 and history_resp.status_code == 200:
            stats = stats_resp.json()
            history = history_resp.json()
            total = stats.get("total", 0)
            
            if total == 0:
                st.markdown("---")
                st.markdown("""
                <div style="text-align: center; padding: 60px 20px; color: #64748b;">
                    <p style="font-size: 64px; margin: 0;">📭</p>
                    <h3>No Predictions Yet</h3>
                    <p>Go to the <strong>Predict</strong> tab and make some predictions to see analytics here.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                # --- KPI Metrics Row ---
                st.markdown("---")
                drug_counts = stats.get("drug_counts", {})
                sex_counts = stats.get("sex_counts", {})
                
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Total Predictions</h3>
                        <h1>{total}</h1>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    unique_drugs = len(drug_counts)
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Unique Drugs</h3>
                        <h1>{unique_drugs}</h1>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    avg_age = stats.get("avg_age", 0)
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Avg Patient Age</h3>
                        <h1>{avg_age}</h1>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    most_common = max(drug_counts, key=drug_counts.get) if drug_counts else "N/A"
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Most Predicted</h3>
                        <h1>{most_common.replace('drug', '')}</h1>
                    </div>""", unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # --- Charts Row ---
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    st.markdown("#### 💊 Drug Distribution")
                    drug_df = pd.DataFrame(
                        list(drug_counts.items()),
                        columns=["Drug", "Count"]
                    )
                    drug_df = drug_df.sort_values("Drug")
                    st.bar_chart(drug_df.set_index("Drug"), color="#7c3aed")
                
                with chart_col2:
                    st.markdown("#### 🎂 Average Age by Drug")
                    age_by_drug = stats.get("age_by_drug_avg", {})
                    if age_by_drug:
                        age_df = pd.DataFrame(
                            list(age_by_drug.items()),
                            columns=["Drug", "Avg Age"]
                        )
                        age_df = age_df.sort_values("Drug")
                        st.bar_chart(age_df.set_index("Drug"), color="#f472b6")
                
                # --- Second Charts Row ---
                chart_col3, chart_col4 = st.columns(2)
                
                with chart_col3:
                    st.markdown("#### 🧪 Avg Na/K Ratio by Drug")
                    nak_by_drug = stats.get("nak_by_drug_avg", {})
                    if nak_by_drug:
                        nak_df = pd.DataFrame(
                            list(nak_by_drug.items()),
                            columns=["Drug", "Avg Na/K"]
                        )
                        nak_df = nak_df.sort_values("Drug")
                        st.bar_chart(nak_df.set_index("Drug"), color="#4ade80")
                
                with chart_col4:
                    st.markdown("#### 👤 Gender Distribution")
                    if sex_counts:
                        sex_df = pd.DataFrame(
                            list(sex_counts.items()),
                            columns=["Sex", "Count"]
                        )
                        st.bar_chart(sex_df.set_index("Sex"), color="#fb923c")
                
                # --- Drug Breakdown Cards ---
                st.markdown("---")
                st.markdown("#### 💊 Drug Breakdown")
                
                drug_cols = st.columns(min(len(drug_counts), 5))
                for i, (drug, count) in enumerate(sorted(drug_counts.items())):
                    drug_key = drug.replace("drug", "").lower()
                    info = DRUG_INFO.get(drug, {"icon": "💊", "name": drug, "desc": ""})
                    pct = round(count / total * 100, 1)
                    with drug_cols[i % len(drug_cols)]:
                        st.markdown(f"""
                        <div class="drug-card drug-card-{drug_key}">
                            <span style="font-size: 28px;">{info['icon']}</span>
                            <h4 style="margin: 4px 0;">{info['name']}</h4>
                            <p style="font-size: 24px; font-weight: 700; margin: 0;">{count}</p>
                            <p style="color: #94a3b8; margin: 0;">{pct}% of total</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # --- Prediction History Table ---
                st.markdown("---")
                st.markdown("#### 📋 Prediction History")
                
                history_data = history.get("history", [])
                if history_data:
                    hist_df = pd.DataFrame(history_data)
                    hist_df = hist_df.rename(columns={
                        "timestamp": "Time",
                        "age": "Age",
                        "sex": "Sex",
                        "bp": "Blood Pressure",
                        "cholesterol": "Cholesterol",
                        "na_to_k": "Na/K Ratio",
                        "prediction": "Predicted Drug"
                    })
                    # Show most recent first
                    hist_df = hist_df.iloc[::-1].reset_index(drop=True)
                    hist_df.index = hist_df.index + 1
                    hist_df["Time"] = pd.to_datetime(hist_df["Time"]).dt.strftime("%H:%M:%S")
                    st.dataframe(hist_df, use_container_width=True, height=400)
        else:
            st.error("Failed to fetch data from the API.")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Make sure FastAPI is running on http://127.0.0.1:8000")
    except Exception as e:
        st.error(f"❌ Error loading dashboard: {e}")

# --- Footer ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 10px;">
    <p>💊 Drug Prediction Platform • Powered by Decision Tree ML Model • Built with FastAPI & Streamlit</p>
</div>
""", unsafe_allow_html=True)