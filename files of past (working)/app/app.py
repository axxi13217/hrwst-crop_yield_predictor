import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --- Page Configuration ---
st.set_page_config(
    page_title="YieldShield Analytics",
    page_icon="🌾",
    layout="wide"
)

# --- Load Resources ---
@st.cache_resource
def load_resources():
    try:
        model = joblib.load('rice_yield_model.pkl')
        states = joblib.load('states_list.pkl')
        seasons = joblib.load('seasons_list.pkl')
        # Load data for historical comparison
        df = pd.read_csv('cleaned_yield_data.csv')
        return model, states, seasons, df
    except FileNotFoundError:
        st.error("Critical files not found. Please run data_cleaner.py and yield_model.py first.")
        return None, None, None, None

model, states, seasons, df = load_resources()

# --- Sidebar Inputs ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2674/2674436.png", width=80)
st.sidebar.title("YieldShield Config")

if model:
    selected_state = st.sidebar.selectbox("Select Region (State)", states)
    selected_season = st.sidebar.selectbox("Select Season", seasons)
    
    # Get historical averages for this state/season to set smart defaults
    state_data = df[(df['State'] == selected_state) & (df['Season'] == selected_season)]
    avg_rain = state_data['Annual_Rainfall'].mean() if not state_data.empty else 1000.0
    
    # Sliders for "What-If" Analysis
    st.sidebar.subheader("Climate Scenario")
    rainfall_input = st.sidebar.slider(
        "Projected Annual Rainfall (mm)", 
        min_value=0.0, 
        max_value=5000.0, 
        value=float(avg_rain)
    )
    
    # Deviation is calculated based on the input vs historical average
    rain_deviation = ((rainfall_input - avg_rain) / avg_rain) * 100
    st.sidebar.metric("Rainfall Deviation", f"{rain_deviation:.1f}%", delta_color="inverse")

    # --- Main Dashboard ---
    st.title("🌾 YieldShield: Agrarian Risk & Payout Simulator")
    st.markdown("### Predictive Modeling for Parametric Insurance")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # 1. PREDICTION ENGINE
        # Create input dataframe matching the model's training format
        input_data = pd.DataFrame({
            'State': [selected_state],
            'Year': [2025], # Dummy year for prediction
            'Season': [selected_season],
            'Annual_Rainfall': [rainfall_input],
            'Rainfall_Deviation': [rain_deviation]
        })
        
        # Make Prediction
        predicted_yield = model.predict(input_data)[0]
        
        # Display Big Numbers
        st.info(f"**Forecast for {selected_state} ({selected_season})**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Yield", f"{predicted_yield:.0f} kg/ha")
        
        # Historical Comparison
        avg_hist_yield = state_data['Yield'].mean()
        yield_change = ((predicted_yield - avg_hist_yield) / avg_hist_yield) * 100
        c2.metric("vs Historical Avg", f"{avg_hist_yield:.0f} kg/ha", f"{yield_change:.1f}%")
        
        # Risk Logic
        risk_level = "LOW"
        risk_color = "green"
        if yield_change < -10:
            risk_level = "MODERATE"
            risk_color = "orange"
        if yield_change < -20:
            risk_level = "CRITICAL"
            risk_color = "red"
            
        c3.markdown(f"**Risk Level:** :{risk_color}[**{risk_level}**]")

    with col2:
        # 2. PARAMETRIC INSURANCE SIMULATOR
        st.write("### 🛡️ Payout Simulator")
        st.caption("Parametric triggers activate when yield drops below threshold.")
        
        # User sets their insurance contract terms
        trigger_yield = st.number_input("Yield Threshold (kg/ha)", value=int(avg_hist_yield * 0.8))
        sum_insured = st.number_input("Sum Insured (₹)", value=100000)
        
        # Payout Logic
        payout = 0
        if predicted_yield < trigger_yield:
            shortfall_pct = (trigger_yield - predicted_yield) / trigger_yield
            payout = sum_insured * shortfall_pct
            st.error(f"⚠️ PAYOUT TRIGGERED")
            st.metric("Estimated Payout", f"₹{payout:,.2f}")
        else:
            st.success("✅ No Payout Triggered")
            st.metric("Estimated Payout", "₹0.00")

    st.divider()
    
    # 3. VISUALIZATION (Historical Context)
    st.subheader(f"Historical Yield Trends: {selected_state}")
    
    if not state_data.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(data=state_data, x='Year', y='Yield', marker='o', ax=ax, label="Actual Yield")
        
        # Add the prediction point
        ax.scatter(2025, predicted_yield, color='red', s=100, zorder=5, label="2025 Forecast")
        
        # Add the trigger line
        ax.axhline(y=trigger_yield, color='orange', linestyle='--', label="Ins. Trigger")
        
        ax.set_title(f"Yield History vs. Forecast")
        ax.legend()
        st.pyplot(fig)
    else:
        st.warning("Not enough historical data to plot trends.")

else:
    st.warning("Model loading failed.")

#   **How to Run It**
#   1.  Save the file as `app.py`.
#   2.  Ensure `rice_yield_model.pkl`, `states_list.pkl`, `seasons_list.pkl`, and `cleaned_yield_data.csv` are in the same folder.
#   3.  In your terminal: streamlit run app.py 

