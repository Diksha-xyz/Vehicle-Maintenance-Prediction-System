import streamlit as st
import pandas as pd
import joblib

# ------------------------------
# Load trained model and preprocessing objects
# ------------------------------
model = joblib.load("vehicle_maintenance_rf_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("maintenance_label_encoder.pkl")


st.set_page_config(page_title="🚗 Vehicle Maintenance Dashboard", layout="wide")

# Inject CSS for pastel blue background
st.markdown("""
<style>
/* Pastel blue background */
body, .main, .block-container {
    background-color: #d0e7f9;
}

/* Optional: Title color */
h1 {
    color: #03396c;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)



st.title("🚗 Vehicle Maintenance Prediction & Dashboard")

# -----------------------------
# Feature columns
# -----------------------------
feature_columns = [
    "Odometer_km", "Engine_RPM", "Vehicle_Speed_kmph", "Fuel_Consumption_L_per_100km",
    "Engine_Temp_C", "Oil_Pressure_psi", "Brake_Pad_Wear_pct", "Battery_Voltage_V",
    "Gearbox_Temp_C", "Tire_Pressure_psi", "DTC_Code", "Ambient_Temp_C",
    "Aggressive_Braking_Count", "Average_Trip_Duration_min", "Last_Maintenance_km"
]

# -----------------------------
# User Input Form
# -----------------------------
with st.form("input_form"):
    st.subheader("Enter Vehicle Parameters")
    col1, col2 = st.columns(2)
    
    with col1:
        odometer = st.number_input("Odometer (km)", 0, 300000, 75000)
        rpm = st.number_input("Engine RPM", 0, 9000, 3200)
        speed = st.number_input("Vehicle Speed (km/h)", 0, 200, 80)
        fuel = st.number_input("Fuel Consumption (L/100km)", 0.0, 30.0, 8.5)
        eng_temp = st.number_input("Engine Temperature (°C)", 0.0, 200.0, 115.0)
        oil_pressure = st.number_input("Oil Pressure (psi)", 0.0, 100.0, 18.0)
        brake_wear = st.number_input("Brake Pad Wear (%)", 0.0, 100.0, 40.0)

    with col2:
        battery_v = st.number_input("Battery Voltage (V)", 0.0, 15.0, 12.4)
        gearbox_temp = st.number_input("Gearbox Temperature (°C)", 0.0, 150.0, 95.0)
        tire_pressure = st.number_input("Tire Pressure (psi)", 0.0, 60.0, 34.0)
        dtc_code = st.selectbox("Diagnostic Trouble Code (encoded)", [0, 1, 2, 3, 4])
        ambient_temp = st.number_input("Ambient Temperature (°C)", -10.0, 60.0, 30.0)
        brake_count = st.number_input("Aggressive Braking Count", 0, 100, 12)
        avg_trip = st.number_input("Average Trip Duration (min)", 0.0, 300.0, 45.0)
        last_maint = st.number_input("Last Maintenance Odometer (km)", 0, 300000, 72000)

    submitted = st.form_submit_button("🔍 Predict Maintenance")

# -----------------------------
# Helper to get score and color
# -----------------------------
def get_score_color(value, good, warn, critical, invert=False):
    if invert:
        if value >= good:
            return 100, "#3ddc84"  # green
        elif value >= warn:
            return 60, "#ffcd3c"  # yellow
        else:
            return 30, "#ff4b4b"  # red
    else:
        if value <= good:
            return 100, "#3ddc84"
        elif value <= warn:
            return 60, "#ffcd3c"
        else:
            return 30, "#ff4b4b"

# -----------------------------
# Prediction & Health Calculation
# -----------------------------
if submitted:
    input_data = pd.DataFrame([{
        "Odometer_km": odometer, "Engine_RPM": rpm, "Vehicle_Speed_kmph": speed,
        "Fuel_Consumption_L_per_100km": fuel, "Engine_Temp_C": eng_temp,
        "Oil_Pressure_psi": oil_pressure, "Brake_Pad_Wear_pct": brake_wear,
        "Battery_Voltage_V": battery_v, "Gearbox_Temp_C": gearbox_temp,
        "Tire_Pressure_psi": tire_pressure, "DTC_Code": dtc_code,
        "Ambient_Temp_C": ambient_temp, "Aggressive_Braking_Count": brake_count,
        "Average_Trip_Duration_min": avg_trip, "Last_Maintenance_km": last_maint
    }])

    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    pred_label = label_encoder.inverse_transform(prediction)[0]

    st.success(f"🔧 **Predicted Maintenance Type:** {pred_label}")

    # Tips based on prediction
    if pred_label == "No Maintenance Required":
        st.info("Your vehicle looks healthy! Keep monitoring regularly 🚙✨")
    elif "Engine" in pred_label:
        st.warning("⚠️ Engine parameters look risky. Check coolant, oil, or sensor systems.")
    elif "Brake" in pred_label:
        st.warning("⚠️ High brake wear detected. Inspect pads and brake fluid soon.")
    elif "Battery" in pred_label:
        st.warning("⚡ Battery voltage low. Consider replacement or charging.")
    elif "Tire" in pred_label:
        st.warning("🛞 Low tire pressure detected. Inflate and inspect tires.")

    # Health scores
    engine_score, engine_color = get_score_color(eng_temp, 90, 110, 200)
    brake_score, brake_color = get_score_color(brake_wear, 30, 60, 100)
    battery_score, battery_color = get_score_color(battery_v, 12.5, 12.0, 10.0, invert=True)
    overall_score = int((engine_score + brake_score + battery_score)/3)
    
    if overall_score >= 80:
        overall_color = "#3ddc84"
        overall_remark = "✅ Vehicle is in good condition. Keep regular checkups!"
    elif overall_score >= 50:
        overall_color = "#ffcd3c"
        overall_remark = "⚠️ Some components need attention soon."
    else:
        overall_color = "#ff4b4b"
        overall_remark = "❌ Critical! Immediate maintenance required!"

    # -----------------------------
    # Display Progress Bars with colors
    # -----------------------------
    st.markdown("### 📊 Vehicle Health Overview")

    st.markdown(f"**Engine Health:** {engine_score}%")
    st.progress(engine_score / 100)

    st.markdown(f"**Brake Performance:** {brake_score}%")
    st.progress(brake_score / 100)

    st.markdown(f"**Battery Life:** {battery_score}%")
    st.progress(battery_score / 100)

    st.markdown(f"**Overall Vehicle Health:** {overall_score}%")
    st.progress(overall_score / 100)

    # Remarks
    st.markdown("### 📝 Remarks")
    engine_remark = "Good" if engine_score > 80 else "Check Soon" if engine_score > 50 else "Critical"
    brake_remark = "Good" if brake_score > 80 else "Check Soon" if brake_score > 50 else "Critical"
    battery_remark = "Good" if battery_score > 80 else "Check Soon" if battery_score > 50 else "Critical"

    st.write(f"- Engine: {engine_remark}")
    st.write(f"- Brake: {brake_remark}")
    st.write(f"- Battery: {battery_remark}")
    st.write(f"- Overall: {overall_remark}")
