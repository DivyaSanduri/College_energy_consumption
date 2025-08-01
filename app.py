import streamlit as st
import pandas as pd
import pickle
import base64
from io import StringIO
import matplotlib.pyplot as plt

# Load the trained model
with open("energy_model.pkl", "rb") as f:
    model = pickle.load(f)

# Page config
st.set_page_config(page_title="College Energy Predictor", layout="centered")
st.title("🎓 College Energy Consumption Predictor")
st.markdown("Estimate **monthly energy usage** based on your college's infrastructure details.")

# Sidebar inputs
st.sidebar.header("📋 Input Parameters")
students = st.sidebar.number_input("👨‍🎓 Number of Students", min_value=0)
computers = st.sidebar.number_input("💻 Number of Computers", min_value=0)
ac_units = st.sidebar.number_input("❄️ Number of AC Units", min_value=0)
lab_equipment = st.sidebar.number_input("🔬 Lab Equipment Quantity", min_value=0)
area_sqft = st.sidebar.number_input("📐 Area in Sqft", min_value=0)

# Predict
if st.sidebar.button("🚀 Predict"):
    input_df = pd.DataFrame([[students, computers, ac_units, lab_equipment, area_sqft]],
                            columns=["Students", "Computers", "AC_Units", "Lab_Equipment", "Area_sqft"])

    # Prediction
    prediction = model.predict(input_df)[0]
    st.success(f"🔋 Estimated Monthly Energy Consumption: **{prediction:.2f} kWh**")

    # 📊 Streamlit bar chart
    st.subheader("📊 Input Summary")
    chart_data = pd.DataFrame({
        "Feature": ["Students", "Computers", "AC Units", "Lab Equipment", "Area (sqft)"],
        "Value": [students, computers, ac_units, lab_equipment, area_sqft]
    })
    st.bar_chart(chart_data.set_index("Feature"))

    # 🧠 Recommendation
    st.subheader("🧠 Recommendation")
    if prediction > 3000:
        st.warning("⚠️ High energy usage detected. Consider energy-saving strategies like solar panels or smart automation.")
    else:
        st.info("✅ Energy usage is within acceptable limits.")

    # 📥 Download report
    st.subheader("📥 Download Report")
    report_df = input_df.copy()
    report_df["Predicted_kWh"] = prediction
    csv_buffer = StringIO()
    report_df.to_csv(csv_buffer, index=False)
    b64 = base64.b64encode(csv_buffer.getvalue().encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="prediction_report.csv">📩 Download CSV Report</a>'
    st.markdown(href, unsafe_allow_html=True)

    # 🔍 Matplotlib bar chart
    st.subheader("📊 Matplotlib Bar Chart")
    features = ["Students", "Computers", "AC Units", "Lab Equipment", "Area (sqft)"]
    values = [students, computers, ac_units, lab_equipment, area_sqft]
    fig1, ax1 = plt.subplots()
    ax1.bar(features, values, color='skyblue')
    ax1.set_ylabel("Value")
    ax1.set_title("Input Parameters")
    st.pyplot(fig1)

    # 📈 Line graph
    st.subheader("📈 Line Graph")
    fig2, ax2 = plt.subplots()
    ax2.plot(features, values, marker='o', linestyle='--', color='green')
    ax2.set_title("Input Trends")
    ax2.set_ylabel("Value")
    st.pyplot(fig2)

    # 🥧 Pie chart
    st.subheader("🥧 Pie Chart - Resource Distribution")
    fig3, ax3 = plt.subplots()
    ax3.pie(values, labels=features, autopct='%1.1f%%', startangle=140)
    ax3.axis('equal')
    st.pyplot(fig3)
