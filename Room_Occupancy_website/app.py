import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# -------------------- Page configuration --------------------
st.set_page_config(page_title="RoomSense | Room Occupancy Prediction", page_icon="🏢", layout="wide")

# -------------------- Styling --------------------
st.markdown("""
<style>
.stApp { background-color: #0B1120; color: #E5E7EB; }
[data-testid="stSidebar"] { background-color: #111827; }
h1, h2, h3 { color: #F9FAFB; }
p, label { color: #CBD5E1; }
div.stButton > button, div.stFormSubmitButton > button {
    background-color: #2563EB; color: white; border-radius: 8px; border: none;
}
[data-testid="stMetric"] { background: rgba(30, 41, 59, .45); padding: 14px; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "saved_models"
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
    "KNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}

@st.cache_resource
def load_models():
    models = {name: joblib.load(os.path.join(MODEL_PATH, filename)) for name, filename in MODEL_FILES.items()}
    scaler = joblib.load(os.path.join(MODEL_PATH, "scaler.pkl"))
    return models, scaler

FEATURES = [
    "S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp",
    "S1_Light", "S2_Light", "S3_Light", "S4_Light",
    "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound",
    "S5_CO2", "S5_CO2_Slope", "S6_PIR", "S7_PIR"
]
OCCUPANCY_LABELS = {0: "Empty Room", 1: "One Person", 2: "Two People", 3: "Three People"}
CLASS_ORDER = [0, 1, 2, 3]
PERFORMANCE = pd.DataFrame({
    "Model": ["Random Forest", "Decision Tree", "KNN", "Naive Bayes"],
    "Accuracy": [99.6051, 99.6051, 99.5558, 95.8539]
})

st.sidebar.title("🏢 RoomSense")
st.sidebar.caption("Room Occupancy Prediction")
page = st.sidebar.radio("Navigation", ["Dashboard", "Occupancy Prediction", "Model Performance", "About Project"])

# -------------------- Dashboard --------------------
if page == "Dashboard":
    st.title("🏢 RoomSense")
    st.markdown("### Smart Room Occupancy Dashboard")
    st.write("Machine-learning-based occupancy estimation using environmental sensor readings.")
    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sensor Features", "16", "Environmental inputs")
    m2.metric("ML Algorithms", "4", "Models compared")
    m3.metric("Occupancy Classes", "4", "0–3 people")
    m4.metric("Best Recorded Accuracy", "99.61%", "Notebook test result")

    st.subheader("🏠 Occupancy Categories")
    cards = st.columns(4)
    for col, (label, value) in zip(cards, [("Empty Room", "0 People"), ("Single Occupant", "1 Person"), ("Two Occupants", "2 People"), ("Three Occupants", "3 People")]):
        with col:
            with st.container(border=True):
                st.markdown(f"### {label}")
                st.metric("Occupancy", value)

    st.subheader("📊 Model Accuracy Overview")
    fig = px.bar(PERFORMANCE, x="Accuracy", y="Model", orientation="h", text="Accuracy")
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(template="plotly_dark", xaxis_title="Accuracy (%)", yaxis_title="", xaxis_range=[90, 101], height=340, margin=dict(l=10, r=40, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Accuracy values are from the recorded notebook evaluation; performance on new data may differ.")

    st.subheader("🌡️ Sensor Groups")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("### 🌡️ Temperature")
            st.write("Four temperature sensors")
            st.caption("S1–S4")
    with c2:
        with st.container(border=True):
            st.markdown("### 💡 Light & Sound")
            st.write("Four light and four sound sensors")
            st.caption("Environmental measurements")
    with c3:
        with st.container(border=True):
            st.markdown("### 🌿 CO₂ & Motion")
            st.write("CO₂, CO₂ slope and two PIR sensors")
            st.caption("Air-quality trend and motion readings")

    st.subheader("🚀 How to Use")
    with st.container(border=True):
        st.markdown("1. Open **Occupancy Prediction**.\n2. Choose a model.\n3. Adjust the sensor values.\n4. Click **Predict Occupancy**.\n5. View the estimated occupancy and model probability estimates.")
    st.caption("RoomSense | Room Occupancy Prediction System")

# -------------------- Occupancy Prediction --------------------
elif page == "Occupancy Prediction":
    st.title("🔎 Room Occupancy Prediction")
    st.markdown("Adjust sensor readings and select a model to estimate the number of people in the room.")
    st.caption("Slider ranges are based on the observed dataset ranges. Inputs outside the training data range may be less reliable.")
    st.divider()

    selected_model = st.selectbox("Choose a machine learning model", list(MODEL_FILES.keys()))
    with st.form("prediction_form"):
        st.subheader("🌡️ Temperature Readings (°C)")
        c1, c2 = st.columns(2)
        with c1:
            s1_temp = st.slider("S1 Temperature", 24.4, 26.5, 24.94, 0.01)
            s2_temp = st.slider("S2 Temperature", 24.7, 29.0, 24.75, 0.01)
        with c2:
            s3_temp = st.slider("S3 Temperature", 24.4, 26.2, 24.56, 0.01)
            s4_temp = st.slider("S4 Temperature", 24.9, 26.6, 25.38, 0.01)

        st.subheader("💡 Light Sensor Readings")
        c1, c2 = st.columns(2)
        with c1:
            s1_light = st.slider("S1 Light", 0, 165, 121, 1)
            s2_light = st.slider("S2 Light", 0, 258, 34, 1)
        with c2:
            s3_light = st.slider("S3 Light", 0, 280, 53, 1)
            s4_light = st.slider("S4 Light", 0, 74, 40, 1)

        st.subheader("🔊 Sound Sensor Readings")
        c1, c2 = st.columns(2)
        with c1:
            s1_sound = st.slider("S1 Sound", 0.04, 3.88, 0.08, 0.01)
            s2_sound = st.slider("S2 Sound", 0.04, 3.44, 0.19, 0.01)
        with c2:
            s3_sound = st.slider("S3 Sound", 0.04, 3.67, 0.06, 0.01)
            s4_sound = st.slider("S4 Sound", 0.05, 3.40, 0.06, 0.01)

        st.subheader("🌿 CO₂ and Motion Sensor Readings")
        c1, c2 = st.columns(2)
        with c1:
            co2 = st.slider("CO₂", 345, 1270, 390, 1)
            co2_slope = st.slider("CO₂ Slope", -6.30, 8.98, 0.77, 0.01)
        with c2:
            pir1 = st.select_slider("S6 PIR", options=[0, 1], value=0)
            pir2 = st.select_slider("S7 PIR", options=[0, 1], value=0)

        submitted = st.form_submit_button("🔮 Predict Occupancy", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([[
            s1_temp, s2_temp, s3_temp, s4_temp,
            s1_light, s2_light, s3_light, s4_light,
            s1_sound, s2_sound, s3_sound, s4_sound,
            co2, co2_slope, pir1, pir2
        ]], columns=FEATURES)
        try:
            models, scaler = load_models()
            model = models[selected_model]
            prediction_input = scaler.transform(input_data) if selected_model in ["KNN", "Naive Bayes"] else input_data
            prediction = int(model.predict(prediction_input)[0])

            st.divider()
            st.subheader("📌 Prediction Result")
            result_col1, result_col2 = st.columns([2, 1])
            with result_col1:
                st.success(f"Predicted Occupancy: {OCCUPANCY_LABELS[prediction]}")
            with result_col2:
                st.metric("Estimated Number of People", prediction)
            st.caption(f"Model used: {selected_model}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(prediction_input)[0]
                probability_dict = {int(cls): float(prob) * 100 for cls, prob in zip(model.classes_, probabilities)}
                probability_df = pd.DataFrame({
                    "Occupancy class": [OCCUPANCY_LABELS[i] for i in CLASS_ORDER],
                    "Probability (%)": [probability_dict.get(i, 0.0) for i in CLASS_ORDER]
                })
                st.subheader("📊 Model Probability Estimates")
                fig = px.bar(probability_df, x="Probability (%)", y="Occupancy class", orientation="h", text="Probability (%)")
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig.update_layout(template="plotly_dark", xaxis_range=[0, 105], xaxis_title="Probability (%)", yaxis_title="", height=320, margin=dict(l=10, r=45, t=20, b=20))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Probability estimates are model outputs, not guaranteed certainty.")
        except FileNotFoundError as e:
            st.error(f"Model file not found: {e}. Check that the saved_models folder and files are present.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# -------------------- Model Performance --------------------
elif page == "Model Performance":
    st.title("📊 Model Performance")
    st.write("Comparison of the four trained machine-learning models.")
    best_accuracy = PERFORMANCE["Accuracy"].max()
    best_models = PERFORMANCE.loc[PERFORMANCE["Accuracy"] == best_accuracy, "Model"].tolist()
    c1, c2 = st.columns(2)
    c1.metric("Highest Recorded Accuracy", f"{best_accuracy:.2f}%")
    c2.metric("Top Model(s)", " / ".join(best_models))
    st.divider()

    st.subheader("Model Accuracy Comparison")
    fig = px.bar(PERFORMANCE, x="Accuracy", y="Model", orientation="h", text="Accuracy")
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(template="plotly_dark", xaxis_title="Accuracy (%)", yaxis_title="", xaxis_range=[90, 101], height=380, margin=dict(l=10, r=40, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Accuracy Details")
    st.dataframe(PERFORMANCE.style.format({"Accuracy": " {:.4f}%"}), use_container_width=True, hide_index=True)

    st.subheader("Algorithms Used")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("- Random Forest Classifier\n- Decision Tree Classifier")
    with c2:
        st.markdown("- K-Nearest Neighbors\n- Gaussian Naive Bayes")
    st.info("Random Forest and Decision Tree tied for the highest recorded notebook accuracy.")
    st.caption("These are notebook evaluation results; performance on new data may differ.")

# -------------------- About Project --------------------
elif page == "About Project":
    st.title("ℹ️ About RoomSense")
    st.markdown("### Room Occupancy Prediction System")
    st.write("RoomSense is a machine-learning application designed to estimate the number of people present in a room using environmental sensor readings.")
    st.divider()

    st.subheader("⚙️ How Does It Work?")
    steps = [
        ("1", "Collect readings", "Environmental sensors provide input measurements."),
        ("2", "Enter sensor values", "Adjust the values on the prediction page."),
        ("3", "Select a model", "Choose one of the four trained classifiers."),
        ("4", "Predict", "The model processes the sensor data."),
        ("5", "View result", "Review the estimated occupancy.")
    ]
    cols = st.columns(5)
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            with st.container(border=True):
                st.markdown(f"### {num}. {title}")
                st.caption(desc)

    st.divider()
    st.subheader("🌡️ Input Sensor Features")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### Environmental Sensors")
            st.markdown("- Temperature sensors (S1–S4)\n- Light sensors (S1–S4)\n- Sound sensors (S1–S4)")
    with c2:
        with st.container(border=True):
            st.markdown("### Other Sensors")
            st.markdown("- CO₂ sensor\n- CO₂ slope\n- PIR motion sensors (S6–S7)")

    st.divider()
    st.subheader("🤖 Machine Learning Models")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### 🌳 Random Forest")
            st.write("Ensemble of decision trees for classification.")
        with st.container(border=True):
            st.markdown("### 🌿 Decision Tree")
            st.write("Classification through feature-based decision rules.")
    with c2:
        with st.container(border=True):
            st.markdown("### 📍 K-Nearest Neighbors (KNN)")
            st.write("Classification based on nearby data points.")
        with st.container(border=True):
            st.markdown("### 📊 Gaussian Naive Bayes")
            st.write("Probabilistic classification using Bayes' theorem.")

    st.divider()
    st.subheader("💻 Technologies Used")
    techs = ["Python", "Pandas", "Scikit-learn", "Streamlit", "Joblib"]
    cols = st.columns(len(techs))
    for col, tech in zip(cols, techs):
        with col:
            with st.container(border=True):
                st.markdown(f"**{tech}**")

    st.divider()
    st.subheader("🎯 Project Objective")
    st.write("Demonstrate how machine learning and environmental sensor data can be used to estimate room occupancy and potentially support smarter room management.")
    st.caption("RoomSense | Room Occupancy Prediction System")
