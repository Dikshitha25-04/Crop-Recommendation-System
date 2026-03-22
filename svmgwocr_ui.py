import streamlit as st
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="Crop Recommender 🌾", layout="centered")

# ----------------------------
# CUSTOM STYLE (AGRI THEME)
# ----------------------------
st.markdown("""
    <style>
    body {
        background-color: #f0fff0;
    }
    .title {
        text-align: center;
        color: #2e7d32;
        font-size: 40px;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: #558b2f;
        font-size: 18px;
    }
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        border-radius: 12px;
        height: 50px;
        width: 100%;
        font-size: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# TITLE
# ----------------------------
st.markdown('<p class="title">🌾 Crop Recommendation System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Smart Farming using Machine Learning</p>', unsafe_allow_html=True)

# ----------------------------
# LOAD DATA & TRAIN MODEL
# ----------------------------
data = pd.read_csv("Crop_recommendation.csv")

X = data[['N','P','K','temperature','humidity','ph','rainfall']]
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# ----------------------------
# INPUT FORM
# ----------------------------
st.subheader("🌿 Enter Soil & Climate Details")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", 0, 140, 50)
    P = st.number_input("Phosphorus (P)", 5, 150, 50)
    K = st.number_input("Potassium (K)", 5, 210, 50)
    temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)

with col2:
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 50.0)
    ph = st.number_input("pH Value", 0.0, 14.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0, 100.0)

# ----------------------------
# PREDICTION
# ----------------------------
if st.button("🌱 Recommend Crop"):
    
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=['N','P','K','temperature','humidity','ph','rainfall'])

    prediction = model.predict(input_data)

    st.success(f"✅ Recommended Crop: **{prediction[0]}** 🌾")
