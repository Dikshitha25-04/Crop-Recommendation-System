import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ---------------- LOAD DATA ----------------

df = pd.read_csv("Crop_recommendation.csv")

X = df.drop("label", axis=1)
y = df["label"]

le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- TRAIN MODEL ----------------

model = XGBClassifier(
    objective="multi:softprob",   # IMPORTANT for probabilities
    num_class=len(set(y)),
    eval_metric="mlogloss"
)

model.fit(X_train, y_train)

# ---------------- UI DESIGN ----------------

st.set_page_config(page_title="Crop Recommendation", layout="centered")

st.title("🌾 Smart Crop Recommendation System")
st.write("Enter soil & weather parameters to get TOP 3 crop suggestions")

# Inputs
N = st.number_input("Nitrogen (N)", 0, 200, 50)
P = st.number_input("Phosphorus (P)", 0, 200, 50)
K = st.number_input("Potassium (K)", 0, 200, 50)
temp = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)

# ---------------- PREDICTION ----------------

if st.button("Recommend Crop"):

    input_data = np.array([[N, P, K, temp, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)

    # Get probabilities
    probs = model.predict_proba(input_scaled)[0]

    # Get top 3 indices
    top3_idx = np.argsort(probs)[-3:][::-1]

    st.subheader("🌱 Top 3 Recommended Crops")

    for i, idx in enumerate(top3_idx):
        crop = le.inverse_transform([idx])[0]
        confidence = probs[idx] * 100

        if i == 0:
            st.success(f"🥇 {crop.upper()} — {confidence:.2f}% confidence")
        elif i == 1:
            st.info(f"🥈 {crop.upper()} — {confidence:.2f}% confidence")
        else:
            st.warning(f"🥉 {crop.upper()} — {confidence:.2f}% confidence")
