import streamlit as st
import joblib
import numpy as np

# Load model
@st.cache_resource
def load_model():
    return joblib.load("my_model.pkl")

model = load_model()

st.title("📈 Gold Price Prediction ")
st.write("Enter the values below to predict the Close price.")

# These MUST match the features used during training
feature_names = ["Open", "High", "Low", "Adj Close"]

inputs = []

for feature in feature_names:
    val = st.number_input(f"{feature}", value=0.0, format="%.4f")
    inputs.append(val)

if st.button("Predict"):
    X_input = np.array(inputs).reshape(1, -1)
    prediction = model.predict(X_input)[0]
    st.success(f"📌 Predicted Close Price: **{prediction:.2f}**")
