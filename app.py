import streamlit as st
import pickle
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Load Model & Scaler
if not os.path.exists('best_model.pkl') or not os.path.exists('scaler.pkl'):
    st.error("Model files not found. Please make sure best_model.pkl and scaler.pkl are in the same folder.")
    st.stop()

with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Header
st.title("Cancer Risk Predictor")

# Input Form
st.subheader("Enter Patient Details")

Clump = st.number_input("Clump", min_value=1, max_value=10, value=5, step=1)
UnifSize = st.number_input("UnifSize", min_value=1, max_value=10, value=5, step=1)
UnifShape = st.number_input("UnifShape", min_value=1, max_value=10, value=5, step=1)
MarginalAdhesion = st.number_input("MarginalAdhesion", min_value=1, max_value=10, value=5, step=1)
SingEpithelialSize = st.number_input("SingEpithelialSize", min_value=1, max_value=10, value=5, step=1)
BareNuc = st.number_input("BareNuc", min_value=1, max_value=10, value=5, step=1)
BlandChromatin = st.number_input("BlandChromatin", min_value=1, max_value=10, value=5, step=1)
NormNucleoli = st.number_input("NormNucleoli", min_value=1, max_value=10, value=5, step=1)
Mitoses = st.number_input("Mitoses", min_value=1, max_value=10, value=5, step=1)


# Predict
if st.button("Predict"):

    features = np.array([[Clump,UnifSize,UnifShape,MarginalAdhesion,
                          SingEpithelialSize,BareNuc,BlandChromatin,
                          NormNucleoli,Mitoses]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"High Risk — Cancer Detected ({probability[1]*100:.1f}%)")
    else:
        st.success(f"Low Risk — No Cancer Detected ({probability[0]*100:.1f}%)")