import streamlit as st
import numpy as np
import pickle
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")

with open(scaler_path, 'rb') as f:
    loaded_scaler = pickle.load(f)

with open(model_path, 'rb') as f:
    loaded_model = pickle.load(f)

st.title('E-Commerce Price Prediction')

average_session = st.number_input('Spend Time On Single Session')
time_app = st.number_input('Time On App')
membership = st.number_input('Length Of Membership')

if st.button('Predict'):
    data = np.array([average_session, time_app, membership]).reshape(1, -1)
    new_data = loaded_scaler.transform(data)
    predict = loaded_model.predict(new_data)

    st.success(f"Yearly Amount Spent: {predict[0]:.2f}")
