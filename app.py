import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("House Price Prediction App")

# Inputs
area = st.number_input("Area (sq ft)")
bedrooms = st.number_input("Bedrooms")
bathrooms = st.number_input("Bathrooms")
lot_size = st.number_input("Lot Size")
garage = st.number_input("Garage Size")
neighborhood = st.number_input("Neighborhood Quality (1-10)")
year = st.number_input("Year Built")

if st.button("Predict Price"):
	features = np.array(
		[[area, bedrooms, bathrooms, lot_size, garage, neighborhood, year]]
	)

	features_scaled = scaler.transform(features)
	prediction = model.predict(features_scaled)

	final_price = np.exp(prediction[0])  # Reverse log transform

	st.success(f"Estimated Price: INR {final_price:,.2f}")
