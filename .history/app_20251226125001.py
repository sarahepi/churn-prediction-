import streamlit as st
import pandas as pd
import pickle

# Charger le pipeline
with open("churn_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Prédiction du Churn Client")

st.write("Remplissez les informations du client pour prédire le churn.")

# --- Section des variables numériques ---
st.header("Informations numériques")
tenure = st.number_input("Durée d'abonnement (tenure)", min_value=0, max_value=100, value=12)
MonthlyCharges = st.number_input("Charges mensuelles (MonthlyCharges)", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Charges totales (TotalCharges)", min_value=0.0, value=2000.0)
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])

# --- Section des variables catégorielles ---
st.header("Informations catégorielles")
gender = st.selectbox("Genre", ["Male", "Female"])
Partner = st.selectbox("Partenaire", ["Yes", "No"])
Dependents = st.selectbox("Personnes à charge", ["Yes", "No"])
PhoneService = st.selectbox("Service téléphonique", ["Yes", "No"])
MultipleLines = st.selectbox("Plusieurs lignes", ["Yes", "No", "No phone service"])
InternetService = st.selectbox("Service Internet", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.selectbox("Sécurité en ligne", ["Yes", "No", "No internet service"])
OnlineBackup = st.selectbox("Backup en ligne", ["Yes", "No", "No internet service"])
DeviceProtection = st.selectbox("Protection des appareils", ["Yes", "No", "No internet service"])
TechSupport = st.selectbox("Support technique", ["Yes", "No", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
Contract = st.selectbox("Type de contrat", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Facturation sans papier", ["Yes", "No"])
PaymentMethod = st.selectbox("Méthode de paiement", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

# --- Bouton pour prédire ---
if st.button("Prédire le churn"):
    # Créer un DataFrame à partir des valeurs saisies
    input_data = pd.DataFrame({
        "tenure": [tenure],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges],
        "SeniorCitizen": [SeniorCitizen],
        "gender": [gender],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod]
    })

    # Faire la prédiction
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    # Afficher le résultat
    if prediction[0] == 1:
        st.error(f"Le client est susceptible de churn. Probabilité : {prediction_proba[0][1]:.2f}")
    else:
        st.success(f"Le client est peu susceptible de churn. Probabilité : {prediction_proba[0][1]:.2f}")
