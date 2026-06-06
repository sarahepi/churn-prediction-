import streamlit as st
import pandas as pd
import pickle

# Charger le pipeline
with open("churn_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Prédiction du Churn Client")

st.header("Informations numériques")
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
tenure = st.number_input("Durée d'abonnement (tenure)", min_value=0, max_value=100, value=12)
MonthlyCharges = st.number_input("Charges mensuelles (MonthlyCharges)", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Charges totales (TotalCharges)", min_value=0.0, value=2000.0)

st.header("Informations catégorielles")
gender = st.selectbox("Genre", ["Male", "Female"])
Partner = st.selectbox("Partenaire", ["Yes", "No"])
Dependents = st.selectbox("Personnes à charge", ["Yes", "No"])
PhoneService = st.selectbox("Service téléphonique", ["Yes", "No"])
MultipleLines = st.selectbox("Plusieurs lignes", ["Yes", "No", "No phone service"])
InternetService = st.selectbox("Service Internet", ["Fiber optic", "DSL", "No"])
OnlineSecurity = st.selectbox("Sécurité en ligne", ["Yes", "No", "No internet service"])
OnlineBackup = st.selectbox("Backup en ligne", ["Yes", "No", "No internet service"])
DeviceProtection = st.selectbox("Protection des appareils", ["Yes", "No", "No internet service"])
TechSupport = st.selectbox("Support technique", ["Yes", "No", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
Contract = st.selectbox("Type de contrat", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Facturation sans papier", ["Yes", "No"])
PaymentMethod = st.selectbox("Méthode de paiement", ["Credit card (automatic)", "Electronic check", "Mailed check", "Bank transfer (automatic)"])

if st.button("Prédire le churn"):
    # Liste exacte des colonnes du modèle
    columns = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
               'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
               'MultipleLines_No phone service', 'MultipleLines_Yes',
               'InternetService_Fiber optic', 'InternetService_No',
               'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
               'OnlineBackup_No internet service', 'OnlineBackup_Yes',
               'DeviceProtection_No internet service', 'DeviceProtection_Yes',
               'TechSupport_No internet service', 'TechSupport_Yes',
               'StreamingTV_No internet service', 'StreamingTV_Yes',
               'StreamingMovies_No internet service', 'StreamingMovies_Yes',
               'Contract_One year', 'Contract_Two year', 'PaperlessBilling_Yes',
               'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check',
               'PaymentMethod_Mailed check']

    # Créer DataFrame rempli de 0
    input_data = pd.DataFrame(0, index=[0], columns=columns)

    # Remplir numériques
    input_data['SeniorCitizen'] = SeniorCitizen
    input_data['tenure'] = tenure
    input_data['MonthlyCharges'] = MonthlyCharges
    input_data['TotalCharges'] = TotalCharges

    # Remplir colonnes catégorielles (one-hot)
    if gender == "Male":
        input_data['gender_Male'] = 1
    if Partner == "Yes":
        input_data['Partner_Yes'] = 1
    if Dependents == "Yes":
        input_data['Dependents_Yes'] = 1
    if PhoneService == "Yes":
        input_data['PhoneService_Yes'] = 1
    if MultipleLines == "Yes":
        input_data['MultipleLines_Yes'] = 1
    elif MultipleLines == "No phone service":
        input_data['MultipleLines_No phone service'] = 1
    if InternetService == "Fiber optic":
        input_data['InternetService_Fiber optic'] = 1
    elif InternetService == "No":
        input_data['InternetService_No'] = 1
    if OnlineSecurity == "Yes":
        input_data['OnlineSecurity_Yes'] = 1
    elif OnlineSecurity == "No internet service":
        input_data['OnlineSecurity_No internet service'] = 1
    if OnlineBackup == "Yes":
        input_data['OnlineBackup_Yes'] = 1
    elif OnlineBackup == "No internet service":
        input_data['OnlineBackup_No internet service'] = 1
    if DeviceProtection == "Yes":
        input_data['DeviceProtection_Yes'] = 1
    elif DeviceProtection == "No internet service":
        input_data['DeviceProtection_No internet service'] = 1
    if TechSupport == "Yes":
        input_data['TechSupport_Yes'] = 1
    elif TechSupport == "No internet service":
        input_data['TechSupport_No internet service'] = 1
    if StreamingTV == "Yes":
        input_data['StreamingTV_Yes'] = 1
    elif StreamingTV == "No internet service":
        input_data['StreamingTV_No internet service'] = 1
    if StreamingMovies == "Yes":
        input_data['StreamingMovies_Yes'] = 1
    elif StreamingMovies == "No internet service":
        input_data['StreamingMovies_No internet service'] = 1
    if Contract == "One year":
        input_data['Contract_One year'] = 1
    elif Contract == "Two year":
        input_data['Contract_Two year'] = 1
    if PaperlessBilling == "Yes":
        input_data['PaperlessBilling_Yes'] = 1
    if PaymentMethod == "Credit card (automatic)":
        input_data['PaymentMethod_Credit card (automatic)'] = 1
    elif PaymentMethod == "Electronic check":
        input_data['PaymentMethod_Electronic check'] = 1
    elif PaymentMethod == "Mailed check":
        input_data['PaymentMethod_Mailed check'] = 1

    # Prédiction
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error(f"Le client est susceptible de churn. Probabilité : {prediction_proba[0][1]:.2f}")
    else:
        st.success(f"Le client est peu susceptible de churn. Probabilité : {prediction_proba[0][1]:.2f}")
