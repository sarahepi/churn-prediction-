import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Chargement des fichiers
# -----------------------------
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

# -----------------------------
# Interface
# -----------------------------
st.set_page_config(page_title="Churn Prediction", page_icon="📊", layout="centered")

st.title("📉 Customer Churn Prediction")
st.write("Remplissez les informations client pour prédire le **Churn / Non-Churn**.")

# -----------------------------
# Formulaire utilisateur
# -----------------------------
st.header("👤 Informations client")

SeniorCitizen = st.radio("Client senior ?", ["No", "Yes"])
tenure = st.number_input("Ancienneté (mois)", min_value=0, max_value=100, value=12)
MonthlyCharges = st.number_input("Charges mensuelles", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Total facturé", min_value=0.0, value=1000.0)

gender = st.radio("Genre", ["Female", "Male"])
Partner = st.radio("Partenaire ?", ["No", "Yes"])
Dependents = st.radio("Personnes à charge ?", ["No", "Yes"])
PhoneService = st.radio("Service téléphonique ?", ["No", "Yes"])
PaperlessBilling = st.radio("Facturation sans papier ?", ["No", "Yes"])

MultipleLines = st.selectbox(
    "Plusieurs lignes téléphoniques ?",
    ["No phone service", "No", "Yes"]
)

InternetService = st.selectbox(
    "Service Internet",
    ["DSL", "Fiber optic", "No"]
)

def service_choice(label):
    return st.selectbox(
        label,
        ["Yes", "No", "No internet service"]
    )

OnlineSecurity = service_choice("Sécurité en ligne")
OnlineBackup = service_choice("Sauvegarde en ligne")
DeviceProtection = service_choice("Protection des appareils")
TechSupport = service_choice("Support technique")
StreamingTV = service_choice("Streaming TV")
StreamingMovies = service_choice("Streaming Movies")

Contract = st.selectbox(
    "Type de contrat",
    ["Month-to-month", "One year", "Two year"]
)

PaymentMethod = st.selectbox(
    "Méthode de paiement",
    [
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)"
    ]
)

# -----------------------------
# Bouton prédiction
# -----------------------------
if st.button("🔮 Prédire"):
    input_data = {}

    # Numériques
    input_data["SeniorCitizen"] = 1 if SeniorCitizen == "Yes" else 0
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = MonthlyCharges
    input_data["TotalCharges"] = TotalCharges

    # Binaires
    input_data["gender_Male"] = 1 if gender == "Male" else 0
    input_data["Partner_Yes"] = 1 if Partner == "Yes" else 0
    input_data["Dependents_Yes"] = 1 if Dependents == "Yes" else 0
    input_data["PhoneService_Yes"] = 1 if PhoneService == "Yes" else 0
    input_data["PaperlessBilling_Yes"] = 1 if PaperlessBilling == "Yes" else 0

    # MultipleLines
    input_data["MultipleLines_No phone service"] = 1 if MultipleLines == "No phone service" else 0
    input_data["MultipleLines_Yes"] = 1 if MultipleLines == "Yes" else 0

    # InternetService
    input_data["InternetService_Fiber optic"] = 1 if InternetService == "Fiber optic" else 0
    input_data["InternetService_No"] = 1 if InternetService == "No" else 0

    # Services Internet
    def encode_service(name, value):
        input_data[f"{name}_Yes"] = 1 if value == "Yes" else 0
        input_data[f"{name}_No internet service"] = 1 if value == "No internet service" else 0

    encode_service("OnlineSecurity", OnlineSecurity)
    encode_service("OnlineBackup", OnlineBackup)
    encode_service("DeviceProtection", DeviceProtection)
    encode_service("TechSupport", TechSupport)
    encode_service("StreamingTV", StreamingTV)
    encode_service("StreamingMovies", StreamingMovies)

    # Contract
    input_data["Contract_One year"] = 1 if Contract == "One year" else 0
    input_data["Contract_Two year"] = 1 if Contract == "Two year" else 0

    # PaymentMethod
    input_data["PaymentMethod_Credit card (automatic)"] = 1 if PaymentMethod == "Credit card (automatic)" else 0
    input_data["PaymentMethod_Electronic check"] = 1 if PaymentMethod == "Electronic check" else 0
    input_data["PaymentMethod_Mailed check"] = 1 if PaymentMethod == "Mailed check" else 0

    # -----------------------------
    # DataFrame final (TRÈS IMPORTANT)
    # -----------------------------
    df_input = pd.DataFrame([input_data])
    df_input = df_input.reindex(columns=feature_columns, fill_value=0)

    # -----------------------------
    # Prédiction
    # -----------------------------
    prediction = model.predict(df_input)
    proba = model.predict_proba(df_input)[0][prediction[0]]

    label = le.inverse_transform(prediction)[0]

    # -----------------------------
    # Résultat
    # -----------------------------
    st.subheader("📊 Résultat")

    if label.lower() == "yes" or label.lower() == "churn":
        st.error(f"🔴 Churn probable ({proba*100:.2f} %)")
    else:
        st.success(f"🟢 Non-Churn ({proba*100:.2f} %)")

