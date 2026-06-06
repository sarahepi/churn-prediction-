import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# CONFIGURATION PAGE
# --------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Prediction",
    layout="wide"
)

# --------------------------------------------------
# TITRE
# --------------------------------------------------
st.markdown("""
# 📡 Telco Churn Prediction
Application de prédiction du churn client basée sur le Machine Learning
""")

# --------------------------------------------------
# CHARGEMENT DU PIPELINE
# --------------------------------------------------
@st.cache_resource
def load_model():
    with open("churn_pipeline.pkl", "rb") as f:
        return pickle.load(f)

pipeline = load_model()

# --------------------------------------------------
# FORMULAIRE DE SAISIE
# --------------------------------------------------
st.markdown("## 🧾 Informations du client")

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
        monthly = st.number_input("Charges mensuelles ($)", 0.0, 200.0, 70.0)
        total = st.number_input("Charges totales ($)", 0.0, 10000.0, 1000.0)

    with col2:
        senior = st.selectbox("Client Senior ?", ["No", "Yes"])
        partner = st.selectbox("Partenaire ?", ["Yes", "No"])
        dependents = st.selectbox("A des enfants ?", ["Yes", "No"])

    with col3:
        phone = st.selectbox("Service téléphonique ?", ["Yes", "No"])
        internet = st.selectbox("Service Internet", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])

    submit = st.form_submit_button("🔍 Prédire le churn")

# --------------------------------------------------
# PRÉDICTION
# --------------------------------------------------
if submit:
    # ⚠️ IMPORTANT : Ton pipeline attend les **features déjà numériques/encodées** exactement comme Xr_train
    # Ici, tu dois **encoder manuellement** les colonnes catégorielles comme dans ton Xr_train
    # Exemple avec colonnes binaires / one-hot déjà utilisées lors du fit
    input_data = pd.DataFrame([{
        "SeniorCitizen": 1 if senior=="Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Partner_Yes": 1 if partner=="Yes" else 0,
        "Dependents_Yes": 1 if dependents=="Yes" else 0,
        "PhoneService_Yes": 1 if phone=="Yes" else 0,
        "InternetService_Fiber optic": 1 if internet=="Fiber optic" else 0,
        "InternetService_No": 1 if internet=="No" else 0,
        "Contract_One year": 1 if contract=="One year" else 0,
        "Contract_Two year": 1 if contract=="Two year" else 0
        # ⚠️ Ajoute toutes les colonnes EXACTEMENT comme Xr_train
    }])

    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    churn_label = "Client à risque de churn" if prediction == 1 else "Client fidèle"
    color = "red" if prediction == 1 else "green"

    st.markdown(f"### Statut client : **{churn_label}**")
    st.markdown(f"### Probabilité de churn : **{probability*100:.2f}%**")

    # Graphique simple
    fig, ax = plt.subplots()
    ax.bar(["Churn", "Non Churn"], [probability, 1-probability], color=[color, "green" if color=="red" else "red"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilité")
    st.pyplot(fig)
