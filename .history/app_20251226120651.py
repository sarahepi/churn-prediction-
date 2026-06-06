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
# TAILWIND CSS (DESIGN)
# --------------------------------------------------
st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet">
""", unsafe_allow_html=True)

# --------------------------------------------------
# TITRE
# --------------------------------------------------
st.markdown("""
<h1 class="text-3xl font-bold mb-2">📡 Telco Churn Prediction</h1>
<p class="text-gray-500 mb-6">
Application de prédiction du churn client basée sur le Machine Learning
</p>
""", unsafe_allow_html=True)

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
        senior = st.selectbox("Client Senior ?", ["No", "Yes"])
        tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
        monthly = st.number_input("Charges mensuelles ($)", 0.0, 200.0, 70.0)
        total = st.number_input("Charges totales ($)", 0.0, 10000.0, 1000.0)

    with col2:
        gender = st.selectbox("Genre", ["Male", "Female"])
        partner = st.selectbox("Partenaire ?", ["Yes", "No"])
        dependents = st.selectbox("A des enfants ?", ["Yes", "No"])
        phone = st.selectbox("Service téléphonique ?", ["Yes", "No"])
        multiple_lines = st.selectbox("Plusieurs lignes ?", ["Yes", "No phone service"])

    with col3:
        internet = st.selectbox("Service Internet", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Sécurité en ligne", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Sauvegarde en ligne", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Protection appareil", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Support technique", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Facturation sans papier ?", ["Yes", "No"])
        payment = st.selectbox("Moyen de paiement", ["Electronic check", "Mailed check",
                                                    "Bank transfer (automatic)", "Credit card (automatic)"])

    submit = st.form_submit_button("🔍 Prédire le churn")

# --------------------------------------------------
# PRÉDICTION
# --------------------------------------------------
if submit:
    # Transformation en colonnes One-Hot EXACTEMENT comme le pipeline
    input_data = pd.DataFrame([{
        "SeniorCitizen": 1 if senior=="Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "gender_Male": 1 if gender=="Male" else 0,
        "Partner_Yes": 1 if partner=="Yes" else 0,
        "Dependents_Yes": 1 if dependents=="Yes" else 0,
        "PhoneService_Yes": 1 if phone=="Yes" else 0,
        "MultipleLines_No phone service": 1 if multiple_lines=="No phone service" else 0,
        "MultipleLines_Yes": 1 if multiple_lines=="Yes" else 0,
        "InternetService_Fiber optic": 1 if internet=="Fiber optic" else 0,
        "InternetService_No": 1 if internet=="No" else 0,
        "OnlineSecurity_No internet service": 1 if online_security=="No internet service" else 0,
        "OnlineSecurity_Yes": 1 if online_security=="Yes" else 0,
        "OnlineBackup_No internet service": 1 if online_backup=="No internet service" else 0,
        "OnlineBackup_Yes": 1 if online_backup=="Yes" else 0,
        "DeviceProtection_No internet service": 1 if device_protection=="No internet service" else 0,
        "DeviceProtection_Yes": 1 if device_protection=="Yes" else 0,
        "TechSupport_No internet service": 1 if tech_support=="No internet service" else 0,
        "TechSupport_Yes": 1 if tech_support=="Yes" else 0,
        "StreamingTV_No internet service": 1 if streaming_tv=="No internet service" else 0,
        "StreamingTV_Yes": 1 if streaming_tv=="Yes" else 0,
        "StreamingMovies_No internet service": 1 if streaming_movies=="No internet service" else 0,
        "StreamingMovies_Yes": 1 if streaming_movies=="Yes" else 0,
        "Contract_One year": 1 if contract=="One year" else 0,
        "Contract_Two year": 1 if contract=="Two year" else 0,
        "PaperlessBilling_Yes": 1 if paperless=="Yes" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if payment=="Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if payment=="Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if payment=="Mailed check" else 0
    }])

    # Prédiction
    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    churn_label = "Client à risque de churn" if prediction == 1 else "Client fidèle"
    color = "red" if prediction == 1 else "green"

    # --------------------------------------------------
    # AFFICHAGE RÉSULTATS
    # --------------------------------------------------
    st.markdown(f"""
    <div class="grid grid-cols-3 gap-6 mt-8">
      <div class="bg-white rounded-xl shadow p-6">
        <p class="text-gray-500">Probabilité de churn</p>
        <p class="text-4xl font-bold text-{color}-500">{probability*100:.2f}%</p>
      </div>

      <div class="bg-white rounded-xl shadow p-6">
        <p class="text-gray-500">Statut client</p>
        <p class="text-2xl font-bold text-{color}-600">{churn_label}</p>
      </div>

      <div class="bg-white rounded-xl shadow p-6">
        <p class="text-gray-500">Ancienneté</p>
        <p class="text-2xl font-bold">{tenure} mois</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------
    # GRAPHIQUE
    # --------------------------------------------------
    st.markdown("## 📊 Visualisation du risque")

    fig, ax = plt.subplots()
    ax.bar(
        ["Churn", "Non Churn"],
        [probability, 1 - probability],
        color=[color, "green" if color=="red" else "red"]
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilité")
    ax.set_title("Probabilité de churn")
    st.pyplot(fig)

    # --------------------------------------------------
    # MESSAGE MÉTIER
    # --------------------------------------------------
    if prediction == 1:
        st.error("⚠️ Action recommandée : proposer une offre de fidélisation.")
    else:
        st.success("✅ Aucun risque immédiat détecté.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<hr class="mt-10">
<p class="text-center text-gray-400 text-sm">
Projet IA – Prédiction du churn client | Streamlit + Machine Learning
</p>
""", unsafe_allow_html=True)
