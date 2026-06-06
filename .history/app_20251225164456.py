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
        tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
        monthly = st.number_input("Charges mensuelles ($)", 0.0, 200.0, 70.0)
        total = st.number_input("Charges totales ($)", 0.0, 10000.0, 1000.0)
        gender = st.selectbox("Genre", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])

    with col2:
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        phone_service = st.selectbox("PhoneService", ["Yes", "No"])
        multiple_lines = st.selectbox("MultipleLines", ["Yes", "No", "No phone service"])
        paperless_billing = st.selectbox("PaperlessBilling", ["Yes", "No"])

    with col3:
        contract = st.selectbox(
            "Type de contrat",
            ["Month-to-month", "One year", "Two year"]
        )
        payment = st.selectbox(
            "Méthode de paiement",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        internet = st.selectbox(
            "Service Internet",
            ["DSL", "Fiber optic", "No"]
        )
        tech = st.selectbox(
            "Support technique",
            ["Yes", "No"]
        )
        online_security = st.selectbox(
            "Sécurité en ligne",
            ["Yes", "No"]
        )
        online_backup = st.selectbox("Backup en ligne", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Protection appareil", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    submit = st.form_submit_button("🔍 Prédire le churn")

# --------------------------------------------------
# PRÉDICTION
# --------------------------------------------------
if submit:
    # Création du DataFrame avec toutes les colonnes attendues par le pipeline
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    churn_label = "Client à risque de churn" if prediction == 1 else "Client fidèle"
    color = "red" if prediction == 1 else "green"

    # --------------------------------------------------
    # AFFICHAGE RÉSULTATS (CARTES)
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
        color=[color, "gray"]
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
