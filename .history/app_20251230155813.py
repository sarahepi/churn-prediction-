import streamlit as st
import pandas as pd
import pickle

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== STYLE ==================
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1E3A8A;
    text-align: center;
    margin-bottom: 2rem;
}
.prediction-box {
    padding: 20px;
    border-radius: 10px;
    margin: 20px 0;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
}
.churn-yes {
    background-color: #FEE2E2;
    color: #DC2626;
    border: 2px solid #DC2626;
}
.churn-no {
    background-color: #D1FAE5;
    color: #059669;
    border: 2px solid #059669;
}
.stButton button {
    width: 100%;
    background-color: #3B82F6;
    color: white;
    font-weight: bold;
    padding: 0.75rem;
    border-radius: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ================== LOAD MODEL ==================
@st.cache_resource
def load_model():
    try:
        with open("churn_pipeline.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement du modèle : {e}")
        return None

# ================== INPUT FORM ==================
def user_inputs():
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction</h1>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("👤 Customer Info")

        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        Partner = st.selectbox("Partner", ["No", "Yes"])
        Dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("💳 Billing")

        MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, MonthlyCharges * tenure)
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["No", "Yes"])
        PaymentMethod = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    st.subheader("📡 Services")

    s1, s2, s3 = st.columns(3)

    with s1:
        PhoneService = st.selectbox("Phone Service", ["No", "Yes"])
        MultipleLines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"] if PhoneService == "Yes" else ["No phone service"]
        )
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    with s2:
        OnlineSecurity = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    with s3:
        TechSupport = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    return pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

# ================== DISPLAY RESULT ==================
def show_prediction(pred, prob):
    if pred == 1:
        st.markdown(f"""
        <div class="prediction-box churn-yes">
            ⚠️ Customer WILL CHURN<br>
            Probability: {prob:.2%}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="prediction-box churn-no">
            ✅ Customer WILL NOT CHURN<br>
            Probability: {prob:.2%}
        </div>
        """, unsafe_allow_html=True)

# ================== MAIN ==================
def main():
    pipeline = load_model()
    if pipeline is None:
        return

    with st.sidebar:
        st.title("ℹ️ About")
        st.write("""
        This app predicts customer churn using a trained ML pipeline.
        All preprocessing is handled inside the model pipeline.
        """)

    input_df = user_inputs()

    if st.button("🔍 Predict Churn"):
        with st.spinner("Predicting..."):
            pred = pipeline.predict(input_df)[0]
            proba = pipeline.predict_proba(input_df)[0][1]
            show_prediction(pred, proba)

            with st.expander("📄 Input Summary"):
                st.dataframe(input_df)

# ================== RUN ==================
if __name__ == "__main__":
    main()
