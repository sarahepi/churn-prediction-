import streamlit as st
import pandas as pd
import pickle

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    with open("churn_pipeline.pkl", "rb") as f:
        return pickle.load(f)

# ================= ENCODING =================
def encode_inputs(num, cat):
    df = pd.DataFrame([num])

    df['gender_Male'] = 1 if cat['gender'] == 'Male' else 0
    df['Partner_Yes'] = 1 if cat['Partner'] == 'Yes' else 0
    df['Dependents_Yes'] = 1 if cat['Dependents'] == 'Yes' else 0
    df['PhoneService_Yes'] = 1 if cat['PhoneService'] == 'Yes' else 0

    df['MultipleLines_No phone service'] = 1 if cat['MultipleLines'] == 'No phone service' else 0
    df['MultipleLines_Yes'] = 1 if cat['MultipleLines'] == 'Yes' else 0

    df['InternetService_Fiber optic'] = 1 if cat['InternetService'] == 'Fiber optic' else 0
    df['InternetService_No'] = 1 if cat['InternetService'] == 'No' else 0

    df['OnlineSecurity_No internet service'] = 1 if cat['OnlineSecurity'] == 'No internet service' else 0
    df['OnlineSecurity_Yes'] = 1 if cat['OnlineSecurity'] == 'Yes' else 0

    df['OnlineBackup_No internet service'] = 1 if cat['OnlineBackup'] == 'No internet service' else 0
    df['OnlineBackup_Yes'] = 1 if cat['OnlineBackup'] == 'Yes' else 0

    df['DeviceProtection_No internet service'] = 1 if cat['DeviceProtection'] == 'No internet service' else 0
    df['DeviceProtection_Yes'] = 1 if cat['DeviceProtection'] == 'Yes' else 0

    df['TechSupport_No internet service'] = 1 if cat['TechSupport'] == 'No internet service' else 0
    df['TechSupport_Yes'] = 1 if cat['TechSupport'] == 'Yes' else 0

    df['StreamingTV_No internet service'] = 1 if cat['StreamingTV'] == 'No internet service' else 0
    df['StreamingTV_Yes'] = 1 if cat['StreamingTV'] == 'Yes' else 0

    df['StreamingMovies_No internet service'] = 1 if cat['StreamingMovies'] == 'No internet service' else 0
    df['StreamingMovies_Yes'] = 1 if cat['StreamingMovies'] == 'Yes' else 0

    df['Contract_One year'] = 1 if cat['Contract'] == 'One year' else 0
    df['Contract_Two year'] = 1 if cat['Contract'] == 'Two year' else 0

    df['PaperlessBilling_Yes'] = 1 if cat['PaperlessBilling'] == 'Yes' else 0

    df['PaymentMethod_Credit card (automatic)'] = 1 if cat['PaymentMethod'] == 'Credit card (automatic)' else 0
    df['PaymentMethod_Electronic check'] = 1 if cat['PaymentMethod'] == 'Electronic check' else 0
    df['PaymentMethod_Mailed check'] = 1 if cat['PaymentMethod'] == 'Mailed check' else 0

    return df

# ================= MAIN =================
def main():
    model = load_model()

    st.title("📊 Customer Churn Prediction")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
        Partner = st.selectbox("Partner", ["No", "Yes"])
        Dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure", 0, 72, 12)

    with col2:
        MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, MonthlyCharges * tenure)
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["No", "Yes"])
        PaymentMethod = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    PhoneService = st.selectbox("Phone Service", ["No", "Yes"])
    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"] if PhoneService == "Yes" else ["No phone service"]
    )
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    OnlineBackup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    TechSupport = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    if st.button("🔍 Predict Churn"):
        num = {
            "SeniorCitizen": SeniorCitizen,
            "tenure": tenure,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }

        cat = {
            "gender": gender,
            "Partner": Partner,
            "Dependents": Dependents,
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
            "PaymentMethod": PaymentMethod
        }

        X = encode_inputs(num, cat)
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1]

        if pred == 1:
            st.error(f"⚠️ Customer WILL CHURN (Probability: {prob:.2%})")
        else:
            st.success(f"✅ Customer WILL NOT CHURN (Probability: {1 - prob:.2%})")

if __name__ == "__main__":
    main()
