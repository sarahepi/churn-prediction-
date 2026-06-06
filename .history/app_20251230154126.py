import streamlit as st
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

# Set page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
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

@st.cache_resource
def load_model():
    """Load the trained pipeline model"""
    try:
        with open('churn_pipeline.pkl', 'rb') as file:
            pipeline = pickle.load(file)
        return pipeline
    except FileNotFoundError:
        st.error("Model file 'churn_pipeline.pkl' not found. Please ensure it's in the same directory.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def create_user_input_features():
    """Create input widgets for all features"""
    
    # Initialize dictionary to store inputs
    user_inputs = {}
    
    # Header
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Customer Demographics")
        
        # Senior Citizen
        user_inputs['SeniorCitizen'] = st.selectbox(
            "Senior Citizen",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            help="Is the customer a senior citizen?"
        )
        
        # Gender
        gender = st.selectbox(
            "Gender",
            options=["Female", "Male"],
            help="Customer's gender"
        )
        # Note: gender_Male will be encoded later
        
        # Partner
        partner = st.selectbox(
            "Has Partner",
            options=["No", "Yes"],
            help="Does the customer have a partner?"
        )
        # Note: Partner_Yes will be encoded later
        
        # Dependents
        dependents = st.selectbox(
            "Has Dependents",
            options=["No", "Yes"],
            help="Does the customer have dependents?"
        )
        # Note: Dependents_Yes will be encoded later
        
    with col2:
        st.subheader("💰 Billing Information")
        
        # Monthly Charges
        user_inputs['MonthlyCharges'] = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0,
            help="Monthly charges for services"
        )
        
        # Tenure
        user_inputs['tenure'] = st.slider(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12,
            help="Number of months the customer has been with the company"
        )
        
        # Total Charges
        user_inputs['TotalCharges'] = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=user_inputs['MonthlyCharges'] * user_inputs['tenure'],
            step=10.0,
            help="Total charges incurred by customer"
        )
        
        # Paperless Billing
        paperless = st.selectbox(
            "Paperless Billing",
            options=["No", "Yes"],
            help="Has the customer opted for paperless billing?"
        )
        # Note: PaperlessBilling_Yes will be encoded later
    
    # Service Information Section
    st.subheader("📱 Service Details")
    service_col1, service_col2, service_col3 = st.columns(3)
    
    with service_col1:
        # Phone Service
        phone_service = st.selectbox(
            "Phone Service",
            options=["No", "Yes"],
            help="Does the customer have phone service?"
        )
        
        # Multiple Lines
        if phone_service == "Yes":
            multiple_lines = st.selectbox(
                "Multiple Lines",
                options=["No", "Yes", "No phone service"],
                help="Does the customer have multiple lines?"
            )
        else:
            multiple_lines = "No phone service"
        
        # Internet Service
        internet_service = st.selectbox(
            "Internet Service",
            options=["DSL", "Fiber optic", "No"],
            help="Type of internet service"
        )
    
    with service_col2:
        # Online Security
        if internet_service == "No":
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"
        else:
            online_security = st.selectbox(
                "Online Security",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have online security?"
            )
            
            online_backup = st.selectbox(
                "Online Backup",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have online backup?"
            )
            
            device_protection = st.selectbox(
                "Device Protection",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have device protection?"
            )
    
    with service_col3:
        if internet_service != "No":
            tech_support = st.selectbox(
                "Tech Support",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have tech support?"
            )
            
            streaming_tv = st.selectbox(
                "Streaming TV",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have streaming TV?"
            )
            
            streaming_movies = st.selectbox(
                "Streaming Movies",
                options=["No", "Yes", "No internet service"],
                help="Does the customer have streaming movies?"
            )
    
    # Contract and Payment Section
    st.subheader("📝 Contract & Payment")
    contract_col1, contract_col2 = st.columns(2)
    
    with contract_col1:
        # Contract Type
        contract = st.selectbox(
            "Contract Type",
            options=["Month-to-month", "One year", "Two year"],
            help="Type of contract"
        )
    
    with contract_col2:
        # Payment Method
        payment_method = st.selectbox(
            "Payment Method",
            options=[
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ],
            help="Customer's preferred payment method"
        )
    
    # Store categorical inputs for later encoding
    categorical_inputs = {
        'gender': gender,
        'Partner': partner,
        'Dependents': dependents,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless,
        'PaymentMethod': payment_method
    }
    
    return user_inputs, categorical_inputs

def preprocess_inputs(numerical_inputs, categorical_inputs):
    """Preprocess user inputs to match model training format"""
    
    # Create a dataframe with numerical inputs
    df = pd.DataFrame([numerical_inputs])
    
    # One-hot encode categorical variables
    categorical_df = pd.DataFrame([categorical_inputs])
    
    # Apply one-hot encoding for each categorical variable
    # This mirrors the preprocessing done during training
    
    # Gender (baseline: Female)
    df['gender_Male'] = 1 if categorical_inputs['gender'] == 'Male' else 0
    
    # Partner (baseline: No)
    df['Partner_Yes'] = 1 if categorical_inputs['Partner'] == 'Yes' else 0
    
    # Dependents (baseline: No)
    df['Dependents_Yes'] = 1 if categorical_inputs['Dependents'] == 'Yes' else 0
    
    # PhoneService (baseline: No)
    df['PhoneService_Yes'] = 1 if categorical_inputs['PhoneService'] == 'Yes' else 0
    
    # MultipleLines (baseline: No, categories: 'No phone service', 'Yes')
    df['MultipleLines_No phone service'] = 1 if categorical_inputs['MultipleLines'] == 'No phone service' else 0
    df['MultipleLines_Yes'] = 1 if categorical_inputs['MultipleLines'] == 'Yes' else 0
    
    # InternetService (baseline: DSL, categories: 'Fiber optic', 'No')
    df['InternetService_Fiber optic'] = 1 if categorical_inputs['InternetService'] == 'Fiber optic' else 0
    df['InternetService_No'] = 1 if categorical_inputs['InternetService'] == 'No' else 0
    
    # OnlineSecurity (baseline: No, categories: 'No internet service', 'Yes')
    df['OnlineSecurity_No internet service'] = 1 if categorical_inputs['OnlineSecurity'] == 'No internet service' else 0
    df['OnlineSecurity_Yes'] = 1 if categorical_inputs['OnlineSecurity'] == 'Yes' else 0
    
    # OnlineBackup (baseline: No, categories: 'No internet service', 'Yes')
    df['OnlineBackup_No internet service'] = 1 if categorical_inputs['OnlineBackup'] == 'No internet service' else 0
    df['OnlineBackup_Yes'] = 1 if categorical_inputs['OnlineBackup'] == 'Yes' else 0
    
    # DeviceProtection (baseline: No, categories: 'No internet service', 'Yes')
    df['DeviceProtection_No internet service'] = 1 if categorical_inputs['DeviceProtection'] == 'No internet service' else 0
    df['DeviceProtection_Yes'] = 1 if categorical_inputs['DeviceProtection'] == 'Yes' else 0
    
    # TechSupport (baseline: No, categories: 'No internet service', 'Yes')
    df['TechSupport_No internet service'] = 1 if categorical_inputs['TechSupport'] == 'No internet service' else 0
    df['TechSupport_Yes'] = 1 if categorical_inputs['TechSupport'] == 'Yes' else 0
    
    # StreamingTV (baseline: No, categories: 'No internet service', 'Yes')
    df['StreamingTV_No internet service'] = 1 if categorical_inputs['StreamingTV'] == 'No internet service' else 0
    df['StreamingTV_Yes'] = 1 if categorical_inputs['StreamingTV'] == 'Yes' else 0
    
    # StreamingMovies (baseline: No, categories: 'No internet service', 'Yes')
    df['StreamingMovies_No internet service'] = 1 if categorical_inputs['StreamingMovies'] == 'No internet service' else 0
    df['StreamingMovies_Yes'] = 1 if categorical_inputs['StreamingMovies'] == 'Yes' else 0
    
    # Contract (baseline: Month-to-month, categories: 'One year', 'Two year')
    df['Contract_One year'] = 1 if categorical_inputs['Contract'] == 'One year' else 0
    df['Contract_Two year'] = 1 if categorical_inputs['Contract'] == 'Two year' else 0
    
    # PaperlessBilling (baseline: No)
    df['PaperlessBilling_Yes'] = 1 if categorical_inputs['PaperlessBilling'] == 'Yes' else 0
    
    # PaymentMethod (baseline: Bank transfer, categories: 'Credit card', 'Electronic check', 'Mailed check')
    df['PaymentMethod_Credit card (automatic)'] = 1 if categorical_inputs['PaymentMethod'] == 'Credit card (automatic)' else 0
    df['PaymentMethod_Electronic check'] = 1 if categorical_inputs['PaymentMethod'] == 'Electronic check' else 0
    df['PaymentMethod_Mailed check'] = 1 if categorical_inputs['PaymentMethod'] == 'Mailed check' else 0
    
    # Ensure all 30 columns are present in the correct order
    expected_columns = [
        'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
        'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
        'MultipleLines_No phone service', 'MultipleLines_Yes',
        'InternetService_Fiber optic', 'InternetService_No',
        'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
        'OnlineBackup_No internet service', 'OnlineBackup_Yes',
        'DeviceProtection_No internet service', 'DeviceProtection_Yes',
        'TechSupport_No internet service', 'TechSupport_Yes',
        'StreamingTV_No internet service', 'StreamingTV_Yes',
        'StreamingMovies_No internet service', 'StreamingMovies_Yes',
        'Contract_One year', 'Contract_Two year',
        'PaperlessBilling_Yes',
        'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check',
        'PaymentMethod_Mailed check'
    ]
    
    # Add any missing columns with value 0
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0
    
    # Reorder columns to match training data
    df = df[expected_columns]
    
    return df

def display_prediction(prediction, probability):
    """Display prediction results in a styled format"""
    
    if prediction == 1:
        st.markdown(f"""
            <div class="prediction-box churn-yes">
                ⚠️ Prediction: Customer WILL CHURN<br>
                <span style="font-size: 1rem;">Probability: {probability[0][1]:.2%}</span>
            </div>
        """, unsafe_allow_html=True)
        
        st.warning("""
            **Recommendations:**
            1. Consider offering a retention discount
            2. Reach out with a customer satisfaction survey
            3. Offer premium feature trial
            4. Review service issues
        """)
    else:
        st.markdown(f"""
            <div class="prediction-box churn-no">
                ✅ Prediction: Customer WILL NOT CHURN<br>
                <span style="font-size: 1rem;">Probability: {probability[0][0]:.2%}</span>
            </div>
        """, unsafe_allow_html=True)
        
        st.success("""
            **Suggestions to maintain loyalty:**
            1. Continue providing excellent service
            2. Consider upselling additional features
            3. Regular check-ins for feedback
        """)

def main():
    """Main function to run the Streamlit app"""
    
    # Load the model
    with st.spinner("Loading prediction model..."):
        pipeline = load_model()
    
    if pipeline is None:
        st.error("Failed to load the model. Please check if 'churn_pipeline.pkl' exists.")
        return
    
    # Sidebar with information
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/2285/2285503.png", width=100)
        st.title("About This App")
        st.markdown("""
            This application predicts customer churn using machine learning.
            
            **How to use:**
            1. Fill in all customer details
            2. Click 'Predict Churn'
            3. View the prediction and recommendations
            
            **Features used:**
            - Demographics
            - Service subscriptions
            - Billing information
            - Contract details
        """)
        
        st.divider()
        
        st.markdown("""
            **Model Info:**
            - Trained on telecom customer data
            - 30 input features
            - Pipeline includes preprocessing
            - Real-time predictions
        """)
    
    # Get user inputs
    numerical_inputs, categorical_inputs = create_user_input_features()
    
    # Create a button for prediction
    if st.button("🔍 Predict Churn", type="primary"):
        with st.spinner("Processing..."):
            try:
                # Preprocess inputs
                input_df = preprocess_inputs(numerical_inputs, categorical_inputs)
                
                # Make prediction
                prediction = pipeline.predict(input_df)
                probability = pipeline.predict_proba(input_df)
                
                # Display results
                display_prediction(prediction[0], probability)
                
                # Show feature importance (if available)
                st.subheader("📈 Prediction Details")
                
                # Display input summary
                with st.expander("View Input Summary"):
                    summary_col1, summary_col2 = st.columns(2)
                    
                    with summary_col1:
                        st.write("**Demographics:**")
                        st.write(f"- Senior Citizen: {'Yes' if numerical_inputs['SeniorCitizen'] == 1 else 'No'}")
                        st.write(f"- Gender: {categorical_inputs['gender']}")
                        st.write(f"- Partner: {categorical_inputs['Partner']}")
                        st.write(f"- Dependents: {categorical_inputs['Dependents']}")
                        st.write(f"- Tenure: {numerical_inputs['tenure']} months")
                    
                    with summary_col2:
                        st.write("**Services:**")
                        st.write(f"- Internet: {categorical_inputs['InternetService']}")
                        st.write(f"- Phone: {categorical_inputs['PhoneService']}")
                        st.write(f"- Contract: {categorical_inputs['Contract']}")
                        st.write(f"- Monthly Charges: ${numerical_inputs['MonthlyCharges']:.2f}")
                        st.write(f"- Total Charges: ${numerical_inputs['TotalCharges']:.2f}")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.info("Please check that all inputs are correctly filled.")

if __name__ == "__main__":
    main()