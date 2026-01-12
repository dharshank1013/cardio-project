"""
Cardiovascular Disease Prediction - Web Interface
Simple Streamlit app for predictions
"""

import streamlit as st
import torch
import pandas as pd
import numpy as np
import os
import sys

# Add the current directory to path to import our model
sys.path.append('.')

try:
    from cardio_disease_prediction import CardioClassifier
except ImportError:
    st.error("❌ Could not import model. Please make sure cardio_disease_prediction_fixed.py is in the same directory.")
    st.stop()

# Configure the page
st.set_page_config(
    page_title="Cardio Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #e63946;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 2px solid #ddd;
    }
    .low-risk {
        background-color: #d4edda;
        border-color: #c3e6cb;
        color: #155724;
    }
    .medium-risk {
        background-color: #fff3cd;
        border-color: #ffeaa7;
        color: #856404;
    }
    .high-risk {
        background-color: #f8d7da;
        border-color: #f5c6cb;
        color: #721c24;
    }
    .feature-input {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    try:
        if not os.path.exists('cardio_model_complete.pth'):
            st.error("❌ Model file not found! Please train the model first.")
            return None, None, None
        
        # FIX: Add weights_only=False to handle scikit-learn objects
        checkpoint = torch.load('cardio_model_complete.pth', map_location='cpu', weights_only=False)
        
        model = CardioClassifier(input_size=checkpoint['input_size'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, checkpoint['scaler'], checkpoint['feature_columns']
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None, None, None

def predict_risk(model, scaler, feature_columns, input_data):
    """Make prediction for input data"""
    try:
        input_df = pd.DataFrame([input_data], columns=feature_columns)
        scaled_input = scaler.transform(input_df)
        input_tensor = torch.FloatTensor(scaled_input)
        
        with torch.no_grad():
            probability = model(input_tensor).item()
            prediction = 1 if probability >= 0.5 else 0
        
        return probability, prediction
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
        return None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">❤️ Cardiovascular Disease Predictor</h1>', unsafe_allow_html=True)
    
    # Load model
    model, scaler, feature_columns = load_model()
    
    if model is None:
        return
    
    # Sidebar for model info
    with st.sidebar:
        st.header("📊 Model Information")
        st.info("""
        This AI model predicts cardiovascular disease risk based on:
        - Demographic data
        - Vital signs
        - Lifestyle factors
        - Medical history
        """)
        
        st.header("⚙️ How to Use")
        st.write("""
        1. Fill in the patient information
        2. Click 'Predict Risk'
        3. Review results and recommendations
        """)
        
        st.header("📈 Model Performance")
        st.metric("Accuracy", "73%")
        st.metric("ROC-AUC", "0.79")
        st.metric("Training Data", "70,000 patients")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("👤 Patient Information")
        
        # Create input form
        with st.form("patient_form"):
            st.subheader("Demographics")
            col1a, col2a = st.columns(2)
            
            with col1a:
                age = st.slider("Age (years)", min_value=20.0, max_value=80.0, value=50.0, step=1.0)
                gender = st.radio("Gender", options=[1, 2], format_func=lambda x: "Female" if x == 1 else "Male")
                height = st.slider("Height (cm)", min_value=140.0, max_value=200.0, value=170.0, step=1.0)
            
            with col2a:
                weight = st.slider("Weight (kg)", min_value=40.0, max_value=150.0, value=70.0, step=1.0)
                bmi = weight / ((height/100) ** 2)
                st.metric("BMI", f"{bmi:.1f}")
            
            st.subheader("Vital Signs")
            col1b, col2b = st.columns(2)
            
            with col1b:
                ap_hi = st.slider("Systolic BP (mmHg)", min_value=80, max_value=200, value=120)
            
            with col2b:
                ap_lo = st.slider("Diastolic BP (mmHg)", min_value=60, max_value=120, value=80)
            
            st.subheader("Medical History")
            col1c, col2c = st.columns(2)
            
            with col1c:
                cholesterol = st.selectbox(
                    "Cholesterol Level",
                    options=[1, 2, 3],
                    format_func=lambda x: ["Normal", "Above Normal", "Well Above Normal"][x-1]
                )
                gluc = st.selectbox(
                    "Glucose Level",
                    options=[1, 2, 3],
                    format_func=lambda x: ["Normal", "Above Normal", "Well Above Normal"][x-1]
                )
            
            with col2c:
                smoke = st.radio("Smoking", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                alco = st.radio("Alcohol Consumption", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                active = st.radio("Physical Activity", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Submit button
            submitted = st.form_submit_button("🔍 Predict Cardiovascular Risk")
    
    with col2:
        st.header("🎯 Risk Prediction")
        
        if submitted:
            # Prepare input data
            input_data = [age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active]
            
            # Make prediction
            probability, prediction = predict_risk(model, scaler, feature_columns, input_data)
            
            if probability is not None:
                # Display results
                risk_percentage = probability * 100
                
                # Determine risk level and styling
                if risk_percentage < 30:
                    risk_level = "LOW RISK"
                    risk_class = "low-risk"
                    emoji = "🟢"
                    recommendation = "Maintain your healthy lifestyle with regular checkups."
                elif risk_percentage < 70:
                    risk_level = "MODERATE RISK"
                    risk_class = "medium-risk"
                    emoji = "🟡"
                    recommendation = "Consider lifestyle improvements and consult your doctor."
                else:
                    risk_level = "HIGH RISK"
                    risk_class = "high-risk"
                    emoji = "🔴"
                    recommendation = "Please consult a healthcare professional immediately."
                
                # Display prediction box
                st.markdown(f'<div class="prediction-box {risk_class}">', unsafe_allow_html=True)
                st.subheader(f"{emoji} {risk_level}")
                st.metric("Disease Probability", f"{risk_percentage:.1f}%")
                
                st.write(f"**Prediction:** {'Disease Detected' if prediction == 1 else 'No Disease'}")
                st.write(f"**Recommendation:** {recommendation}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Additional insights
                st.subheader("📋 Risk Factors Analysis")
                
                risk_factors = []
                if age > 60:
                    risk_factors.append("Age > 60 years")
                if bmi > 25:
                    risk_factors.append(f"BMI {bmi:.1f} (Overweight)")
                if ap_hi > 140 or ap_lo > 90:
                    risk_factors.append("Elevated blood pressure")
                if cholesterol > 1:
                    risk_factors.append("Elevated cholesterol")
                if gluc > 1:
                    risk_factors.append("Elevated glucose")
                if smoke == 1:
                    risk_factors.append("Smoking")
                if active == 0:
                    risk_factors.append("Sedentary lifestyle")
                
                if risk_factors:
                    st.write("Identified risk factors:")
                    for factor in risk_factors:
                        st.write(f"• {factor}")
                else:
                    st.write("✅ No significant risk factors identified")
            
            else:
                st.error("❌ Could not make prediction. Please check your inputs.")
        
        else:
            # Placeholder before prediction
            st.info("👆 Fill in the patient information and click 'Predict Risk' to see results here.")
            
            # Sample risk indicators
            st.subheader("📊 Normal Ranges")
            st.write("• Blood Pressure: < 120/80 mmHg")
            st.write("• BMI: 18.5 - 24.9")
            st.write("• Cholesterol: Normal")
            st.write("• Glucose: Normal")
            
            st.subheader("⚠️ Risk Factors")
            st.write("• Age > 50 years")
            st.write("• High blood pressure")
            st.write("• Elevated cholesterol")
            st.write("• Smoking")
            st.write("• Sedentary lifestyle")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        <i>This tool provides AI-powered risk assessment and is not a substitute for professional medical advice. 
        Always consult healthcare professionals for medical decisions.</i>
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()