"""
Test Cardiovascular Disease Prediction Model
"""

import torch
import pandas as pd
import numpy as np
import joblib
from cardio_disease_prediction import CardioClassifier
import os

def load_model_and_predict():
    """Load the trained model and make predictions on test cases"""
    
    print("="*60)
    print("CARDIOVASCULAR DISEASE PREDICTION - MODEL TESTING")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists('cardio_model_complete.pth'):
        print("❌ Model file not found! Please train the model first.")
        return
    
    # Load the model
    print("📁 Loading trained model...")
    checkpoint = torch.load('cardio_model_complete.pth', map_location='cpu', weights_only=False)
    
    # Recreate model architecture
    model = CardioClassifier(input_size=checkpoint['input_size'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load scaler and feature columns
    scaler = checkpoint['scaler']
    feature_columns = checkpoint['feature_columns']
    
    print("✅ Model loaded successfully!")
    print(f"📊 Model metrics from training:")
    print(f"   - Accuracy: {checkpoint['metrics']['accuracy']*100:.2f}%")
    print(f"   - ROC-AUC: {checkpoint['metrics']['roc_auc']:.4f}")
    print(f"   - F1-Score: {checkpoint['metrics']['f1_score']:.4f}")
    
    # Test cases based on realistic scenarios
    test_cases = [
        {
            'name': '🧍 Healthy Young Adult',
            'description': 'Low risk individual with normal vitals',
            'features': {
                'age': 35.0, 'gender': 2, 'height': 175.0, 'weight': 70.0,
                'ap_hi': 120.0, 'ap_lo': 80.0, 'cholesterol': 1, 'gluc': 1,
                'smoke': 0, 'alco': 0, 'active': 1
            }
        },
        {
            'name': '👵 Elderly with Hypertension',
            'description': 'Moderate risk due to age and blood pressure',
            'features': {
                'age': 65.0, 'gender': 2, 'height': 160.0, 'weight': 75.0,
                'ap_hi': 145.0, 'ap_lo': 95.0, 'cholesterol': 2, 'gluc': 1,
                'smoke': 0, 'alco': 0, 'active': 1
            }
        },
        {
            'name': '🚬 High-Risk Patient',
            'description': 'Multiple risk factors present',
            'features': {
                'age': 58.0, 'gender': 1, 'height': 155.0, 'weight': 90.0,
                'ap_hi': 160.0, 'ap_lo': 100.0, 'cholesterol': 3, 'gluc': 2,
                'smoke': 1, 'alco': 1, 'active': 0
            }
        },
        {
            'name': '🏃‍♂️ Active Middle-Aged',
            'description': 'Healthy lifestyle but borderline cholesterol',
            'features': {
                'age': 52.0, 'gender': 1, 'height': 170.0, 'weight': 78.0,
                'ap_hi': 125.0, 'ap_lo': 82.0, 'cholesterol': 2, 'gluc': 1,
                'smoke': 0, 'alco': 0, 'active': 1
            }
        }
    ]
    
    print(f"\n🧪 Running {len(test_cases)} test cases...")
    print("="*60)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print(f"   Description: {test_case['description']}")
        
        # Prepare features in correct order
        feature_values = [test_case['features'][col] for col in feature_columns]
        
        # Create DataFrame and scale
        input_df = pd.DataFrame([feature_values], columns=feature_columns)
        scaled_input = scaler.transform(input_df)
        input_tensor = torch.FloatTensor(scaled_input)
        
        # Make prediction
        with torch.no_grad():
            probability = model(input_tensor).item()
            prediction = 1 if probability >= 0.5 else 0
        
        # Display results
        print(f"   📋 Input Features:")
        print(f"      - Age: {test_case['features']['age']} years")
        print(f"      - Gender: {'Male' if test_case['features']['gender'] == 2 else 'Female'}")
        print(f"      - Height: {test_case['features']['height']} cm, Weight: {test_case['features']['weight']} kg")
        print(f"      - BP: {test_case['features']['ap_hi']}/{test_case['features']['ap_lo']} mmHg")
        print(f"      - Cholesterol: {['Normal', 'Above Normal', 'Well Above'][test_case['features']['cholesterol']-1]}")
        print(f"      - Glucose: {['Normal', 'Above Normal', 'Well Above'][test_case['features']['gluc']-1]}")
        print(f"      - Smoker: {'Yes' if test_case['features']['smoke'] == 1 else 'No'}")
        print(f"      - Alcohol: {'Yes' if test_case['features']['alco'] == 1 else 'No'}")
        print(f"      - Active: {'Yes' if test_case['features']['active'] == 1 else 'No'}")
        
        print(f"   🎯 Prediction Results:")
        print(f"      - Disease Probability: {probability:.4f} ({probability*100:.2f}%)")
        print(f"      - Prediction: {'🟥 DISEASE DETECTED' if prediction == 1 else '🟩 NO DISEASE'}")
        
        # Risk assessment
        if probability < 0.3:
            risk_level = "🟢 LOW RISK"
        elif probability < 0.7:
            risk_level = "🟡 MODERATE RISK"
        else:
            risk_level = "🔴 HIGH RISK"
        
        print(f"      - Risk Level: {risk_level}")
        
        # Recommendations
        if probability > 0.7:
            print(f"   💡 Recommendations: Consult cardiologist immediately, lifestyle changes needed")
        elif probability > 0.3:
            print(f"   💡 Recommendations: Regular checkups, improve diet and exercise")
        else:
            print(f"   💡 Recommendations: Maintain healthy lifestyle")
    
    # Interactive testing
    print(f"\n" + "="*60)
    print("🎮 INTERACTIVE TESTING")
    print("="*60)
    
    while True:
        try:
            print(f"\nEnter patient details (or 'quit' to exit):")
            
            age = float(input("Age (years): "))
            if age == 'quit':
                break
                
            gender = int(input("Gender (1=Female, 2=Male): "))
            height = float(input("Height (cm): "))
            weight = float(input("Weight (kg): "))
            ap_hi = float(input("Systolic BP (mmHg): "))
            ap_lo = float(input("Diastolic BP (mmHg): "))
            cholesterol = int(input("Cholesterol (1=Normal, 2=Above, 3=Well Above): "))
            gluc = int(input("Glucose (1=Normal, 2=Above, 3=Well Above): "))
            smoke = int(input("Smoker (0=No, 1=Yes): "))
            alco = int(input("Alcohol (0=No, 1=Yes): "))
            active = int(input("Active (0=No, 1=Yes): "))
            
            # Prepare input
            feature_values = [age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active]
            input_df = pd.DataFrame([feature_values], columns=feature_columns)
            scaled_input = scaler.transform(input_df)
            input_tensor = torch.FloatTensor(scaled_input)
            
            # Prediction
            with torch.no_grad():
                probability = model(input_tensor).item()
                prediction = 1 if probability >= 0.5 else 0
            
            print(f"\n🎯 PREDICTION RESULTS:")
            print(f"   - Disease Probability: {probability:.4f} ({probability*100:.2f}%)")
            print(f"   - Prediction: {'🟥 DISEASE DETECTED' if prediction == 1 else '🟩 NO DISEASE'}")
            
            if probability < 0.3:
                print(f"   - Risk Level: 🟢 LOW RISK")
                print(f"   💡 Maintain your healthy lifestyle!")
            elif probability < 0.7:
                print(f"   - Risk Level: 🟡 MODERATE RISK")
                print(f"   💡 Consider lifestyle improvements and regular checkups")
            else:
                print(f"   - Risk Level: 🔴 HIGH RISK")
                print(f"   💡 Please consult a healthcare professional")
                
        except ValueError:
            print("❌ Invalid input. Please enter numeric values.")
        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            break

if __name__ == "__main__":
    load_model_and_predict()