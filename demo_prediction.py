import joblib
import numpy as np
from datetime import datetime

# Load the trained model and scaler
model = joblib.load('fraud_detection_model.pkl')
scaler = joblib.load('feature_scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')

def predict_fraud_demo(input_features_dict):
    """
    Demo prediction function
    """
    # Prepare input in the correct order
    input_array = []
    for col in feature_columns:
        if col not in input_features_dict:
            raise ValueError(f"Missing required feature: {col}")
        input_array.append(input_features_dict[col])
    
    # Convert to numpy array and reshape
    input_array = np.array(input_array).reshape(1, -1)
    
    # Scale the input
    input_scaled = scaler.transform(input_array)
    
    # Get prediction and probability
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    # Determine confidence level
    if probability < 0.3:
        confidence = "Low"
    elif probability < 0.7:
        confidence = "Medium"
    else:
        confidence = "High"
    
    result = {
        'prediction': 'Fraud' if prediction == 1 else 'Not Fraud',
        'probability': float(probability),
        'confidence': confidence
    }
    
    return result

def demo_scenarios():
    """Test different scenarios"""
    print("=" * 60)
    print("FRAUD DETECTION DEMO")
    print("=" * 60)
    
    # Current time for time-based features
    current_time = datetime.now()
    
    scenarios = [
        {
            "name": "Normal Transaction",
            "features": {
                "credit_card_limit": 10000,
                "transaction_dollar_amount": 50,
                "amount_ratio": 0.005,
                "transactions_last_24h": 3,
                "avg_amount_per_user": 75,
                "amount_deviation": 0.33,
                "transaction_velocity": 0.5,
                "hour": current_time.hour,
                "day": current_time.day,
                "month": current_time.month,
                "day_of_week": current_time.weekday(),
                "is_weekend": 1 if current_time.weekday() >= 5 else 0,
                "long_diff": 0.1,
                "lat_diff": 0.1
            }
        },
        {
            "name": "High Amount Transaction",
            "features": {
                "credit_card_limit": 10000,
                "transaction_dollar_amount": 8000,
                "amount_ratio": 0.8,
                "transactions_last_24h": 2,
                "avg_amount_per_user": 75,
                "amount_deviation": 105.33,
                "transaction_velocity": 0.3,
                "hour": 2,  # Late night
                "day": current_time.day,
                "month": current_time.month,
                "day_of_week": current_time.weekday(),
                "is_weekend": 1 if current_time.weekday() >= 5 else 0,
                "long_diff": 0.1,
                "lat_diff": 0.1
            }
        },
        {
            "name": "Exceeds Credit Limit",
            "features": {
                "credit_card_limit": 5000,
                "transaction_dollar_amount": 6000,
                "amount_ratio": 1.2,
                "transactions_last_24h": 5,
                "avg_amount_per_user": 100,
                "amount_deviation": 59.0,
                "transaction_velocity": 1.0,
                "hour": current_time.hour,
                "day": current_time.day,
                "month": current_time.month,
                "day_of_week": current_time.weekday(),
                "is_weekend": 1 if current_time.weekday() >= 5 else 0,
                "long_diff": 0.1,
                "lat_diff": 0.1
            }
        },
        {
            "name": "Unusual Location",
            "features": {
                "credit_card_limit": 10000,
                "transaction_dollar_amount": 200,
                "amount_ratio": 0.02,
                "transactions_last_24h": 1,
                "avg_amount_per_user": 150,
                "amount_deviation": 0.33,
                "transaction_velocity": 0.2,
                "hour": current_time.hour,
                "day": current_time.day,
                "month": current_time.month,
                "day_of_week": current_time.weekday(),
                "is_weekend": 1 if current_time.weekday() >= 5 else 0,
                "long_diff": 5.0,  # Unusual location
                "lat_diff": 3.0
            }
        },
        {
            "name": "High Frequency",
            "features": {
                "credit_card_limit": 10000,
                "transaction_dollar_amount": 100,
                "amount_ratio": 0.01,
                "transactions_last_24h": 15,  # High frequency
                "avg_amount_per_user": 80,
                "amount_deviation": 0.25,
                "transaction_velocity": 2.0,
                "hour": current_time.hour,
                "day": current_time.day,
                "month": current_time.month,
                "day_of_week": current_time.weekday(),
                "is_weekend": 1 if current_time.weekday() >= 5 else 0,
                "long_diff": 0.1,
                "lat_diff": 0.1
            }
        }
    ]
    
    for scenario in scenarios:
        print(f"\n--- {scenario['name']} ---")
        result = predict_fraud_demo(scenario['features'])
        print(f"Prediction: {result['prediction']}")
        print(f"Probability: {result['probability']:.4f}")
        print(f"Confidence: {result['confidence']}")
        
        # Show key indicators
        if scenario['name'] == "High Amount Transaction":
            print(f"Key Indicator: High amount ratio ({scenario['features']['amount_ratio']})")
        elif scenario['name'] == "Exceeds Credit Limit":
            print(f"Key Indicator: Amount > limit ({scenario['features']['transaction_dollar_amount']} > {scenario['features']['credit_card_limit']})")
        elif scenario['name'] == "Unusual Location":
            print(f"Key Indicator: Geographic anomaly (long_diff: {scenario['features']['long_diff']}, lat_diff: {scenario['features']['lat_diff']})")
        elif scenario['name'] == "High Frequency":
            print(f"Key Indicator: High transaction frequency ({scenario['features']['transactions_last_24h']} in 24h)")

if __name__ == "__main__":
    demo_scenarios()
