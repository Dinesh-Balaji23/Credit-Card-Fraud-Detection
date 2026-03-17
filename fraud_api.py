from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
from datetime import datetime
import pandas as pd
from frontend_inputs import FrontendInputProcessor

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load('fraud_detection_model.pkl')
scaler = joblib.load('feature_scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')

# Initialize frontend input processor
frontend_processor = FrontendInputProcessor()

@app.route('/')
def home():
    """Serve the frontend HTML page"""
    return render_template('index.html')

def calculate_derived_features(input_data):
    """Calculate features that depend on historical data"""
    # In a real production system, these would come from a database
    # For demo purposes, we'll use reasonable defaults
    
    features = input_data.copy()
    
    # Default values for features that require historical data
    # In production, these would be calculated from user's transaction history
    features['transactions_last_24h'] = 3.0  # Average transactions per day
    features['avg_amount_per_user'] = 75.0  # User's average transaction amount
    features['transaction_velocity'] = 0.5  # Transactions per hour
    features['long_diff'] = 0.1  # Small location deviation
    features['lat_diff'] = 0.1   # Small location deviation
    
    # Calculate derived features
    features['amount_ratio'] = features['transaction_dollar_amount'] / features['credit_card_limit']
    features['amount_deviation'] = abs(features['transaction_dollar_amount'] - features['avg_amount_per_user']) / features['avg_amount_per_user']
    
    # Time-based features
    current_time = datetime.now()
    features['hour'] = current_time.hour
    features['day'] = current_time.day
    features['month'] = current_time.month
    features['day_of_week'] = current_time.weekday()
    features['is_weekend'] = 1 if current_time.weekday() >= 5 else 0
    
    return features

@app.route('/predict', methods=['POST'])
def predict_fraud():
    """API endpoint for fraud prediction"""
    try:
        # Get input data
        data = request.get_json()
        
        # Check if this is frontend input or direct model input
        if 'transaction_amount' in data:
            # Frontend input - convert to model features
            model_features = frontend_processor.process_frontend_inputs(data)
        else:
            # Direct model input
            model_features = data
        
        # Validate required fields
        required_fields = feature_columns
        for field in required_fields:
            if field not in model_features:
                return jsonify({'error': f'Missing required feature: {field}'}), 400
        
        # Prepare input in correct order
        input_array = []
        for col in feature_columns:
            input_array.append(model_features[col])
        
        # Convert and scale
        input_array = np.array(input_array).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        # Determine confidence
        if probability < 0.3:
            confidence = "Low"
        elif probability < 0.7:
            confidence = "Medium"
        else:
            confidence = "High"
        
        # Prepare response
        result = {
            'prediction': 'Fraud' if prediction == 1 else 'Not Fraud',
            'probability': float(probability),
            'confidence': confidence,
            'timestamp': datetime.now().isoformat(),
            'input_features': model_features
        }
        
        # Add risk level
        if prediction == 1:
            if probability > 0.8:
                result['risk_level'] = 'HIGH'
            elif probability > 0.6:
                result['risk_level'] = 'MEDIUM'
            else:
                result['risk_level'] = 'LOW'
        else:
            result['risk_level'] = 'MINIMAL'
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': True
    })

@app.route('/features', methods=['GET'])
def get_features():
    """Get required features for prediction"""
    return jsonify({
        'required_features': feature_columns,
        'description': {
            'credit_card_limit': 'Maximum credit limit for the card',
            'transaction_dollar_amount': 'Current transaction amount',
            'amount_ratio': 'Transaction amount divided by credit limit',
            'transactions_last_24h': 'Number of transactions in last 24 hours',
            'avg_amount_per_user': 'User historical average transaction amount',
            'amount_deviation': 'Deviation from user normal spending pattern',
            'transaction_velocity': 'Transactions per hour for this user',
            'hour': 'Hour of transaction (0-23)',
            'day': 'Day of month (1-31)',
            'month': 'Month (1-12)',
            'day_of_week': 'Day of week (0=Monday, 6=Sunday)',
            'is_weekend': 'Whether transaction is on weekend (0/1)',
            'long_diff': 'Longitude deviation from user average location',
            'lat_diff': 'Latitude deviation from user average location'
        }
    })

if __name__ == '__main__':
    print("Starting Fraud Detection API...")
    print("Available endpoints:")
    print("  POST /predict - Make fraud prediction")
    print("  GET /health - Health check")
    print("  GET /features - Get required features")
    print("\nExample usage:")
    print("curl -X POST http://localhost:5000/predict \\")
    print("  -H 'Content-Type: application/json' \\")
    print("  -d '{\"credit_card_limit\": 10000, \"transaction_dollar_amount\": 5000}'")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
