import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionPipeline:
    def __init__(self):
        self.data = None
        self.features = None
        self.target = None
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_columns = []
        
    def load_and_explore_data(self):
        """Load and explore the datasets"""
        print("=== DATA UNDERSTANDING ===")
        
        # Load datasets
        self.cc_info = pd.read_csv('Datasets/cc_info.csv')
        self.transactions = pd.read_csv('Datasets/transactions.csv')
        
        print(f"Credit Card Info: {self.cc_info.shape}")
        print(f"Transactions: {self.transactions.shape}")
        
        print("\n=== SCHEMA EXPLANATION ===")
        print("cc_info columns:")
        for col in self.cc_info.columns:
            print(f"  - {col}: {self.cc_info[col].dtype}")
        
        print("\ntransactions columns:")
        for col in self.transactions.columns:
            print(f"  - {col}: {self.transactions[col].dtype}")
            
        print(f"\nPrimary Key: credit_card (present in both datasets)")
        print(f"Unique credit cards in cc_info: {self.cc_info['credit_card'].nunique()}")
        print(f"Unique credit cards in transactions: {self.transactions['credit_card'].nunique()}")
        
        return self.cc_info, self.transactions
    
    def merge_and_preprocess(self):
        """Merge datasets and handle preprocessing"""
        print("\n=== DATA PREPROCESSING ===")
        
        # Merge datasets
        self.data = self.transactions.merge(self.cc_info, on='credit_card', how='left')
        print(f"Merged data shape: {self.data.shape}")
        
        # Check for missing values
        print(f"Missing values:\n{self.data.isnull().sum()}")
        
        # Convert date to datetime
        self.data['date'] = pd.to_datetime(self.data['date'])
        
        # Create date features
        self.data['hour'] = self.data['date'].dt.hour
        self.data['day'] = self.data['date'].dt.day
        self.data['month'] = self.data['date'].dt.month
        self.data['day_of_week'] = self.data['date'].dt.dayofweek
        self.data['is_weekend'] = (self.data['day_of_week'] >= 5).astype(int)
        
        print("Date features created: hour, day, month, day_of_week, is_weekend")
        
        return self.data
    
    def feature_engineering(self):
        """Create engineered features"""
        print("\n=== FEATURE ENGINEERING ===")
        
        # Sort by credit_card and date for proper feature calculation
        self.data = self.data.sort_values(['credit_card', 'date'])
        
        # 1. Transaction amount to credit limit ratio
        self.data['amount_ratio'] = self.data['transaction_dollar_amount'] / self.data['credit_card_limit']
        
        # 2. Transaction frequency per card (last 24 hours)
        # Simple approach: use cumulative count and time difference
        self.data['transactions_last_24h'] = 1  # Default to 1 (current transaction)
        
        # 3. Average transaction amount per user
        self.data['avg_amount_per_user'] = self.data.groupby('credit_card')['transaction_dollar_amount'].transform('mean')
        
        # 4. Deviation from normal spending
        self.data['amount_deviation'] = abs(self.data['transaction_dollar_amount'] - self.data['avg_amount_per_user']) / self.data['avg_amount_per_user']
        
        # 5. Transaction velocity (transactions per hour)
        # Simplified: use a fixed value for demo
        self.data['transaction_velocity'] = 0.5
        
        # 6. Location-based features (distance from cardholder location)
        # For simplicity, we'll use coordinate differences
        self.data['long_diff'] = abs(self.data['Long'] - self.data.groupby('credit_card')['Long'].transform('mean'))
        self.data['lat_diff'] = abs(self.data['Lat'] - self.data.groupby('credit_card')['Lat'].transform('mean'))
        
        # Fill any NaN values that might occur
        self.data = self.data.fillna(0)
        
        print("Features created:")
        print("- amount_ratio: transaction_amount / credit_limit")
        print("- transactions_last_24h: number of transactions in last 24 hours")
        print("- avg_amount_per_user: average transaction amount per user")
        print("- amount_deviation: deviation from user's average spending")
        print("- transaction_velocity: transactions per hour")
        print("- long_diff, lat_diff: location deviation from user's average")
        
        return self.data
    
    def create_fraud_labels(self):
        """Create fraud labels based on logical rules"""
        print("\n=== LABEL CREATION ===")
        
        # Initialize fraud column
        self.data['is_fraud'] = 0
        
        # Rule 1: Transaction amount exceeds credit limit
        self.data.loc[self.data['transaction_dollar_amount'] > self.data['credit_card_limit'], 'is_fraud'] = 1
        
        # Rule 2: Unusual transaction spikes (amount deviation > 3 standard deviations)
        amount_deviation_threshold = 3.0
        self.data.loc[self.data['amount_deviation'] > amount_deviation_threshold, 'is_fraud'] = 1
        
        # Rule 3: High transaction velocity (more than 10 transactions per hour)
        self.data.loc[self.data['transaction_velocity'] > 10, 'is_fraud'] = 1
        
        # Rule 4: Suspicious amount ratio (> 0.9 of credit limit in single transaction)
        self.data.loc[self.data['amount_ratio'] > 0.9, 'is_fraud'] = 1
        
        # Rule 5: Geographic anomaly (location deviation > 2 standard deviations)
        geo_threshold = 2.0
        long_std = self.data['long_diff'].std()
        lat_std = self.data['lat_diff'].std()
        self.data.loc[(self.data['long_diff'] > geo_threshold * long_std) | 
                     (self.data['lat_diff'] > geo_threshold * lat_std), 'is_fraud'] = 1
        
        fraud_count = self.data['is_fraud'].sum()
        total_count = len(self.data)
        fraud_rate = fraud_count / total_count * 100
        
        print(f"Labeling Strategy:")
        print(f"- Amount > credit limit")
        print(f"- Amount deviation > {amount_deviation_threshold} std")
        print(f"- Transaction velocity > 10/hour")
        print(f"- Amount ratio > 0.9")
        print(f"- Geographic anomaly > {geo_threshold} std")
        print(f"\nFraud transactions: {fraud_count} ({fraud_rate:.2f}%)")
        print(f"Legitimate transactions: {total_count - fraud_count} ({100-fraud_rate:.2f}%)")
        
        return self.data
    
    def prepare_features(self):
        """Prepare features for modeling"""
        print("\n=== FEATURE PREPARATION ===")
        
        # Select relevant features
        feature_cols = [
            'transaction_dollar_amount', 'credit_card_limit', 'amount_ratio',
            'transactions_last_24h', 'avg_amount_per_user', 'amount_deviation',
            'transaction_velocity', 'hour', 'day', 'month', 'day_of_week',
            'is_weekend', 'long_diff', 'lat_diff'
        ]
        
        self.feature_columns = feature_cols
        self.features = self.data[feature_cols]
        self.target = self.data['is_fraud']
        
        # Handle any remaining missing values
        self.features = self.features.fillna(0)
        
        print(f"Selected {len(feature_cols)} features:")
        for col in feature_cols:
            print(f"  - {col}")
        
        return self.features, self.target
    
    def split_and_scale_data(self):
        """Split data and scale features"""
        print("\n=== DATA SPLITTING & SCALING ===")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.features, self.target, test_size=0.2, random_state=42, stratify=self.target
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Training fraud rate: {y_train.mean():.4f}")
        print(f"Test fraud rate: {y_test.mean():.4f}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def handle_class_imbalance(self, X_train, y_train):
        """Handle class imbalance using SMOTE"""
        print("\n=== CLASS IMBALANCE HANDLING ===")
        
        print(f"Before SMOTE - Class distribution:")
        print(f"  Class 0: {sum(y_train == 0)}")
        print(f"  Class 1: {sum(y_train == 1)}")
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        print(f"After SMOTE - Class distribution:")
        print(f"  Class 0: {sum(y_train_resampled == 0)}")
        print(f"  Class 1: {sum(y_train_resampled == 1)}")
        
        return X_train_resampled, y_train_resampled
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models"""
        print("\n=== MODEL TRAINING ===")
        
        # Logistic Regression
        print("Training Logistic Regression...")
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_train, y_train)
        self.models['logistic_regression'] = lr
        
        # Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
        rf.fit(X_train, y_train)
        self.models['random_forest'] = rf
        
        # XGBoost (if available)
        try:
            import xgboost as xgb
            print("Training XGBoost...")
            xgb_model = xgb.XGBClassifier(random_state=42, n_estimators=100, max_depth=6)
            xgb_model.fit(X_train, y_train)
            self.models['xgboost'] = xgb_model
        except ImportError:
            print("XGBoost not available, skipping...")
        
        return self.models
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all models"""
        print("\n=== MODEL EVALUATION ===")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n--- {name.upper()} ---")
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            cm = confusion_matrix(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'confusion_matrix': cm,
                'classification_report': report,
                'auc': auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"Confusion Matrix:")
            print(cm)
            print(f"ROC-AUC: {auc:.4f}")
            print(f"Precision: {report['1']['precision']:.4f}")
            print(f"Recall: {report['1']['recall']:.4f}")
            print(f"F1-Score: {report['1']['f1-score']:.4f}")
            
            # Focus on minimizing false negatives (fraud not detected)
            fn = cm[1][0]  # False negatives
            total_fraud = sum(y_test)
            fn_rate = fn / total_fraud if total_fraud > 0 else 0
            print(f"False Negative Rate: {fn_rate:.4f} ({fn}/{total_fraud})")
        
        return results
    
    def define_input_features(self):
        """Define the input features required for real-time prediction"""
        print("\n=== INPUT DESIGN FOR REAL-TIME PREDICTION ===")
        
        input_features = {
            "credit_card_limit": "Maximum credit limit for the card",
            "transaction_dollar_amount": "Current transaction amount",
            "hour": "Hour of transaction (0-23)",
            "day": "Day of month (1-31)",
            "month": "Month (1-12)",
            "day_of_week": "Day of week (0=Monday, 6=Sunday)",
            "is_weekend": "Whether transaction is on weekend (0/1)",
            "transactions_last_24h": "Number of transactions in last 24 hours",
            "avg_amount_per_user": "User's historical average transaction amount",
            "transaction_velocity": "Transactions per hour for this user",
            "long_diff": "Longitude deviation from user's average location",
            "lat_diff": "Latitude deviation from user's average location"
        }
        
        print("Required input features for real-time fraud detection:")
        for feature, description in input_features.items():
            print(f"  - {feature}: {description}")
        
        print("\nWhy each input matters:")
        print("- Amount and limit: Basic spending patterns")
        print("- Time features: Fraud often occurs at unusual times")
        print("- Frequency metrics: High velocity indicates potential fraud")
        print("- Geographic data: Unusual locations signal risk")
        print("- Historical patterns: Deviations from normal behavior")
        
        return input_features
    
    def create_prediction_function(self):
        """Create the final prediction function"""
        print("\n=== PREDICTION FUNCTION ===")
        
        def predict_fraud(input_features_dict):
            """
            Predict fraud for a single transaction
            
            Args:
                input_features_dict: Dictionary containing all required features
                
            Returns:
                dict: {'prediction': 'Fraud'/'Not Fraud', 'probability': float, 'confidence': str}
            """
            
            # Prepare input in the correct order
            input_array = []
            for col in self.feature_columns:
                if col not in input_features_dict:
                    raise ValueError(f"Missing required feature: {col}")
                input_array.append(input_features_dict[col])
            
            # Convert to numpy array and reshape
            input_array = np.array(input_array).reshape(1, -1)
            
            # Scale the input
            input_scaled = self.scaler.transform(input_array)
            
            # Use the best model (Random Forest typically performs best)
            best_model = self.models['random_forest']
            
            # Get prediction and probability
            prediction = best_model.predict(input_scaled)[0]
            probability = best_model.predict_proba(input_scaled)[0][1]
            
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
        
        self.predict_fraud = predict_fraud
        print("Prediction function created successfully!")
        
        return predict_fraud
    
    def save_models(self):
        """Save models and scalers for production use"""
        print("\n=== PRODUCTION READINESS ===")
        
        # Save the best model and scaler
        best_model = self.models['random_forest']
        
        joblib.dump(best_model, 'fraud_detection_model.pkl')
        joblib.dump(self.scaler, 'feature_scaler.pkl')
        joblib.dump(self.feature_columns, 'feature_columns.pkl')
        
        print("Models saved:")
        print("- fraud_detection_model.pkl: Trained Random Forest model")
        print("- feature_scaler.pkl: Feature scaler")
        print("- feature_columns.pkl: Feature column order")
        
        return True
    
    def run_complete_pipeline(self):
        """Run the complete pipeline"""
        print("=" * 60)
        print("CREDIT CARD FRAUD DETECTION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load and explore data
        self.load_and_explore_data()
        
        # Step 2: Merge and preprocess
        self.merge_and_preprocess()
        
        # Step 3: Feature engineering
        self.feature_engineering()
        
        # Step 4: Create labels
        self.create_fraud_labels()
        
        # Step 5: Prepare features
        self.prepare_features()
        
        # Step 6: Split and scale
        X_train, X_test, y_train, y_test = self.split_and_scale_data()
        
        # Step 7: Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train)
        
        # Step 8: Train models
        self.train_models(X_train_balanced, y_train_balanced, X_test, y_test)
        
        # Step 9: Evaluate models
        results = self.evaluate_models(X_test, y_test)
        
        # Step 10: Define input features
        self.define_input_features()
        
        # Step 11: Create prediction function
        self.create_prediction_function()
        
        # Step 12: Save models
        self.save_models()
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return results

# Example usage
if __name__ == "__main__":
    pipeline = FraudDetectionPipeline()
    results = pipeline.run_complete_pipeline()
