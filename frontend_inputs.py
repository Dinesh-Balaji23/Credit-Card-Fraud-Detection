"""
FRONTEND-FRIENDLY INPUT SPECIFICATION
==================================

This file defines the simplified inputs that users will provide in the frontend,
and how they get converted to the complex features needed by the model.

FRONTEND INPUTS (What users actually enter):
-------------------------------------------
1. credit_card_limit - Number input
2. transaction_amount - Number input  
3. transaction_time - DateTime picker
4. user_city - Dropdown/Text input
5. user_state - Dropdown (US states)
6. transaction_location - Current location (GPS or manual)
7. user_average_amount - Number input (optional, auto-calculated)
8. recent_transactions_count - Number input (optional, auto-calculated)

CONVERSION TO MODEL FEATURES:
----------------------------
Frontend inputs → Model features (14 total)

BASIC INPUTS → DIRECT FEATURES:
- credit_card_limit → credit_card_limit
- transaction_amount → transaction_dollar_amount

TIME INPUTS → TIME FEATURES:
- transaction_time → hour, day, month, day_of_week, is_weekend

LOCATION INPUTS → GEOGRAPHIC FEATURES:
- user_city, user_state, transaction_location → long_diff, lat_diff

HISTORICAL INPUTS → FREQUENCY FEATURES:
- user_average_amount → avg_amount_per_user
- recent_transactions_count → transactions_last_24h, transaction_velocity

CALCULATED FEATURES:
- amount_ratio = transaction_amount / credit_card_limit
- amount_deviation = |transaction_amount - avg_amount_per_user| / avg_amount_per_user
"""

class FrontendInputProcessor:
    def __init__(self):
        # Cities from the actual dataset + major US cities for broader coverage
        self.city_coordinates = {
            # Cities from cc_info dataset
            'Dallas, PA': (41.2687, -75.9797),
            'Houston, PA': (40.2465, -79.7120),
            'Auburn, MA': (42.3368, -71.8281),
            'Orlando, WV': (38.9490, -81.1234),
            'New York, NY': (40.7128, -74.0060),
            'Atlanta, NY': (43.0679, -76.2310),
            'Pittsburgh, PA': (40.4406, -79.9959),
            'Birmingham, NJ': (39.9192, -74.9237),
            'Washington, NH': (43.6173, -72.4122),
            
            # Additional major US cities for broader coverage
            'Los Angeles, CA': (34.0522, -118.2437),
            'Chicago, IL': (41.8781, -87.6298),
            'Houston, TX': (29.7604, -95.3698),
            'Phoenix, AZ': (33.4484, -112.0740),
            'Philadelphia, PA': (39.9526, -75.1652),
            'San Antonio, TX': (29.4241, -98.4936),
            'San Diego, CA': (32.7157, -117.1611),
            'Dallas, TX': (32.7767, -96.7970),
            'San Jose, CA': (37.3382, -121.8863),
            'Austin, TX': (30.2672, -97.7431),
            'Jacksonville, FL': (30.3322, -81.6557),
            'Fort Worth, TX': (32.7555, -97.3308),
            'Columbus, OH': (39.9612, -82.9988),
            'Charlotte, NC': (35.2271, -80.8431),
            'San Francisco, CA': (37.7749, -122.4194),
            'Indianapolis, IN': (39.7684, -86.1581),
            'Seattle, WA': (47.6062, -122.3321),
            'Denver, CO': (39.7392, -104.9903),
            'Boston, MA': (42.3601, -71.0589),
        }
        
        # Default coordinates for unknown cities (center of US)
        self.default_coordinates = (39.8283, -98.5795)
    
    def process_frontend_inputs(self, frontend_inputs):
        """
        Convert frontend inputs to model features
        
        Args:
            frontend_inputs: Dictionary with user-friendly inputs
            
        Returns:
            Dictionary with all 14 model features
        """
        
        # Extract basic inputs
        credit_card_limit = frontend_inputs['credit_card_limit']
        transaction_amount = frontend_inputs['transaction_amount']
        transaction_time = frontend_inputs['transaction_time']
        user_city = frontend_inputs.get('user_city', 'New York, NY')
        transaction_location = frontend_inputs.get('transaction_location', user_city)
        
        # Historical data (with defaults if not provided)
        user_average_amount = frontend_inputs.get('user_average_amount', 75.0)
        recent_transactions_count = frontend_inputs.get('recent_transactions_count', 3)
        
        # Convert time to features
        from datetime import datetime
        if isinstance(transaction_time, str):
            transaction_time = datetime.fromisoformat(transaction_time.replace('Z', '+00:00'))
        
        hour = transaction_time.hour
        day = transaction_time.day
        month = transaction_time.month
        day_of_week = transaction_time.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Calculate geographic features
        user_coords = self.city_coordinates.get(user_city, self.default_coordinates)
        trans_coords = self.city_coordinates.get(transaction_location, self.default_coordinates)
        
        long_diff = abs(trans_coords[1] - user_coords[1])
        lat_diff = abs(trans_coords[0] - user_coords[0])
        
        # Calculate frequency features (simplified)
        transactions_last_24h = recent_transactions_count
        transaction_velocity = recent_transactions_count / 24.0  # per hour
        
        # Calculate derived features
        amount_ratio = transaction_amount / credit_card_limit
        amount_deviation = abs(transaction_amount - user_average_amount) / user_average_amount
        
        # Build model features dictionary
        model_features = {
            'credit_card_limit': credit_card_limit,
            'transaction_dollar_amount': transaction_amount,
            'amount_ratio': amount_ratio,
            'transactions_last_24h': transactions_last_24h,
            'avg_amount_per_user': user_average_amount,
            'amount_deviation': amount_deviation,
            'transaction_velocity': transaction_velocity,
            'hour': hour,
            'day': day,
            'month': month,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
            'long_diff': long_diff,
            'lat_diff': lat_diff
        }
        
        return model_features
    
    def get_frontend_input_schema(self):
        """Get the schema for frontend form inputs"""
        return {
            "credit_card_limit": {
                "type": "number",
                "label": "Credit Card Limit ($)",
                "required": True,
                "min": 100,
                "max": 100000,
                "default": 10000
            },
            "transaction_amount": {
                "type": "number", 
                "label": "Transaction Amount ($)",
                "required": True,
                "min": 0.01,
                "max": 100000,
                "default": 100
            },
            "transaction_time": {
                "type": "datetime",
                "label": "Transaction Time",
                "required": True,
                "default": "current"
            },
            "user_city": {
                "type": "text",
                "label": "Cardholder City",
                "required": True,
                "placeholder": "Type or select city...",
                "datalist": list(self.city_coordinates.keys())
            },
            "transaction_location": {
                "type": "text", 
                "label": "Transaction Location",
                "required": True,
                "placeholder": "Type or select location...",
                "datalist": list(self.city_coordinates.keys())
            },
            "user_average_amount": {
                "type": "number",
                "label": "Average Transaction Amount ($)",
                "required": False,
                "min": 1,
                "max": 10000,
                "default": 75,
                "description": "Leave blank for auto-calculation"
            },
            "recent_transactions_count": {
                "type": "number",
                "label": "Transactions in Last 24 Hours",
                "required": False,
                "min": 0,
                "max": 100,
                "default": 3,
                "description": "Leave blank for auto-calculation"
            }
        }

# Example usage
if __name__ == "__main__":
    processor = FrontendInputProcessor()
    
    # Example frontend input
    frontend_input = {
        "credit_card_limit": 10000,
        "transaction_amount": 5000,
        "transaction_time": "2026-03-17T14:30:00",
        "user_city": "New York, NY",
        "transaction_location": "Los Angeles, CA",
        "user_average_amount": 75,
        "recent_transactions_count": 5
    }
    
    # Convert to model features
    model_features = processor.process_frontend_inputs(frontend_input)
    
    print("FRONTEND INPUTS:")
    for key, value in frontend_input.items():
        print(f"  {key}: {value}")
    
    print("\nMODEL FEATURES:")
    for key, value in model_features.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    
    print("\nFRONTEND SCHEMA:")
    schema = processor.get_frontend_input_schema()
    for field, config in schema.items():
        print(f"  {field}: {config['label']} ({config['type']})")
