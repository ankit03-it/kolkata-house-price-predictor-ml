from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os
import numpy as np

app = Flask(__name__)

# Load your trained model and pipeline
MODEL_FILE = "kolkata_model.pkl"
PIPELINE_FILE = "kolkata_pipeline.pkl"

try:
    model_pipeline = joblib.load(MODEL_FILE)
    preprocessing_pipeline = joblib.load(PIPELINE_FILE)
    print("✅ Model and pipeline loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model_pipeline = None

@app.route('/')
def home():
    return render_template('ui.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.json
        
        # Create input DataFrame (same structure as training)
        input_data = pd.DataFrame({
            'BHK_Cleaned': [float(data['bhk'])],
            'Total_Sq.ft_Cleaned': [float(data['sqft'])],
            'Location': [data['location']],
            'Area_Type': [data['areaType']],
            'Owner_type': [data['ownerType']]
        })
        
        # Make prediction
        prediction_lakhs = model_pipeline.predict(input_data)[0]
        
        # Convert back to rupees (from lakhs)
        prediction_rupees = prediction_lakhs * 100000
        
        return jsonify({
            'success': True,
            'predicted_price': round(prediction_rupees),
            'predicted_price_lakhs': round(prediction_lakhs, 2),
            'message': 'Prediction successful'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Prediction failed'
        })

@app.route('/api/health')
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model_pipeline is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)