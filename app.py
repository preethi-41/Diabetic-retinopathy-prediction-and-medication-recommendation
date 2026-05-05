from flask import Flask, render_template, request, jsonify, redirect, url_for
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import io
import base64
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import DiabeticRetinopathyCNN
from data_loader import get_transforms
from medication_system import MedicationRecommendationSystem

app = Flask(__name__, static_folder='static')

# Load the trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DiabeticRetinopathyCNN(num_classes=5).to(device)

# Check if model file exists
if os.path.exists('best_model.pth'):
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    print("Model loaded successfully!")
else:
    print("Warning: Model file 'best_model.pth' not found. Using untrained model.")

# Initialize medication system
medication_system = MedicationRecommendationSystem()

# Severity class names
severity_classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

def preprocess_image(image_file):
    """Preprocess and resize uploaded image for model prediction"""
    transform = get_transforms(is_train=False)
    image = Image.open(image_file).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)
    return image

def predict_severity(image):
    """Predict diabetic retinopathy severity from image"""
    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        return predicted.item(), confidence.item()

@app.route('/')
def index():
    """Home page with image upload"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction and medication recommendation"""
    try:
        print("=== PREDICTION REQUEST STARTED ===")
        
        # Check if image was uploaded
        if 'image' not in request.files:
            print("ERROR: No image uploaded")
            return jsonify({'error': 'No image uploaded'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            print("ERROR: No image selected")
            return jsonify({'error': 'No image selected'}), 400
        
        print(f"Image received: {image_file.filename}")
        
        # Preprocess and predict
        image = preprocess_image(image_file)
        predicted_class_idx, confidence = predict_severity(image)
        predicted_severity = severity_classes[predicted_class_idx]
        
        print(f"Prediction: {predicted_severity} (Level {predicted_class_idx}) with confidence {confidence:.2f}")
        
        # Get medication recommendation
        medication = medication_system.get_recommendation(predicted_class_idx)
        formatted_medication = medication_system.format_recommendation(predicted_class_idx, confidence)
        
        print("Medication recommendation generated successfully")
        
        # Convert uploaded image to base64 for display
        image_file.seek(0)
        image_base64 = base64.b64encode(image_file.read()).decode('utf-8')
        
        result = {
            'success': True,
            'severity': predicted_severity,
            'severity_level': predicted_class_idx,
            'confidence': f"{confidence:.2%}",
            'medication': formatted_medication,
            'image_data': image_base64
        }
        
        print("=== PREDICTION REQUEST COMPLETED ===")
        return jsonify(result)
        
    except Exception as e:
        print(f"ERROR in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/')
def home():
    """Home page"""
    return render_template('home.html')

@app.route('/upload')
def upload():
    """Upload page"""
    return render_template('upload.html')

@app.route('/prediction')
def prediction():
    """Prediction results page"""
    return render_template('prediction.html')

@app.route('/medication')
def medication():
    """Medication recommendations page"""
    return render_template('medication.html')

@app.route('/result')
def result():
    """Legacy results page - redirect to prediction"""
    return redirect(url_for('prediction'))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
