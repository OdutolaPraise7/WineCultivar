from flask import Flask, request, render_template, url_for
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
# Using absolute paths is safer if CWD varies, but usually running from root
# We will assume running from project root
MODEL_PATH = os.path.join('model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')

# Load the model and scaler
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model and Scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model = None
    scaler = None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        if not model or not scaler:
            prediction = "Error: Model not loaded."
        else:
            try:
                # Extract features from form
                print("Received form data:", request.form)
                
                # The features must match the order during training:
                # 'alcohol', 'malic_acid', 'total_phenols', 'color_intensity', 'hue', 'proline'
                features = [
                    float(request.form['alcohol']),
                    float(request.form['malic_acid']),
                    float(request.form['total_phenols']),
                    float(request.form['color_intensity']),
                    float(request.form['hue']),
                    float(request.form['proline'])
                ]
                
                # Convert to numpy array and reshape
                features_array = np.array(features).reshape(1, -1)
                
                # Scale features
                features_scaled = scaler.transform(features_array)
                
                # Predict
                pred_class_idx = model.predict(features_scaled)[0]
                
                # Map class index (0, 1, 2) to class label
                # In wine dataset, targets are 0, 1, 2. Let's map to clearer names if possible
                # Usually standard mapping is Class 1, Class 2, Class 3
                prediction = f"Cultivar {int(pred_class_idx) + 1}"
                
            except ValueError as ve:
                prediction = f"Invalid input: {ve}"
            except Exception as e:
                prediction = f"Error during prediction: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    # Use 0.0.0.0 to make it accessible if needed, though localhost is default
    app.run(debug=True, port=5000)
