import os
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler from the 'model' directory
# Using os.path ensures the app works on both your computer and the hosting server
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model', 'wine_cultivar_model.pkl')
scaler_path = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except FileNotFoundError:
    print("Error: Model files not found. Please run the model_building script first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # The 6 features we chose for training:
        # [alcohol, flavanoids, color_intensity, hue, od280/od315, proline]
        
        # Collect values from the HTML form
        input_data = [
            float(request.form['alcohol']),
            float(request.form['flavanoids']),
            float(request.form['color_intensity']),
            float(request.form['hue']),
            float(request.form['od_diluted']),
            float(request.form['proline'])
        ]
        
        # Reshape data for the model
        final_features = np.array([input_data])
        
        # 1. Apply scaling (Mandatory as per project requirements)
        scaled_features = scaler.transform(final_features)
        
        # 2. Predict
        prediction = model.predict(scaled_features)[0]
        
        # 3. Map prediction to label (0->1, 1->2, 2->3)
        cultivar_result = f"Cultivar {prediction + 1}"
        
        return render_template('index.html', prediction_text=cultivar_result)
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)