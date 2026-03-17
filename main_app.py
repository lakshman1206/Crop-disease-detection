# Library imports
import numpy as np
import cv2
from keras.models import load_model
from flask import Flask, render_template, request

# Create Flask app
app = Flask(__name__)

# Load the trained model
model = load_model('plant_disease_model.h5')

# Class labels
CLASS_NAMES = [
    'Tomato-Bacterial_spot',
    'Potato-Early_blight',
    'Corn-Common_rust'
]

# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return render_template('index.html',
                               prediction="⚠ No file uploaded")

    file = request.files['image']

    if file.filename == '':
        return render_template('index.html',
                               prediction="⚠ No image selected")

    try:

        # Convert uploaded image to OpenCV format
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        # Resize image to model input size
        img = cv2.resize(img, (256, 256))

        # Convert to 4D tensor
        img = img.reshape(1, 256, 256, 3)

        # Make prediction
        predictions = model.predict(img)

        predicted_index = np.argmax(predictions)

        result = CLASS_NAMES[predicted_index]

        plant = result.split('-')[0]
        disease = result.split('-')[1]

        # Confidence score
        confidence = round(float(np.max(predictions)) * 100, 2)

        prediction_text = f"This is {plant} leaf with {disease}"

        confidence_text = f"Confidence: {confidence}%"

        return render_template(
            'index.html',
            prediction=prediction_text,
            confidence=confidence_text
        )

    except Exception as e:

        return render_template(
            'index.html',
            prediction="⚠ Error processing image"
        )


# Run the app
if __name__ == "__main__":
    app.run(debug=True)