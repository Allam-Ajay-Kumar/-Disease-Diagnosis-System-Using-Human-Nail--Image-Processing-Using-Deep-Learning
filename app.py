# app.py
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# ======================
# 1️⃣ Paths
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Project base folder
MODEL_PATH = os.path.join(BASE_DIR, 'Vgg-16-nail-disease.h5')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ======================
# 2️⃣ Load the trained model
# ======================
model = load_model(MODEL_PATH)

# Class labels
CLASS_NAMES = [
            'Darier_s disease', 'Healthy','Muehrck-e_s lines', 'Aloperia areata',
            'Beau_s lines', 'Bluish nail', 'Clubbing', 'Eczema',
            'Half and half nails (Lindsay_s nails)', 'Koilonychia', 'Leukonychia',
            'Onycholycis', 'Pale nail', 'Red lunula', 'Splinter Hemmorrage',
            'Terry_s nail', 'White nail', 'Yellow nails'
        ]

# ======================
# 3️⃣ Routes venv/Scripts/Activate.ps1
# ======================

@app.route('/')
def home():
    return render_template('nailhome.html')

@app.route('/upload')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    if file.filename == '':
        return "No selected file"

    # Save uploaded image
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocess image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # Make prediction
    preds = model.predict(img_array)
    try:
    # Trying to access index 5 (which doesn't exist)
        predicted_class = CLASS_NAMES[np.argmax(preds)]
    except IndexError:
        print("Error: Tried to access an index that is out of range!")
    
    # print(predicted_class)

    return render_template('nailpred.html', prediction=predicted_class, image_path=os.path.join('static', 'uploads', file.filename))

# ======================
# 4️⃣ Run app
# ======================
if __name__ == '__main__':
    app.run(debug=True)
