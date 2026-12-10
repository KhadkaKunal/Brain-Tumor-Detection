from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
from werkzeug.utils import secure_filename
import tensorflow as tf

# Initialize Flask app
app = Flask(__name__)

# Load the trained model with error handling
MODEL_PATH = r'G:/3rd semister/Brain-Tumor-Detection/Models/model.h5'

try:
    # Try loading with compile=False first
    model = load_model(MODEL_PATH, compile=False)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("Attempting alternative loading method...")
    try:
        # Alternative: Load with custom objects
        from tensorflow.keras.utils import CustomObjectScope
        with CustomObjectScope({}):
            model = load_model(MODEL_PATH)
        print("✓ Model loaded with custom scope!")
    except Exception as e2:
        print(f"✗ Failed to load model: {e2}")
        model = None

# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper function to predict tumor type
def predict_tumor(image_path):
    if model is None:
        return "Model not loaded", 0.0
    
    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array, verbose=0)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score

# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if model is None:
        return render_template('index.html', error="Model failed to load. Check console for details.")
    
    if request.method == 'POST':
        # Check if file exists in request
        if 'file' not in request.files:
            return render_template('index.html', error="No file uploaded")
        
        file = request.files['file']
        
        # Check if filename is empty
        if file.filename == '':
            return render_template('index.html', error="No file selected")
        
        # Validate file type
        if not allowed_file(file.filename):
            return render_template('index.html', error="Invalid file type. Please upload PNG, JPG, JPEG, GIF, or BMP")
        
        if file:
            try:
                # Secure filename
                filename = secure_filename(file.filename)
                file_location = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_location)

                # Predict the tumor
                result, confidence = predict_tumor(file_location)

                # Return result along with image path for display
                return render_template('index.html', 
                                     result=result, 
                                     confidence=f"{confidence*100:.2f}%", 
                                     file_path=f'/uploads/{filename}')
            except Exception as e:
                return render_template('index.html', error=f"Error processing image: {str(e)}")

    return render_template('index.html', result=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)