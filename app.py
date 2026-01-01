import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model

#flask app
app = Flask(__name__)
CORS(app)  

#trained model
# NOTE: You will add the 'model.h5' file in Phase 2
try:
    model = load_model('model.h5')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Make sure 'model.h5' is in the root directory.")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

#emotionlabels
EMOTION_LABELS = ['Anger', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect-emotion', methods=['POST'])
def detect_emotion():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    img_array = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    #Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #detect
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    results = []
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        
        roi_gray = cv2.resize(roi_gray, (64, 64))
        
        roi = roi_gray.astype('float32') / 255.0
        roi = (roi - 0.5) * 2.0
        
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi)
        max_index = int(np.argmax(prediction))
        predicted_emotion = EMOTION_LABELS[max_index]
        confidence = float(prediction[0][max_index])

        results.append({
            'emotion': predicted_emotion,
            'confidence': confidence,
            'box': [int(x), int(y), int(w), int(h)]
        })

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)