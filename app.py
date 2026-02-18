from flask import Flask, render_template_string, request
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import os
import base64
from io import BytesIO

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load calories data ---
with open("calories.json", "r") as f:
    calories_dict = json.load(f)

# --- Load trained model ---
checkpoint = torch.load("food_model.pth", map_location=torch.device("cpu"))
class_names = checkpoint["class_names"]

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(checkpoint["model_state"])
model.eval()

# --- Image transform ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- HTML Template (with webcam + upload) ---
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <title>🍽️ Food Recognition & Calorie Estimation</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
      :root {
        --primary: #4CAF50;
        --primary-dark: #45a049;
        --secondary: #FF6B6B;
        --accent: #FFA726;
        --light: #f8f9fa;
        --dark: #343a40;
        --gray: #6c757d;
        --border-radius: 16px;
        --shadow: 0 8px 25px rgba(0,0,0,0.1);
        --transition: all 0.3s ease;
      }
      
      * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
      }
      
      body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background: linear-gradient(135deg, #f5f7fa 0%, #e4edf5 100%);
        color: var(--dark);
        line-height: 1.6;
        min-height: 100vh;
        padding: 20px;
      }
      
      .container {
        max-width: 1200px;
        margin: 0 auto;
      }
      
      .header {
        text-align: center;
        margin-bottom: 40px;
        padding: 30px 20px;
        background: white;
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
      }
      
      .header h1 {
        font-size: 2.5rem;
        color: var(--primary);
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 15px;
      }
      
      .header p {
        font-size: 1.1rem;
        color: var(--gray);
        max-width: 600px;
        margin: 0 auto;
      }
      
      .card-container {
        display: flex;
        flex-wrap: wrap;
        gap: 30px;
        justify-content: center;
        margin-bottom: 40px;
      }
      
      .card {
        background: white;
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 30px;
        flex: 1;
        min-width: 300px;
        max-width: 500px;
        transition: var(--transition);
      }
      
      .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(0,0,0,0.15);
      }
      
      .card h2 {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 20px;
        color: var(--dark);
        font-size: 1.5rem;
      }
      
      .card-icon {
        font-size: 1.8rem;
      }
      
      video, canvas {
        width: 100%;
        max-width: 400px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        background: var(--dark);
      }
      
      .btn {
        display: inline-block;
        background: var(--primary);
        color: white;
        border: none;
        padding: 12px 24px;
        font-size: 1rem;
        font-weight: 600;
        border-radius: 50px;
        cursor: pointer;
        transition: var(--transition);
        margin-top: 15px;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
      }
      
      .btn:hover {
        background: var(--primary-dark);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
      }
      
      .btn-capture {
        background: var(--secondary);
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.3);
      }
      
      .btn-capture:hover {
        background: #ff5252;
        box-shadow: 0 6px 20px rgba(255, 107, 107, 0.4);
      }
      
      .file-input {
        width: 100%;
        padding: 12px;
        margin: 15px 0;
        border: 2px dashed #ddd;
        border-radius: 12px;
        background: #f9f9f9;
        transition: var(--transition);
      }
      
      .file-input:hover {
        border-color: var(--primary);
        background: #f0f8f0;
      }
      
      .result-container {
        background: white;
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 30px;
        margin: 30px auto;
        max-width: 800px;
        text-align: center;
        animation: fadeIn 0.5s ease;
      }
      
      @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
      }
      
      .result-image {
        max-width: 100%;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 25px;
      }
      
      .food-name {
        font-size: 2rem;
        color: var(--primary);
        margin: 15px 0;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
      }
      
      .calories {
        font-size: 1.8rem;
        color: var(--secondary);
        margin: 15px 0;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
      }
      
      .divider {
        height: 1px;
        background: linear-gradient(to right, transparent, #ddd, transparent);
        margin: 30px 0;
      }
      
      @media (max-width: 768px) {
        .card-container {
          flex-direction: column;
        }
        
        .header h1 {
          font-size: 2rem;
        }
        
        .card {
          min-width: 100%;
        }
      }
    </style>
  </head>
  <body>
    <div class="container">
      <div class="header">
        <h1>🍽️ Food Recognition & Calorie Estimation</h1>
        <p>Upload a food image or capture one with your camera to identify the food and estimate its calories</p>
      </div>
      
      <div class="card-container">
        <div class="card">
          <h2><span class="card-icon">📷</span> Capture from Webcam</h2>
          <video id="video" width="320" height="240" autoplay></video>
          <br>
          <button id="captureBtn" class="btn btn-capture">Capture Photo</button>
          <canvas id="canvas" width="320" height="240" style="display:none;"></canvas>

          <form id="webcamForm" method="POST">
            <input type="hidden" name="webcam_image" id="webcam_image">
          </form>
        </div>
        
        <div class="card">
          <h2><span class="card-icon">🖼️</span> Upload an Image</h2>
          <form method="POST" enctype="multipart/form-data">
            <input class="file-input" type="file" name="file" accept="image/*" required>
            <br>
            <button type="submit" class="btn">Predict Uploaded Image</button>
          </form>
        </div>
      </div>

      {% if filename %}
        <div class="result-container">
          <h2>Prediction Result</h2>
          <img class="result-image" src="{{ url_for('static', filename='uploads/' + filename) }}" alt="Uploaded Image">
          <h3 class="food-name">🍔 Food: {{ label }}</h3>
          <h3 class="calories">🔥 Estimated Calories: {{ calories }} kcal</h3>
        </div>
      {% endif %}
    </div>

    <script>
      const video = document.getElementById('video');
      const canvas = document.getElementById('canvas');
      const webcamForm = document.getElementById('webcamForm');
      const webcamInput = document.getElementById('webcam_image');
      const captureBtn = document.getElementById('captureBtn');

      // Start camera
      navigator.mediaDevices.getUserMedia({ video: true })
        .then(stream => { video.srcObject = stream; })
        .catch(err => { 
          alert('Camera access denied or not available: ' + err); 
          console.error('Camera error:', err);
        });

      // Capture button event
      captureBtn.addEventListener('click', () => {
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const dataURL = canvas.toDataURL('image/png');
        webcamInput.value = dataURL;
        webcamForm.submit();
      });
    </script>
  </body>
</html>
"""

# --- Prediction function ---
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)
    label = class_names[predicted.item()]
    calories = calories_dict.get(label.lower(), "Unknown")
    return label, calories

# --- Flask route ---
@app.route("/", methods=["GET", "POST"])
def upload_predict():
    if request.method == "POST":
        # Case 1: Image from webcam
        if "webcam_image" in request.form and request.form["webcam_image"]:
            data = request.form["webcam_image"]
            data = data.split(",")[1]
            image_data = base64.b64decode(data)
            filename = "webcam_capture.png"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            with open(filepath, "wb") as f:
                f.write(image_data)
            label, calories = predict_image(filepath)
            return render_template_string(HTML_TEMPLATE, filename=filename, label=label, calories=calories)

        # Case 2: Uploaded image
        file = request.files.get("file")
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            label, calories = predict_image(filepath)
            return render_template_string(HTML_TEMPLATE, filename=file.filename, label=label, calories=calories)

    return render_template_string(HTML_TEMPLATE, filename=None)

if __name__ == "__main__":
    app.run(debug=True)