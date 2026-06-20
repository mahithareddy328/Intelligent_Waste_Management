import os
import sys
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.append(PROJECT_DIR)

from src.predict import predict_waste

# =========================
# FLASK SETUP
# =========================
app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# =========================
# HOME PAGE
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# PREDICTION API
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"})

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(file_path)

    try:
        result = predict_waste(file_path)

        return jsonify({
            "class": result["class"],
            "confidence": result["confidence"],
            "recommendation": result["recommendation"],
            "image_path": url_for('static', filename=f'uploads/{filename}')
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)