import os
import pickle

import numpy as np
from flask import Flask, request, render_template_string
from PIL import Image, ImageOps

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # Maximum upload: 5 MB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "CNN_Model.pkl")

# Load your already-trained CNN model.
# Only unpickle files that you created and trust.
with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)


# Frontend HTML is included here, so you do not need a templates folder.
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CNN Digit Recognition</title>
    <style>
        * { box-sizing: border-box; }

        body {
            margin: 0;
            min-height: 100vh;
            padding: 30px 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: Arial, Helvetica, sans-serif;
            color: #172033;
            background: linear-gradient(135deg, #eaf1ff, #f8fafc);
        }

        .container {
            width: 100%;
            max-width: 520px;
            padding: 36px;
            background: #ffffff;
            border: 1px solid #e5eaf2;
            border-radius: 20px;
            box-shadow: 0 18px 50px rgba(15, 23, 42, 0.10);
        }

        .tag {
            display: inline-block;
            padding: 7px 12px;
            margin-bottom: 14px;
            color: #1d4ed8;
            background: #eff6ff;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: .4px;
        }

        h1 {
            margin: 0 0 10px;
            font-size: 28px;
            line-height: 1.2;
        }

        .description {
            margin: 0 0 26px;
            color: #64748b;
            font-size: 15px;
            line-height: 1.6;
        }

        .upload-box {
            padding: 22px;
            border: 2px dashed #cbd5e1;
            border-radius: 14px;
            background: #f8fafc;
        }

        input[type="file"] {
            display: block;
            width: 100%;
            margin-bottom: 18px;
            color: #475569;
            font-size: 14px;
        }

        button {
            width: 100%;
            padding: 14px 18px;
            border: 0;
            border-radius: 10px;
            color: #ffffff;
            background: #2563eb;
            font-size: 16px;
            font-weight: 700;
            cursor: pointer;
            transition: background .2s ease, transform .2s ease;
        }

        button:hover {
            background: #1d4ed8;
            transform: translateY(-1px);
        }

        .result {
            margin-top: 24px;
            padding: 22px;
            border: 1px solid #bbf7d0;
            border-radius: 14px;
            background: #f0fdf4;
            text-align: center;
        }

        .result-label {
            color: #166534;
            font-size: 14px;
            font-weight: 700;
        }

        .digit {
            margin: 8px 0;
            color: #15803d;
            font-size: 64px;
            font-weight: 800;
        }

        .confidence {
            color: #166534;
            font-size: 15px;
        }

        .error {
            margin-top: 20px;
            padding: 13px 15px;
            border-radius: 10px;
            color: #991b1b;
            background: #fef2f2;
            border: 1px solid #fecaca;
            font-size: 14px;
            line-height: 1.5;
        }

        .note {
            margin: 22px 0 0;
            color: #94a3b8;
            font-size: 12px;
            line-height: 1.5;
            text-align: center;
        }

        @media (max-width: 480px) {
            .container { padding: 25px 20px; }
            h1 { font-size: 24px; }
        }
    </style>
</head>
<body>
    <main class="container">
        <span class="tag">DEEP LEARNING • CNN</span>
        <h1>Handwritten Digit Recognition</h1>
        <p class="description">
            Upload a clear image of one handwritten digit from 0 to 9.
            Your trained CNN model will predict the digit.
        </p>

        <form action="/predict" method="POST" enctype="multipart/form-data">
            <div class="upload-box">
                <input type="file" name="file" accept="image/*" required>
                <button type="submit">Predict Digit</button>
            </div>
        </form>

        {% if prediction is not none %}
        <section class="result">
            <div class="result-label">PREDICTED DIGIT</div>
            <div class="digit">{{ prediction }}</div>
            <div class="confidence">Model confidence: {{ confidence }}%</div>
        </section>
        {% endif %}

        {% if error %}
        <div class="error">{{ error }}</div>
        {% endif %}

        <p class="note">
            Tip: Use a centered, clearly visible digit. Predictions depend on
            the image looking similar to the images used to train the model.
        </p>
    </main>
</body>
</html>
"""


def preprocess_image(file_storage):
    """Prepare an uploaded image for a CNN expecting (1, 28, 28, 1)."""
    image = Image.open(file_storage).convert("L")

    # MNIST-style images normally have a dark background and a light digit.
    # Invert common white-background uploads to approximate that appearance.
    image_array = np.asarray(image)
    if image_array.mean() > 127:
        image = ImageOps.invert(image)

    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    image_array = np.asarray(image, dtype=np.float32)

    # This assumes training images were normalized by dividing by 255.
    image_array = image_array / 255.0

    # (height, width) -> (batch_size, height, width, channels)
    return image_array.reshape(1, 28, 28, 1)


@app.route("/", methods=["GET"])
def home():
    return render_template_string(
        HTML_PAGE,
        prediction=None,
        confidence=None,
        error=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("file")

    if uploaded_file is None or uploaded_file.filename == "":
        return render_template_string(
            HTML_PAGE,
            prediction=None,
            confidence=None,
            error="Please select an image before clicking Predict."
        )

    try:
        image = preprocess_image(uploaded_file)

        # Model output should contain 10 class scores (digits 0 through 9).
        probabilities = np.asarray(model.predict(image, verbose=0))[0]

        predicted_digit = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities) * 100)

        return render_template_string(
            HTML_PAGE,
            prediction=predicted_digit,
            confidence=f"{confidence:.2f}",
            error=None
        )

    except Exception:
        app.logger.exception("Prediction failed")
        return render_template_string(
            HTML_PAGE,
            prediction=None,
            confidence=None,
            error=(
                "Unable to process this image or load a prediction. "
                "Check the Render logs and confirm the model's preprocessing."
            )
        )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template_string(
        HTML_PAGE,
        prediction=None,
        confidence=None,
        error="The uploaded image is too large. Please use an image under 5 MB."
    ), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
