import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from torchvision import transforms, models
from PIL import Image
from werkzeug.utils import secure_filename


# =========================
# Models
# =========================

class MLP(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(224 * 224 * 3, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class CNN(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((7, 7))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_alexnet(num_classes=26):
    m = models.alexnet(weights=None)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    return m


def build_resnet(num_classes=26):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


# =========================
# Flask setup
# =========================

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MODELS_FOLDER"] = "models"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# =========================
# Optional metrics (from JSON)
# =========================

METRICS_PATH = os.path.join(app.root_path, "metrics_summary.json")
metrics_summary = {}

if os.path.exists(METRICS_PATH):
    try:
        with open(METRICS_PATH, "r") as f:
            metrics_summary = json.load(f)
    except Exception:
        metrics_summary = {}


def get_model_metrics(key: str) -> dict:
    """
    Reads validation metrics for a model key from metrics_summary.json
    Expected keys in JSON can vary; we accept multiple naming styles.
    """
    m = metrics_summary.get(key, {})
    if not isinstance(m, dict) or not m:
        return {}

    def first_key(d, keys):
        for k in keys:
            if k in d:
                return d[k]
        return None

    metrics = {
        "val_accuracy":  first_key(m, ["Accuracy", "accuracy", "val_accuracy"]),
        "val_precision": first_key(m, ["Precision(macro)", "precision_macro", "val_precision"]),
        "val_recall":    first_key(m, ["Recall(macro)", "recall_macro", "val_recall"]),
        "val_f1":        first_key(m, ["F1(macro)", "f1_macro", "val_f1"]),
    }

    # remove Nones
    return {k: v for k, v in metrics.items() if v is not None}


# =========================
# Model loader
# =========================

def load_torch_model(path, fallback_builder):
    """
    Loads either:
    - full saved model
    - checkpoint dict (state_dict inside)
    - raw state_dict
    """
    obj = torch.load(path, map_location=device, weights_only=False)

    if isinstance(obj, nn.Module):
        model = obj

    elif isinstance(obj, dict):
        state_dict = obj.get("state_dict") or obj.get("model_state_dict")

        if state_dict is None and all(isinstance(v, torch.Tensor) for v in obj.values()):
            state_dict = obj

        if state_dict is None:
            raise ValueError(f"Could not find state_dict in: {path}")

        model = fallback_builder()
        model.load_state_dict(state_dict, strict=False)

    else:
        raise ValueError(f"Unsupported object in {path}: {type(obj)}")

    model.to(device).eval()
    return model


# =========================
# Load models
# =========================

MODEL_FILES = {
    "mlp": "MLP_Model_FINAL_BEST.pkl",
    "cnn": "CNN_Model_FINAL_BEST.pkl",
    "alexnet": "AlexNet_Model_FINAL_BEST.pkl",
    "resnet": "ResNet_Model_FINAL_BEST.pkl",
}

mlp_model = load_torch_model(os.path.join(app.config["MODELS_FOLDER"], MODEL_FILES["mlp"]),
                             fallback_builder=lambda: MLP())
cnn_model = load_torch_model(os.path.join(app.config["MODELS_FOLDER"], MODEL_FILES["cnn"]),
                             fallback_builder=lambda: CNN())
alexnet_model = load_torch_model(os.path.join(app.config["MODELS_FOLDER"], MODEL_FILES["alexnet"]),
                                 fallback_builder=lambda: build_alexnet())
resnet_model = load_torch_model(os.path.join(app.config["MODELS_FOLDER"], MODEL_FILES["resnet"]),
                                fallback_builder=lambda: build_resnet())


# =========================
# Helpers
# =========================

def save_upload(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError("No file uploaded")

    filename = secure_filename(file_storage.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file_storage.save(filepath)
    return filepath


def predict_image(model: nn.Module, image_path: str):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    predicted_letter = chr(int(pred.item()) + 65)
    confidence = float(conf.item()) * 100.0
    return predicted_letter, confidence


def predict_response(model, key, filepath):
    pred, conf = predict_image(model, filepath)
    metrics = get_model_metrics(key)
    return jsonify({
        "predicted": pred,
        "confidence": f"{conf:.2f}%",
        **metrics
    })


# =========================
# Pages
# =========================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/mlp")
def mlp_page():
    return render_template("mlp.html")

@app.route("/cnn")
def cnn_page():
    return render_template("cnn.html")

@app.route("/alexnet")
def alexnet_page():
    return render_template("alexnet.html")

@app.route("/resnet")
def resnet_page():
    return render_template("resnet.html")


# =========================
# Predict routes
# =========================

@app.route("/predict/mlp", methods=["POST"])
def predict_mlp():
    try:
        filepath = save_upload(request.files.get("file"))
        return predict_response(mlp_model, "mlp", filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict/cnn", methods=["POST"])
def predict_cnn():
    try:
        filepath = save_upload(request.files.get("file"))
        return predict_response(cnn_model, "cnn", filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict/alexnet", methods=["POST"])
def predict_alexnet():
    try:
        filepath = save_upload(request.files.get("file"))
        return predict_response(alexnet_model, "alexnet", filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/predict/resnet", methods=["POST"])
def predict_resnet():
    try:
        filepath = save_upload(request.files.get("file"))
        return predict_response(resnet_model, "resnet", filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
