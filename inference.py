# =============================================================================
#  inference.py — Face shape analyser + skin condition classifier
# =============================================================================

import os
import urllib.request
import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model import SkinConditionModel

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PTH      = os.getenv("MODEL_PTH",      "face_skin_diagnostics_best.pth")
LANDMARK_MODEL = os.getenv("LANDMARK_MODEL", "face_landmarker.task")

# ── Globals filled by load_model() ───────────────────────────────────────────
_model          = None
_label_encoder  = None
_device         = None
_face_landmarker = None

# ── Inference transform (no augmentation) ────────────────────────────────────
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

# ── Landmark indices ──────────────────────────────────────────────────────────
_LM = {
    "forehead_l"  : 103,
    "forehead_r"  : 332,
    "cheek_l"     : 234,
    "cheek_r"     : 454,
    "jaw_l"       : 172,
    "jaw_r"       : 397,
    "chin_tip"    : 152,
    "forehead_top": 10,
}


def _px(landmarks, key, w, h):
    lm = landmarks[_LM[key]]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def _dist(a, b):
    return float(np.linalg.norm(a - b))


# ── Label list — must match the order your LabelEncoder produced ──────────────
# These are the classes detected from your Excel file.
# If you add/remove classes, update this list to match label_encoder.classes_
LABEL_CLASSES = [
    "Blackheads",
    "Blackheads / Open Pores",
    "Dark Circles",
    "Dryness / Dehydrated Skin",
    "Hyperpigmentation / Black Spots",
    "Hyperpigmentation/Dullness",
    "Large Pores / Open Pores",
    "Milia",
    "Pimples / Acne",
    "Redness",
    "Redness / Rosacea",
    "Under-eye Bags",
    "Whiteheads",
    "Wrinkles",

]


def load_model():
    """Load weights + build mediapipe landmarker. Called once at startup."""
    global _model, _label_encoder, _device, _face_landmarker

    # ── Device ────────────────────────────────────────────────────────────────
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {_device}")

    # ── Label encoder ─────────────────────────────────────────────────────────
    _label_encoder = LabelEncoder()
    _label_encoder.fit(LABEL_CLASSES)

    # ── PyTorch model ─────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PTH):
        raise FileNotFoundError(
            f"Model weights not found at '{MODEL_PTH}'. "
            "Copy face_skin_diagnostics_best.pth into the API folder."
        )
    _model = SkinConditionModel(out_classes=len(LABEL_CLASSES)).to(_device)
    _model.load_state_dict(torch.load(MODEL_PTH, map_location=_device))
    _model.eval()
    print(f"Loaded weights from {MODEL_PTH}")

    # ── MediaPipe face landmarker ─────────────────────────────────────────────
    if not os.path.exists(LANDMARK_MODEL):
        print("Downloading face_landmarker.task …")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            LANDMARK_MODEL,
        )
        print("Download complete.")

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=os.path.abspath(LANDMARK_MODEL)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    _face_landmarker = vision.FaceLandmarker.create_from_options(options)
    print("MediaPipe face landmarker ready.")


# ── Face shape ────────────────────────────────────────────────────────────────
def analyze_face_shape(cv2_img):
    if cv2_img is None:
        return "Invalid Image"
    h, w = cv2_img.shape[:2]
    rgb    = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = _face_landmarker.detect(mp_img)
    if not result.face_landmarks:
        return "No Face Detected"

    lms = result.face_landmarks[0]
    g   = lambda key: _px(lms, key, w, h)

    cheekbone_w = _dist(g("cheek_l"),      g("cheek_r"))
    jaw_w       = _dist(g("jaw_l"),        g("jaw_r"))
    face_len    = _dist(g("forehead_top"), g("chin_tip"))

    if cheekbone_w == 0:
        return "Detection Error"

    ratio = face_len / cheekbone_w

    if ratio >= 1.4:
        return "Oval / Oblong"
    elif 1.1 < ratio < 1.4 and cheekbone_w > jaw_w:
        return "Heart Shape"
    elif ratio <= 1.1:
        return "Round Shape"
    else:
        return "Square Shape"


# ── Full inference ────────────────────────────────────────────────────────────
def run_inference(cv2_img):
    face_shape = analyze_face_shape(cv2_img)

    rgb     = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor  = _transform(pil_img).unsqueeze(0).to(_device)

    with torch.no_grad():
        output     = _model(tensor)
        probs      = torch.softmax(output, dim=1)[0]
        idx        = torch.argmax(probs).item()
        condition  = _label_encoder.inverse_transform([idx])[0]
        confidence = round(probs[idx].item() * 100, 2)

    return {
        "face_shape" : face_shape,
        "condition"  : condition,
        "confidence" : confidence,
    }
