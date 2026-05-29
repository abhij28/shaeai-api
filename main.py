# =============================================================================
#  ShaeAI — FastAPI Server
#  Endpoints:
#    GET  /health          → liveness check
#    POST /analyze/photo   → upload image → get face shape + skin condition
# =============================================================================

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2

from inference import run_inference, load_model

app = FastAPI(
    title="ShaeAI Face Diagnostic API",
    description="Detects face shape and skin condition from a photo.",
    version="1.0.0",
)

# Allow requests from any frontend (browser, mobile app, Postman, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model once when the server starts ────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    load_model()
    print("✅ Model loaded and ready.")


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "message": "ShaeAI API is running."}


# ── Main inference endpoint ───────────────────────────────────────────────────
@app.post("/analyze/photo")
async def analyze_photo(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/bmp", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Send jpg/png/bmp/webp.",
        )

    # Read uploaded bytes → OpenCV BGR image
    contents = await file.read()
    np_arr   = np.frombuffer(contents, np.uint8)
    cv2_img  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if cv2_img is None:
        raise HTTPException(status_code=422, detail="Could not decode the image.")

    try:
        result = run_inference(cv2_img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    return {
        "face_shape"      : result["face_shape"],
        "skin_condition"  : result["condition"],
        "confidence_pct"  : result["confidence"],
    }
