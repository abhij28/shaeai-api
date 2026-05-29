# ── Base image — slim Python, no GPU needed on Railway free tier ──────────────
FROM python:3.10-slim

# System libs required by OpenCV and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py       .
COPY model.py      .
COPY inference.py  .

# Copy your trained model weights
# Make sure face_skin_diagnostics_best.pth is in this folder before building
COPY face_skin_diagnostics_best.pth .

# Railway injects PORT at runtime; default to 8000 locally
ENV PORT=8000

EXPOSE $PORT

CMD uvicorn main:app --host 0.0.0.0 --port $PORT
