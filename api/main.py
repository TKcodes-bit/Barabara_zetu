
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from datetime import datetime, timezone
import shutil
import uuid


# --------------------------------------------------
# 1. INITIALIZE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Barabara Zetu AI API",
    description="Road Damage Detection and Classification API",
    version="1.0.0"
)


# --------------------------------------------------
# 2. CONFIGURE CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 3. PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INCOMING_DIR = BASE_DIR / "data" / "incoming"

INCOMING_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# --------------------------------------------------
# 4. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to Barabara Zetu AI",
        "project": "Road Damage Detection System",
        "status": "running",
        "version": "1.0.0"
    }


# --------------------------------------------------
# 5. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "api_status": "online",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


# --------------------------------------------------
# 6. SINGLE IMAGE PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Upload JPG, JPEG or PNG."
        )

    # Temporary mock response until YOLO is integrated

    return {
        "filename": file.filename,
        "prediction_status": "mock",
        "message": "YOLO model integration is pending.",
        "detected_objects": [],
        "model": "YOLO11n"
    }


# --------------------------------------------------
# 7. BULK IMAGE UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/upload-data")
async def upload_data(files: list[UploadFile] = File(...)):

    if not files:
        raise HTTPException(
            status_code=400,
            detail="No files were provided."
        )

    uploaded_files = []
    rejected_files = []

    for file in files:

        extension = Path(file.filename or "").suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            rejected_files.append({
                "filename": file.filename,
                "reason": "Unsupported image format"
            })
            await file.close()
            continue

        safe_name = f"{uuid.uuid4().hex}{extension}"

        destination = INCOMING_DIR / safe_name

        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        uploaded_files.append(safe_name)

        await file.close()

    return {
        "message": "Bulk upload completed.",
        "uploaded_count": len(uploaded_files),
        "rejected_count": len(rejected_files),
        "uploaded_files": uploaded_files,
        "rejected_files": rejected_files
    }


# --------------------------------------------------
# 8. RETRAINING ENDPOINT
# --------------------------------------------------

@app.post("/retrain")
def retrain():

    # Temporary response until the retraining pipeline
    # is implemented.

    return {
        "status": "not_started",
        "message": "Retraining pipeline will be integrated in a later phase.",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

