
import pymupdf
import shutil
import os
import joblib
import tempfile
import logging

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.recommendation_engine import JobRecommendationEngine
from app.nlp.text_preprocessing import clean_text


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Router
router = APIRouter()


# Project paths
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "compressed_model.joblib"
)

JOB_DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "job_descriptions.csv"
)


# Load ML model
logger.info("Loading resume classification model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

logger.info("Resume model loaded successfully")


# Initialize recommendation engine
logger.info("Initializing recommendation engine...")

if not os.path.exists(JOB_DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {JOB_DATA_PATH}")

engine = JobRecommendationEngine(JOB_DATA_PATH)

logger.info("Recommendation engine initialized successfully")


# Resume analysis API
@router.post("/analyze-resume")
async def analyze_resume(file: UploadFile = File(...)):

    logger.info("STEP 1: Resume analysis started")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF resume."
        )

    temp_path = None

    try:

        # Save uploaded PDF
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False,
            dir=BASE_DIR
        ) as temp_file:

            temp_path = temp_file.name
            shutil.copyfileobj(file.file, temp_file)

        logger.info("STEP 2: PDF uploaded successfully")

        # Extract PDF text
        with pymupdf.open(temp_path) as doc:

            resume_text = "\n".join(
                page.get_text() for page in doc
            )

        logger.info("STEP 3: PDF text extracted")

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found. Please upload a text-based PDF."
            )

        # NLP preprocessing
        cleaned_text = clean_text(resume_text)

        logger.info("STEP 4: Text preprocessing completed")

        if not cleaned_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Unable to process resume text."
            )

        # ML prediction
        predicted_category = model.predict([cleaned_text])[0]

        logger.info(
            "STEP 5: Model prediction completed. Category: %s",
            predicted_category
        )

        # Job recommendations
        recommendations = engine.recommend_jobs(
            resume_text,
            top_n=5
        )

        logger.info("STEP 6: Job recommendations completed")

        return {
            "filename": file.filename,
            "predicted_category": str(predicted_category),
            "recommendations": recommendations
        }

    except HTTPException:
        raise

    except Exception as e:

        logger.exception("Resume analysis failed")

        raise HTTPException(
            status_code=500,
            detail=f"Resume analysis failed: {str(e)}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
