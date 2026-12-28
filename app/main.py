
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import resume

app = FastAPI(
    title="Resume Screening & Job Recommendation System",
    description="ML and NLP based Resume Analysis API",
    version="1.0.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "https://resume-screening-frontend-q2rz.onrender.com"
    ],

    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Router
app.include_router(
    resume.router,
    prefix="/api",
    tags=["Resume Analysis"]
)


@app.get("/")
def home():
    return {
        "message": "Resume Screening System API is running!"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
