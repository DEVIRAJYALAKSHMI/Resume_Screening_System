# Resume Screening System Architecture

The system has two main flows:

- **Runtime flow:** a browser uploads a PDF, FastAPI analyzes it, and returns a predicted resume category plus ranked job recommendations.
- **Training flow:** resume data is used offline to train and evaluate classifiers, then the selected model is stored for runtime use.

```mermaid
flowchart LR
    subgraph Client["Client / Browser"]
        UI["frontend/index.html<br/>Upload UI and results"]
        JS["frontend/script.js<br/>Validation, FormData, fetch"]
        UI --> JS
    end

    subgraph API["FastAPI Runtime"]
        MAIN["app/main.py<br/>FastAPI app + CORS"]
        ROUTER["app/routers/resume.py<br/>POST /api/analyze-resume"]
        PDF["PyMuPDF / fitz<br/>Extract PDF text"]
        TEMP["temp_resume.pdf<br/>Temporary local file"]
        CLEAN["app/nlp/text_preprocessing.py<br/>clean_text"]
        MODEL["Loaded classifier<br/>best_resume_classifier.joblib"]
        ENGINE["app/services/recommendation_engine.py<br/>JobRecommendationEngine"]
        SKILLS["app/nlp/skill_extraction.py<br/>extract_skills"]

        MAIN --> ROUTER
        ROUTER --> TEMP
        ROUTER --> PDF
        PDF -->|"Resume text"| ROUTER
        ROUTER --> CLEAN
        CLEAN -->|"Cleaned text"| MODEL
        ROUTER -->|"Raw resume text"| ENGINE
        ENGINE --> SKILLS
    end

    subgraph RuntimeData["Runtime Data Assets"]
        JOBS["dataset/job_descriptions.csv<br/>Jobs, titles, categories, skills"]
        CLASSIFIER["models/best_resume_classifier.joblib<br/>TF-IDF + Random Forest pipeline"]
        METADATA["models/model_metadata.json<br/>Algorithm and metrics"]

        JOBS --> ENGINE
        CLASSIFIER --> MODEL
        METADATA -.->|"Reference only"| MODEL
    end

    subgraph Training["Offline Model Training"]
        DATA["dataset/nlp_processed_resumes.csv<br/>Cleaned resumes + categories"]
        TRAIN["app/ml/train_model.py<br/>70/15/15 split"]
        ALGOS["Candidate classifiers<br/>Logistic Regression, Naive Bayes,<br/>Linear SVM, Random Forest"]
        SELECT["Validation macro-F1<br/>Select best pipeline"]
        TEST["Untouched test set<br/>Accuracy, precision, recall, F1"]
        OUTPUTS["models/<br/>Classifier, comparison CSV,<br/>classification report, confusion matrix,<br/>model metadata"]

        DATA --> TRAIN
        TRAIN --> ALGOS
        ALGOS --> SELECT
        SELECT --> TEST
        TEST --> OUTPUTS
    end

    subgraph Experiments["Experimentation"]
        NOTEBOOKS["notebooks/<br/>Dataset exploration, training,<br/>and recommendation testing"]
        NOTEBOOKS -.->|"Supports development"| TRAIN
    end

    JS -->|"HTTP POST multipart/form-data<br/>http://127.0.0.1:8000/api/analyze-resume"| MAIN
    ROUTER -->|"JSON: category + top 5 jobs"| JS

    MODEL -->|"Predicted category"| ROUTER
    ENGINE -->|"TF-IDF cosine similarity<br/>+ matching/missing skills"| ROUTER
    OUTPUTS -->|"Serialized best model"| CLASSIFIER
```

## Runtime Request Flow

1. The browser validates that a PDF was selected and sends it with `multipart/form-data`.
2. FastAPI accepts the request through `/api/analyze-resume`.
3. The router writes the upload to a temporary local PDF, extracts text with PyMuPDF, and deletes the temporary file afterward.
4. The extracted text is cleaned for category classification.
5. The serialized classifier predicts one of the resume categories.
6. The recommendation engine builds a TF-IDF vector for the raw resume text, compares it with job-description vectors using cosine similarity, and extracts matching and missing skills.
7. The API returns the predicted category and the five highest-ranked job recommendations.

## Key Architectural Characteristics

- **Thin browser client:** HTML/CSS/JavaScript handles upload, validation, API calls, and result rendering.
- **Single FastAPI application:** CORS configuration and route registration are centralized in `app/main.py`.
- **Module separation:** routing, NLP preprocessing, skill extraction, recommendation logic, and model training have separate modules.
- **No database:** job data and the trained classifier are loaded from local files.
- **Ephemeral upload handling:** uploaded PDFs are stored temporarily and removed in a `finally` block.
- **Offline model lifecycle:** training, validation, test evaluation, and model serialization are separate from the runtime API.
