"""
Hirix Resume Screening System - Configuration
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, UPLOADS_DIR]:
    dir_path.mkdir(exist_ok=True)

# File Paths
RESUMES_DIR = BASE_DIR / "Resumes PDF"
POSTINGS_CSV = BASE_DIR / "postings.csv"

# Text Extraction Settings
MAX_RESUME_SIZE_MB = 10
SUPPORTED_PDF_EXTENSIONS = [".pdf"]
OCR_DPI = 300
OCR_TIMEOUT = 30

# Feature Extraction
SKILLS_KEYWORDS_FILE = MODELS_DIR / "skills_keywords.json"
SHORT_FORMS_FILE = MODELS_DIR / "short_forms.json"
STOPWORDS_CUSTOM = [
    "resume", "curriculum", "vitae", "cv", "page", "email", 
    "phone", "address", "linkedin", "github", "portfolio"
]

# Scoring Weights
SKILLS_WEIGHT = 0.40
EXPERIENCE_WEIGHT = 0.25
EDUCATION_WEIGHT = 0.15
SEMANTIC_WEIGHT = 0.20

# Experience Levels
EXPERIENCE_LEVELS = {
    "entry": (0, 2),
    "mid": (2, 5),
    "senior": (5, 10),
    "expert": (10, 50)
}

# Model Settings
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 32
MAX_WORKERS = 4

# Output Settings
TOP_RESULTS_DEFAULT = 50
MIN_SCORE_THRESHOLD = 0.1

# Relevance Classification Settings
RELEVANCE_THRESHOLD_DEFAULT = 0.50  # Score >= 50% = Relevant
RELEVANCE_LABELS = {
    "highly_relevant": (0.80, 1.00, "Highly Relevant"),
    "relevant": (0.50, 0.80, "Relevant"),
    "low_relevance": (0.30, 0.50, "Low Relevance"),
    "not_relevant": (0.00, 0.30, "Not Relevant")
}

# Coarse Pre-Filter Settings (Stage 1 — before expensive feature extraction)
COARSE_FILTER_THRESHOLD = 0.15  # Resumes below this skip detailed feature extraction
COARSE_FILTER_ENABLED = True    # Enable two-stage pipeline by default
MIN_RESUME_WORDS = 80           # Minimum words for a resume to be considered valid

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = BASE_DIR / "hirix.log"
