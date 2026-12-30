import re
import os
import nltk
import logging

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Logging
logger = logging.getLogger(__name__)

# Project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

NLTK_DATA_DIR = os.path.join(BASE_DIR, "nltk_data")

os.makedirs(NLTK_DATA_DIR, exist_ok=True)

nltk.data.path.insert(0, NLTK_DATA_DIR)

# Download required NLTK resources
resources = {
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4"
}

for resource_path, package in resources.items():
    try:
        nltk.data.find(resource_path)
        logger.info("%s resource available", package)

    except LookupError:
        logger.info("Downloading NLTK resource: %s", package)

        success = nltk.download(
            package,
            download_dir=NLTK_DATA_DIR,
            quiet=True
        )

        if not success:
            raise RuntimeError(
                f"Failed to download NLTK resource: {package}"
            )

# Initialize NLP components
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

logger.info("NLP components initialized successfully")


def clean_text(text):

    logger.info("Starting text preprocessing")

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Keep English letters and numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Simple tokenization without NLTK punkt
    words = text.split()

    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    result = " ".join(cleaned_words)

    logger.info("Text preprocessing completed successfully")

    return result
