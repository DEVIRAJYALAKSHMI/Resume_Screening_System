
import re
import os
import nltk

# Set project-level NLTK data directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

NLTK_DATA_DIR = os.path.join(BASE_DIR, "nltk_data")

os.makedirs(NLTK_DATA_DIR, exist_ok=True)

nltk.data.path.insert(0, NLTK_DATA_DIR)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Check and download required resources if missing
resources = {
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4",
    "tokenizers/punkt": "punkt",
    "tokenizers/punkt_tab": "punkt_tab"
}

for resource_path, package in resources.items():
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(
            package,
            download_dir=NLTK_DATA_DIR,
            quiet=True
        )

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    words = nltk.word_tokenize(text)

    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(cleaned_words)
