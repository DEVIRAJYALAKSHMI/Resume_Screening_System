
import re

SKILLS = [
    "python", "java", "c++", "sql",
    "machine learning", "deep learning",
    "natural language processing", "nlp",
    "data analysis", "data science",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch",
    "power bi", "tableau", "excel",
    "html", "css", "javascript",
    "react", "django", "fastapi",
    "flask", "git", "docker",
    "aws", "azure", "mysql",
    "mongodb", "statistics",
    "recruitment", "communication",
    "spring boot", "rest api", "bootstrap"
]


def extract_skills(text):

    text = str(text).lower()

    found_skills = []

    for skill in SKILLS:

        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return sorted(set(found_skills))
