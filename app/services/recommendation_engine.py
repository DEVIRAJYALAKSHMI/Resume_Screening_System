
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.nlp.skill_extraction import extract_skills


class JobRecommendationEngine:

    def __init__(self, job_data_path):

        self.jobs = pd.read_csv(job_data_path)

        required_columns = [
            "job_id",
            "job_title",
            "category",
            "required_skills",
            "job_description"
        ]

        missing = set(required_columns) - set(self.jobs.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        self.jobs = self.jobs.fillna("")

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )

        # Combine skills and description
        self.job_texts = (
            self.jobs["job_title"].astype(str) + " " +
            self.jobs["required_skills"].astype(str) + " " +
            self.jobs["job_description"].astype(str)
        )

        self.job_vectors = self.vectorizer.fit_transform(
            self.job_texts
        )

    def recommend_jobs(self, resume_text, top_n=5):

        resume_text = str(resume_text)

        resume_vector = self.vectorizer.transform(
            [resume_text]
        )

        similarities = cosine_similarity(
            resume_vector,
            self.job_vectors
        ).flatten()

        resume_skills = set(
            extract_skills(resume_text)
        )

        recommendations = []

        for index, score in enumerate(similarities):

            job = self.jobs.iloc[index]

            required_skills = set(
                extract_skills(
                    job["required_skills"]
                )
            )

            matching_skills = sorted(
                resume_skills.intersection(
                    required_skills
                )
            )

            missing_skills = sorted(
                required_skills - resume_skills
            )

            recommendations.append({

                "job_id": int(job["job_id"]),

                "job_title": job["job_title"],

                "category": job["category"],

                "match_percentage": round(
                    float(score) * 100, 2
                ),

                "matching_skills": matching_skills,

                "missing_skills": missing_skills,

                "required_skills": sorted(
                    required_skills
                )

            })

        recommendations.sort(
            key=lambda x: x["match_percentage"],
            reverse=True
        )

        return recommendations[:top_n]
