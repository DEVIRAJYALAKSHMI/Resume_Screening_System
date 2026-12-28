
import joblib
import sklearn
import os

if sklearn.__version__ != "1.10.0":
    raise RuntimeError(
        f"Expected scikit-learn 1.10.0, got {sklearn.__version__}"
    )

model_path = "models/best_resume_classifier.joblib"
new_path = "models/compressed_model.joblib"

model = joblib.load(model_path)

joblib.dump(model, new_path, compress=3)

print("Compressed model size:",
      round(os.path.getsize(new_path) / (1024 * 1024), 2), "MB")
