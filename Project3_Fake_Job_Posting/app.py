import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from scipy.sparse import csr_matrix, hstack

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "models", "fake_job_posting_model_v1.0.0.joblib")
)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model bundle not found at {MODEL_PATH}. Run the training notebook first."
    )

bundle = joblib.load(MODEL_PATH)
encoder = SentenceTransformer(bundle["text_model_name"])

app = FastAPI(
    title="Fake Job Posting Detection API",
    description="Predicts whether a job posting may be fraudulent using the trained Hugging Face + FLAML model.",
    version="1.0.0"
)

# Static Hugging Face Spaces must be allowed to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    records: list[dict]

@app.get("/")
def home():
    return {"message": "Fake Job Posting Detection API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_version": "1.0.0"}

@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.records:
        raise HTTPException(status_code=400, detail="Provide at least one job posting in records.")
    try:
        frame = pd.DataFrame(request.records)
        text_columns = bundle["text_columns"]
        if "posting_text" in frame.columns:
            posting_text = frame["posting_text"].fillna("").astype(str)
        else:
            for col in text_columns:
                if col not in frame.columns:
                    frame[col] = ""
                frame[col] = frame[col].fillna("").astype(str)
            posting_text = frame[text_columns].agg(" ".join, axis=1).str.strip()

        for col in bundle["categorical_features"]:
            if col not in frame.columns:
                frame[col] = "Unknown"
            frame[col] = frame[col].fillna("Unknown").astype(str)

        for col in bundle["numeric_features"]:
            if col not in frame.columns:
                frame[col] = np.nan
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        embeddings = encoder.encode(
            posting_text.tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        structured = bundle["structured_preprocessor"].transform(frame)
        combined = hstack([csr_matrix(embeddings), structured]).tocsr()
        probabilities = bundle["automl_model"].predict_proba(combined)[:, 1]
        threshold = float(bundle["threshold"])
        predictions = (probabilities >= threshold).astype(int)

        results = []
        for prediction, probability in zip(predictions, probabilities):
            results.append({
                "prediction": int(prediction),
                "classification": "Potentially Fraudulent" if int(prediction) == 1 else "Likely Genuine",
                "fraud_probability": float(probability),
                "threshold": threshold
            })
        return {"results": results, "model_version": "1.0.0"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}: {exc}")
