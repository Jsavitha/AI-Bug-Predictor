from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv
from datetime import datetime, timezone
import joblib
import os


# =========================
# Load environment variables
# =========================

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

if not MONGODB_URI:
    raise RuntimeError(
        "MONGODB_URI was not found in the .env file"
    )


# =========================
# Create FastAPI application
# =========================

app = FastAPI(
    title="AI BugSense",
    description="AI-based software bug severity prediction system",
    version="1.0"
)


# =========================
# Enable CORS for React
# =========================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Connect to MongoDB Atlas
# =========================

mongo_client = MongoClient(MONGODB_URI)

# Test the connection
mongo_client.admin.command("ping")

print("MongoDB Atlas connected successfully!")

database = mongo_client["ai_bugsense"]

prediction_collection = database["predictions"]


# =========================
# Load trained ML components
# =========================

model = joblib.load(
    "models/bug_severity_model.pkl"
)

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)


# =========================
# Request format
# =========================

class BugRequest(BaseModel):
    description: str


# =========================
# Home endpoint
# =========================

@app.get("/")
def home():

    return {
        "message": "AI BugSense API is running!"
    }


# =========================
# Prediction endpoint
# =========================

@app.post("/predict")
def predict_bug(request: BugRequest):

    # Convert description into TF-IDF features
    features = vectorizer.transform(
        [request.description]
    )

    # Predict severity
    prediction = model.predict(features)[0]

    # Get probabilities
    probabilities = model.predict_proba(features)[0]

    # Convert encoded prediction to severity
    severity = str(
        label_encoder.inverse_transform(
            [prediction]
        )[0]
    )

    # Highest probability
    confidence = round(
        float(probabilities.max()),
        4
    )


    # =========================
    # Save result in MongoDB
    # =========================

    prediction_data = {
        "description": request.description,
        "severity": severity,
        "confidence": confidence,
        "timestamp": datetime.now(timezone.utc)
    }

    prediction_collection.insert_one(
        prediction_data
    )


    return {
        "severity": severity,
        "confidence": confidence
    }


# =========================
# Prediction history
# =========================

@app.get("/history")
def get_history():

    records = prediction_collection.find().sort(
        "timestamp",
        -1
    )

    history = []

    for record in records:

        history.append({
            "id": str(record["_id"]),
            "description": record["description"],
            "severity": record["severity"],
            "confidence": record["confidence"],
            "timestamp": record["timestamp"]
        })

    return history