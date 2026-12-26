from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import load_model, predict
from app.schemas import LoanApplication, PredictionResponse

# Dictionnaire partagé qui contient le modèle chargé en mémoire
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()  # une seule fois, au démarrage
    yield
    state.clear()


app = FastAPI(title="API Risque de crédit", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "API Risque de crédit opérationnelle"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(application: LoanApplication):
    bundle = state.get("model")
    if bundle is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        return predict(bundle, application.model_dump())
    except Exception:
        # On ne renvoie jamais la trace Python au client
        raise HTTPException(status_code=500, detail="Erreur interne de prédiction")
