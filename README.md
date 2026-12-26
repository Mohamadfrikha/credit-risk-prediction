# Déploiement ML : risque de défaut de crédit

1. Copier `data.csv` dans `data/`
2. `python -m venv .venv` puis `.venv\Scripts\Activate`
3. `pip install -r requirements.txt`
4. `python training/train_model.py`        -> crée models/credit_model.joblib
5. `uvicorn app.main:app --reload`         -> http://127.0.0.1:8000/docs
6. `pytest -v`                              (2e terminal)
7. `streamlit run client/streamlit_app.py` (2e terminal)
8. `docker compose up -d --build`
