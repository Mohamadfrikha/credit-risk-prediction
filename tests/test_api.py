import pytest
from fastapi.testclient import TestClient

from app.main import app

BON_PROFIL = {
    "age": 35,
    "annual_income": 90000,
    "employment_length": 10,
    "loan_amount": 5000,
    "interest_rate": 7.5,
    "credit_history_length": 10,
    "loan_grade": "A",
    "previous_default": "No",
    "home_ownership": "OWN",
    "loan_purpose": "EDUCATION",
}

PROFIL_RISQUE = {
    "age": 22,
    "annual_income": 25000,
    "employment_length": 0,
    "loan_amount": 10000,
    "interest_rate": 17.5,
    "credit_history_length": 2,
    "loan_grade": "E",
    "previous_default": "Yes",
    "home_ownership": "RENT",
    "loan_purpose": "MEDICAL",
}


@pytest.fixture(scope="module")
def client():
    # Le bloc `with` déclenche le lifespan, donc le chargement du modèle
    with TestClient(app) as c:
        yield c


def test_root(client):
    assert client.get("/").status_code == 200


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_bon_profil(client):
    response = client.post("/predict", json=BON_PROFIL)
    assert response.status_code == 200
    assert response.json()["class_name"] == "non_defaut"


def test_predict_profil_risque(client):
    response = client.post("/predict", json=PROFIL_RISQUE)
    assert response.status_code == 200
    assert response.json()["class_name"] == "defaut"


def test_risque_plus_eleve_que_bon_profil(client):
    p_bon = client.post("/predict", json=BON_PROFIL).json()["default_probability"]
    p_risque = client.post("/predict", json=PROFIL_RISQUE).json()["default_probability"]
    assert p_risque > p_bon


def test_predict_missing_field(client):
    data = {k: v for k, v in BON_PROFIL.items() if k != "loan_grade"}
    assert client.post("/predict", json=data).status_code == 422


def test_predict_out_of_range(client):
    response = client.post("/predict", json={**BON_PROFIL, "age": 5})
    assert response.status_code == 422


def test_predict_unknown_category(client):
    response = client.post("/predict", json={**BON_PROFIL, "loan_grade": "Z"})
    assert response.status_code == 422


def test_probabilities_sum_to_one(client):
    probabilities = client.post("/predict", json=BON_PROFIL).json()["probabilities"]
    assert abs(sum(probabilities.values()) - 1) < 1e-6
