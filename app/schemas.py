from typing import Literal

from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    """Données envoyées par le client : la demande de prêt d'un emprunteur."""

    age: int = Field(..., ge=18, le=100, description="Âge (ans)", examples=[28])
    annual_income: float = Field(..., gt=0, description="Revenu annuel", examples=[55000])
    employment_length: float = Field(
        ..., ge=0, le=60, description="Ancienneté professionnelle (années)", examples=[4]
    )
    loan_amount: float = Field(..., gt=0, description="Montant du prêt", examples=[8000])
    interest_rate: float = Field(
        ..., ge=0, le=50, description="Taux d'intérêt (%)", examples=[11.0]
    )
    credit_history_length: int = Field(
        ..., ge=0, le=60, description="Ancienneté de l'historique de crédit (années)", examples=[4]
    )
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Grade du prêt", examples=["B"]
    )
    previous_default: Literal["No", "Yes"] = Field(
        ..., description="Défaut de paiement antérieur ?", examples=["No"]
    )
    home_ownership: Literal["MORTGAGE", "OWN", "RENT"] = Field(
        ..., description="Situation de logement", examples=["RENT"]
    )
    loan_purpose: Literal[
        "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"
    ] = Field(..., description="Objet du prêt", examples=["EDUCATION"])


class PredictionResponse(BaseModel):
    """Réponse renvoyée par l'API."""

    class_id: int
    class_name: str
    default_probability: float
    threshold: float
    probabilities: dict[str, float]
