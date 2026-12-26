# Credit Risk Prediction

A Machine Learning project for predicting credit default risk using 31,000+ loan records. The project covers data preprocessing, model training and evaluation, hyperparameter tuning, and deployment through a REST API built with FastAPI.

## Project Overview

The objective is to predict whether a loan applicant is likely to default on a loan based on available applicant and loan information.

Main steps:
- Data cleaning and preprocessing, including IQR-based outlier handling, encoding, and standardization.
- Comparison of seven classification algorithms.
- Model evaluation using cross-validation.
- Hyperparameter optimization with `GridSearchCV`.
- Saving the trained model with `Joblib`.
- Exposing predictions through a REST API built with FastAPI.
- API testing with PyTest.
- Containerization with Docker.
- A Streamlit client for interacting with the prediction service.

## Project Structure

```text
credit-risk-prediction/
├── app/                    # FastAPI application
├── client/                 # Streamlit client
├── data/                   # Dataset (add data.csv here)
├── models/                 # Saved trained model
├── notebooks/              # Jupyter notebooks for exploration and analysis
├── tests/                  # API tests
├── training/                # Model training pipeline
├── .gitignore
├── docker-compose.yml
├── dockerfile
├── pytest.ini
├── requirements.txt
└── README.md
```

## Technologies

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Data processing:** Pandas
- **Model serialization:** Joblib
- **API:** FastAPI
- **Testing:** PyTest
- **Containerization:** Docker
- **Notebook environment:** Jupyter Notebook
- **Client:** Streamlit

## Getting Started

### Prerequisites

- Python installed
- Git
- Docker and Docker Compose (for containerized execution)

### 1. Clone the repository

```bash
git clone https://github.com/Mohamadfrikha/credit-risk-prediction.git
cd credit-risk-prediction
```
### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python training/train_model.py
```

This step trains the model and saves the generated artifact to:

```text
models/credit_model.joblib
```

### 5. Start the FastAPI server

```bash
uvicorn app.main:app --reload
```

The API is available at:

- API: http://127.0.0.1:8000
- Interactive Swagger documentation: http://127.0.0.1:8000/docs

### 6. Run the tests

In a separate terminal, with the virtual environment activated:

```bash
pytest -v
```

### 7. Launch the Streamlit client

In another terminal:

```bash
streamlit run client/streamlit_app.py
```

### 8. Run with Docker Compose

To build and start the services:

```bash
docker compose up -d --build
```

To stop the services:

```bash
docker compose down
```

## Model Development

The Jupyter notebooks in `notebooks/` contain the exploratory analysis and machine learning workflow. The training pipeline is located in `training/`.

The workflow includes:
1. Loading and exploring the loan dataset.
2. Cleaning and preprocessing the data.
3. Preparing features and target labels.
4. Training and comparing seven classification algorithms.
5. Evaluating models using cross-validation and classification metrics.
6. Tuning hyperparameters with `GridSearchCV`.
7. Saving the selected model for use by the API.

## Selected Model

After comparing seven classification algorithms and performing hyperparameter tuning using `GridSearchCV`, **Gradient Boosting** was selected as the final model.

The model achieved the following evaluation results:

- **AUC-ROC:** 0.946
- **F1-score:** 0.812

The trained model is saved using `Joblib` as `models/credit_model.joblib`.

FastAPI loads this trained model to provide credit default risk predictions through REST API endpoints.

## API

The FastAPI application serves predictions from the trained model. Once the server is running, open the Swagger UI at `http://127.0.0.1:8000/docs` to explore and test the available endpoints.

## Testing

Run the automated tests with:

```bash

pytest -v
```

## Author

**Mohamed Frikha**

GitHub: [Mohamadfrikha](https://github.com/Mohamadfrikha)

## License

No license has been specified for this project.
