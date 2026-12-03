# RiskServe-API (CredShield Loan Scoring)

An end-to-end Machine Learning web application that predicts retail & MSME loan approval eligibility in real time. Built with **Scikit-Learn**, **FastAPI**, and a responsive HTML/JavaScript frontend.

## Key Features
- **Customer-Friendly Web Interface:** Interactive dropdown form for applicant demographics, income (₹), loan term, and credit history (`/`).
- **RESTful Prediction API:** FastAPI backend with Pydantic input validation and automated Swagger UI documentation (`/docs`).
- **Calibrated Risk Engine:** Uses a serialized Scikit-Learn preprocessing and Logistic Regression pipeline.

## Project Structure
- `app.py` — FastAPI server, Pydantic schema, HTML dropdown UI, and `/predict` inference endpoint.
- `credshield_model.joblib` — Serialized Scikit-Learn preprocessing & Logistic Regression pipeline.
- `requirements.txt` — Python dependencies.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/mihir-gharat/RiskServe-API.git](https://github.com/mihir-gharat/RiskServe-API.git)
   cd RiskServe-API
