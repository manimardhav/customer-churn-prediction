from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predictor import predict, SCHEMA, REPORT

app = FastAPI(title="Customer Churn API")
class CustomerInput(BaseModel):
    customer: dict[str, Any]

@app.get("/")
def home():
    return {"service": "Customer churn prediction", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/schema")
def schema():
    return SCHEMA

@app.get("/metrics")
def metrics():
    return REPORT

@app.post("/predict")
def prediction(body: CustomerInput):
    try:
        return predict(body.customer)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
