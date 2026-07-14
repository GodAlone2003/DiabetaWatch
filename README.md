# DiabetaWatch

A wearable health watch that predicts or serves as a risk indicator monitor for both Diabetes and then Hypertension.

## DiabetaWatch — ML Models

Type 2 Diabetes and Hypertension risk classifiers for the DiabetaWatch
wearable, as described in Section 4.1 of the Supervisor Progress Report.

## What's here

| Model | Dataset | Algorithm | Output |
|---|---|---|---|
| `diabetes_model.joblib` | Pima Indians Diabetes Dataset | XGBoost | Low / Medium / High |
| `hypertension_model.joblib` | UCI Heart Disease Dataset (Cleveland, 303 patients) | XGBoost | Low / Medium / High |

Both models output a probability which is converted to a Low/Medium/High
band by `src/risk_utils.py` (thresholds: <0.33 Low, 0.33–0.66 Medium,
>0.66 High — placeholder cut points, not clinically validated yet).

## Project structure

```
diabetawatch-ml/
├── data/
│   ├── pima_diabetes.csv      # training data (diabetes)
│   └── heart.csv              # training data (hypertension)
├── models/
│   ├── diabetes_model.joblib
│   ├── diabetes_features.json
│   ├── hypertension_model.joblib
│   └── hypertension_features.json
├── src/
│   ├── train_diabetes.py      # trains + saves the diabetes model
│   ├── train_hypertension.py  # trains + saves the hypertension model
│   ├── risk_utils.py          # probability -> Low/Med/High banding
│   └── api.py                 # FastAPI /predict backend + CSV logging
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the models

```bash
python src/train_diabetes.py
python src/train_hypertension.py
```

Each script prints holdout accuracy / ROC AUC and saves the trained
model + its expected feature order to `models/`.

## Run the prediction backend

```bash
cd src
uvicorn api:app --reload
```

Then:

```bash
curl -X POST http://127.0.0.1:8000/predict/diabetes \
  -H "Content-Type: application/json" \
  -d '{"pregnancies":2,"glucose":150,"blood_pressure":80,"skin_thickness":30,"insulin":100,"bmi":32,"diabetes_pedigree":0.5,"age":45}'

curl -X POST http://127.0.0.1:8000/predict/hypertension \
  -H "Content-Type: application/json" \
  -d '{"age":55,"sex":1,"cp":2,"trestbps":140,"chol":250,"fbs":0,"restecg":1,"thalach":150,"exang":0,"oldpeak":1.2,"slope":1,"ca":0,"thal":2}'
```

Every call is appended to `data/predictions_log.csv`, matching the "CSV
data logging (FastAPI backend)" deliverable in the progress report.

## Next steps (from the report)

- Recalibrate Low/Medium/High thresholds once real wearable sensor data
  with labelled outcomes is available.
- Map the wearable's raw sensor signals (HR, SpO2, skin temp, GSR,
  activity) onto the feature sets these models expect, or retrain
  directly on wearable-derived features once collected.
- Wire this API up to the React dashboard via the Web Bluetooth gateway.

## Disclaimer

DiabetaWatch is a risk indicator, not a medical diagnostic device. All
predictions should be reviewed by a qualified healthcare professional.
