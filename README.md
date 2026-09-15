# 🔮 Customer Churn Prediction — ML + Web UI

A full-stack machine learning web application that predicts **telecom customer churn** using a **Random Forest classifier** with an interactive, dark-themed web UI built with Flask.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1-green?logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Project Overview

Customer churn is when a customer stops doing business with a company. This project:
- Trains a **Random Forest model** on IBM's Telco Customer Churn dataset
- Uses **SMOTE** to handle class imbalance (~73% Non-Churn vs ~27% Churn)
- Achieves **~77–78% test accuracy**
- Serves predictions through a **Flask REST API**
- Presents a **3-step wizard UI** with animated probability gauge

---

## 🎯 Features

| Feature | Details |
|---|---|
| **ML Model** | Random Forest Classifier (100 trees) |
| **Imbalance Handling** | SMOTE oversampling on training set |
| **Encoding** | LabelEncoder for 15 categorical features |
| **API** | `POST /predict` — returns prediction + probability + risk level |
| **UI** | 3-step wizard, animated SVG gauge, dark glassmorphism design |
| **Accuracy** | ~77.71% on unseen test data |

---

## 🗂️ Project Structure

```
customer-churn-prediction/
│
├── app.py                                      # Flask server — loads model, serves UI & /predict API
├── requirements.txt                            # Python dependencies
├── Customer_Churn_Prediction_using_ML.ipynb   # Full ML analysis notebook
│
├── models/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # IBM Telco dataset (7,043 customers, 21 features)
│   ├── customer_churn_model.pkl               # Trained Random Forest model
│   └── encoders.pkl                           # Fitted LabelEncoders for all categorical columns
│
├── static/
│   ├── css/style.css                          # Dark glassmorphism stylesheet
│   └── js/main.js                             # Multi-step form + animated gauge logic
│
└── templates/
    └── index.html                             # 3-step wizard HTML
```

---

## 📊 Dataset

**IBM Telco Customer Churn Dataset**
- **Source**: [Kaggle — blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Rows**: 7,043 customers
- **Columns**: 21 features (demographics, services, billing)
- **Target**: `Churn` (Yes/No → 1/0)

### Key Features

| Category | Features |
|---|---|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, MonthlyCharges, TotalCharges, PaymentMethod, PaperlessBilling |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model *(generates pkl files in `models/`)*
```bash
python -c "
import os, pickle, pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

df = pd.read_csv('models/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df.drop(columns=['customerID'], inplace=True)
df['TotalCharges'] = df['TotalCharges'].replace({' ': '0.0'}).astype(float)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder(); df[col] = le.fit_transform(df[col]); encoders[col] = le
with open('models/encoders.pkl', 'wb') as f: pickle.dump(encoders, f)

X, y = df.drop(columns=['Churn']), df['Churn']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

rfc = RandomForestClassifier(random_state=42, n_estimators=100)
rfc.fit(X_sm, y_sm)
with open('models/customer_churn_model.pkl', 'wb') as f:
    pickle.dump({'model': rfc, 'features_names': list(X.columns)}, f)
print('Done! Test accuracy:', rfc.score(X_te, y_te))
"
```

### 4. Run the App
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 🚀 API Reference

### `POST /predict`

**Request Body** (JSON):
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "Yes",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 65.0,
  "TotalCharges": 780.0
}
```

**Response** (JSON):
```json
{
  "churn_label": "No Churn",
  "churn_probability": 17.0,
  "no_churn_probability": 83.0,
  "prediction": 0,
  "risk_level": "Low"
}
```

| `risk_level` | Churn Probability |
|---|---|
| `Low` | < 30% |
| `Medium` | 30–60% |
| `High` | > 60% |

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| Test Accuracy | **77.71%** |
| Precision (Non-Churn) | 0.85 |
| Recall (Non-Churn) | 0.85 |
| Precision (Churn) | 0.58 |
| Recall (Churn) | 0.59 |
| Cross-Val Accuracy (5-fold) | **~84%** |

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **ML**: scikit-learn, XGBoost, imbalanced-learn
- **Data**: pandas, NumPy
- **Frontend**: Vanilla HTML/CSS/JavaScript (no frameworks)
- **Serialization**: pickle

---

## 📝 License

MIT License — feel free to use, modify, and distribute.
