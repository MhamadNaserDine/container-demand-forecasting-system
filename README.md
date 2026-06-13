# Container Demand Forecasting System

An end-to-end machine learning and time series forecasting project that predicts future container demand using historical monthly container throughput data.

The system supports logistics and shipping planning by forecasting future container demand measured in TEUs.

---

## Project Overview

Container demand forecasting is important in logistics and shipping because companies need to plan future capacity before demand changes.

This project uses historical monthly container throughput data to predict future container demand. The final system includes data cleaning, exploratory data analysis, time series feature engineering, model comparison, dynamic forecasting, a Streamlit dashboard, a FastAPI backend, and Docker support.

---

## Business Problem

Shipping and logistics operations depend on accurate demand planning. If future container demand is underestimated, companies may face container shortages, delays, and inefficient operations. If demand is overestimated, companies may waste resources and increase costs.

This project helps answer questions such as:

* What will container demand look like in the next months?
* Is demand increasing or decreasing?
* Which forecasting model performs best?
* How can future demand support better logistics planning?

---

## Project Objective

The objective is to build a complete AI forecasting system that predicts future container demand using historical container throughput data.

The system predicts:

* Future monthly container demand
* Forecast horizon from 1 to 24 months
* Model performance using MAE, RMSE, and MAPE

---

## Problem Type

This is a time series forecasting and regression problem.

The target variable is numerical:

* Container demand

The model predicts future demand values based on historical demand patterns and time series features.

---

## Dataset

The dataset used in this project is the Singapore Monthly Container Throughput dataset from data.gov.sg.

The dataset contains monthly container throughput values measured in TEUs.

Main columns:

| Column               | Description                |
| -------------------- | -------------------------- |
| month                | Monthly date               |
| container_throughput | Container throughput value |

After cleaning, the columns were renamed to:

| Column           | Description                     |
| ---------------- | ------------------------------- |
| date             | Monthly date in datetime format |
| container_demand | Monthly container demand value  |

---

## Project Workflow

```text
Dataset
   ↓
Data Cleaning
   ↓
Exploratory Data Analysis
   ↓
Time Series Feature Engineering
   ↓
Model Training
   ↓
Model Comparison
   ↓
Best Model Selection
   ↓
Dynamic Forecasting
   ↓
Streamlit Dashboard
   ↓
FastAPI Backend
   ↓
Docker Support
```

---

## Features Created

Time series features were created to help the models understand historical demand patterns.

| Feature         | Description                          |
| --------------- | ------------------------------------ |
| year            | Year of the record                   |
| month           | Month number                         |
| quarter         | Quarter of the year                  |
| lag_1           | Demand from the previous month       |
| lag_2           | Demand from two months before        |
| lag_3           | Demand from three months before      |
| lag_12          | Demand from the same month last year |
| rolling_mean_3  | Average demand of previous 3 months  |
| rolling_mean_6  | Average demand of previous 6 months  |
| rolling_mean_12 | Average demand of previous 12 months |

---

## Models Used

Three regression models were trained and compared:

1. Linear Regression
2. Random Forest Regressor
3. XGBoost Regressor

The models were evaluated using a time-based train-test split. Random splitting was not used because this is a time series forecasting problem.

---

## Model Evaluation

| Model                   |    MAE |   RMSE |  MAPE |
| ----------------------- | -----: | -----: | ----: |
| Linear Regression       | 122.92 | 153.81 | 3.81% |
| XGBoost Regressor       | 235.44 | 308.32 | 6.79% |
| Random Forest Regressor | 237.24 | 310.75 | 6.83% |

The best model was Linear Regression because it achieved the lowest MAE, RMSE, and MAPE.

Linear Regression performed best because the data has a strong historical trend. Tree-based models such as Random Forest and XGBoost are powerful, but they may struggle more when forecasting future trend values.

---

## Forecast Example

Example output for a 6-month forecast:

| Month   | Predicted Container Demand |
| ------- | -------------------------: |
| 2026-05 |                    3821.86 |
| 2026-06 |                    3786.83 |
| 2026-07 |                    3833.67 |
| 2026-08 |                    3843.11 |
| 2026-09 |                    3843.49 |
| 2026-10 |                    3856.81 |

Unit: thousand TEUs

---

## Streamlit Dashboard

The project includes a professional Streamlit dashboard with two main sections:

### Charts & Data Analysis

This section includes:

* KPI cards
* Monthly container demand chart
* Yearly average container demand chart
* Monthly seasonality chart
* Model comparison table
* MAE, RMSE, and MAPE comparison charts
* Model interpretation table

### Prediction System

This section includes:

* Forecast duration selector
* Dynamic prediction generation
* Forecast KPI cards
* Historical demand and forecast chart
* Forecast results table
* Download forecast CSV button

---

## Dashboard Screenshots

### Dashboard Overview

![Dashboard Overview](screenshots/dashboard_overview.png)

### Monthly Container Demand Over Time

![Monthly Container Demand](screenshots/monthly_container_demand_over_time.png)

### Yearly Average Container Demand

![Yearly Average Demand](screenshots/yearly_average_container_demand.png)

### Monthly Seasonality Pattern

![Monthly Seasonality](screenshots/monthly_seasonality_pattern.png)

### Model Evaluation Results

![Model Evaluation](screenshots/model_evaluation_results.png)

### Model Metric Comparison

![Model Metric Comparison](screenshots/model_metric_comparison.png)

### Model Interpretation

![Model Interpretation](screenshots/model_interpretation.png)

### Prediction Controls

![Prediction Controls](screenshots/prediction_controls.png)

### Prediction Forecast Chart

![Prediction Forecast Chart](screenshots/prediction_forecast_chart.png)

### Prediction Forecast Results

![Prediction Forecast Results](screenshots/prediction_forecast_results.png)

---

## FastAPI Backend

The project includes a FastAPI backend that allows external systems to request demand forecasts.

Main endpoints:

| Endpoint            | Description                      |
| ------------------- | -------------------------------- |
| `/`                 | API home route                   |
| `/health`           | Check API health                 |
| `/model-info`       | Show model information           |
| `/predict?months=6` | Forecast future container demand |

### API Documentation

![API Docs](screenshots/api_docs.png)

### API Prediction Example

![API Prediction](screenshots/api_prediction.png)

---

## Project Structure

```text
container-demand-forecasting-system/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── container_throughput_monthly.csv
│   └── processed/
│
├── models/
│   └── best_container_demand_model.pkl
│
├── screenshots/
│
├── src/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   └── predict_demand.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── run_steps.txt
└── README.md
```

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd container-demand-forecasting-system
```

### 2. Create virtual environment

```bash
python -m venv .venv
```

### 3. Activate virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install requirements

```bash
pip install -r requirements.txt
```

### 5. Run data pipeline

```bash
python src/load_data.py
python src/clean_data.py
python src/feature_engineering.py
python src/train_models.py
python src/predict_demand.py
```

### 6. Run Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

### 7. Run FastAPI backend

```bash
python -m uvicorn api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## Docker Support

Build the Docker image:

```bash
docker build -t container-demand-api .
```

Run the container:

```bash
docker run -p 8000:8000 container-demand-api
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## Technologies Used

* Python
* pandas
* NumPy
* scikit-learn
* XGBoost
* Matplotlib
* Streamlit
* FastAPI
* Uvicorn
* Joblib
* Docker
* GitHub

---

## Key Learning Outcomes

This project demonstrates:

* Time series forecasting
* Regression modeling
* Feature engineering
* Model comparison
* Forecast evaluation
* Dashboard development
* API development
* Docker support
* End-to-end AI system design

---

## Conclusion

This project shows how machine learning can support container demand forecasting in logistics and shipping operations.

By combining data analysis, time series feature engineering, model comparison, dynamic forecasting, a dashboard, and an API, the project represents a complete AI forecasting system suitable for a junior AI engineer portfolio.
