# ForecastIQ – E-commerce Sales Forecasting & Analytics

ForecastIQ is a machine learning-powered e-commerce analytics application that analyzes historical sales data, forecasts future revenue, detects unusual sales patterns, and provides interactive business performance reports.

The application uses **Random Forest and XGBoost regression models** alongside a Seasonal Naive baseline to generate and evaluate sales forecasts. It provides business insights through interactive dashboards, product and regional analysis, transaction filtering, and model performance comparisons.

Built with Python and Streamlit, the platform integrates Firebase Authentication and Cloud Firestore to support secure user access and persistent forecasting records.

## Key Features

- **Sales Analytics:** Track revenue, orders, average order value, product categories, and regional performance.
- **Sales Forecasting:** Generate configurable future sales predictions using Random Forest and XGBoost.
- **Model Evaluation:** Compare forecasting models using MAE, RMSE, MAPE, and R².
- **Anomaly Detection:** Identify unusual historical sales patterns for further investigation.
- **Business Insights:** Analyze revenue trends, top-performing categories, leading regions, and monthly performance.
- **Data Exploration:** Filter transaction records and upload compatible CSV datasets.
- **Forecast Visualization:** Compare historical sales with predicted values and forecast ranges.
- **Firebase Integration:** Implement email/password authentication, session management, and Firestore-based user and forecast history storage.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and ML logic |
| Streamlit | Interactive web application and dashboard |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Random Forest regression and evaluation metrics |
| XGBoost | Gradient-boosted sales forecasting |
| Plotly | Interactive charts and visualizations |
| Statsmodels | Statistical analysis dependency |
| Firebase Authentication | User registration and login |
| Firebase Admin SDK | Server-side authentication |
| Cloud Firestore | User profiles and forecast history |
| Requests | Firebase Authentication API communication |
| Python-dotenv | Environment configuration |
| Git & GitHub | Version control |

## Machine Learning Models

- Seasonal Naive Baseline
- Random Forest Regressor
- XGBoost Regressor

**Evaluation metrics:** MAE, RMSE, MAPE and R².

## Run Locally

```bash
pip install -r requirements.txt
```

```bash
PYTHONPATH=. streamlit run uploads/streamlit_app.py
```

## Project Domain

Machine Learning | E-commerce Analytics | Sales Forecasting | Business Intelligence | Data Visualization

**ForecastIQ – Predict Smarter. Grow Faster.**
