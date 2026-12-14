# Public Sector Fraud Detection

A machine learning pipeline and interactive dashboard that flags high-risk transactions and vendor anomalies in public spending.

## Key Results
- Total Transactions: 5,000
- Total Flagged Anomalies: 250
- Precision: 0.8400
- Recall: 0.8400
- F1-Score: 0.8400

## How It Works
The pipeline builds synthetic public spending data with injected fraud patterns like oversized payments, weekend spikes, and repeat invoicing. It engineers features such as category spending ratios and vendor transaction counts. An unsupervised Isolation Forest model scores each transaction for anomaly risk.

## Streamlit Dashboard Features
- Top KPI summary cards for total spend and flagged anomalies.
- Sidebar filters for department, payment method, and risk score.
- Visual charts showing risk distributions and flagged amounts by department.
- Detailed transaction table explaining why each payment was flagged.

## Tech Stack
- Python
- Pandas and NumPy
- Scikit-Learn
- Streamlit
- Plotly and Matplotlib
- Joblib

## How to Run It
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate data, train the model, and create preview charts:
   ```bash
   python scripts/generate_data.py
   python src/fraud_detection.py
   python scripts/generate_preview.py
   ```
3. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## Visualizations

### Transaction Amount vs Risk Score
![Anomaly Scatter](images/anomaly_scatter.png)

### Flagged Amounts by Department
![Flagged by Department](images/flagged_by_department.png)

*Note: The dataset used in this project is entirely synthetic.*
