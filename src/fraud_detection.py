import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import joblib

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    print("Loading dataset...")
    df = pd.read_csv("data/transactions.csv")
    
    # Feature Engineering
    print("Engineering features...")
    df['category_mean_amount'] = df.groupby('category')['amount'].transform('mean')
    df['amount_ratio_to_category'] = df['amount'] / (df['category_mean_amount'] + 1e-5)
    
    df['vendor_txn_count'] = df.groupby('vendor_id')['transaction_id'].transform('count')
    df['vendor_total_amount'] = df.groupby('vendor_id')['amount'].transform('sum')
    
    # Select features for Isolation Forest
    feature_cols = [
        'amount', 
        'amount_ratio_to_category', 
        'is_weekend', 
        'invoice_count', 
        'vendor_txn_count',
        'vendor_total_amount'
    ]
    
    X = df[feature_cols].copy()
    
    # Train Isolation Forest
    print("Training Isolation Forest model...")
    model = IsolationForest(
        n_estimators=100, 
        contamination=0.05, 
        random_state=42
    )
    model.fit(X)
    
    # Predict anomalies (-1 for anomaly, 1 for normal)
    preds = model.predict(X)
    df['predicted_anomaly'] = np.where(preds == -1, 1, 0)
    
    # Decision function score (lower score = more anomalous)
    df['anomaly_score'] = model.decision_function(X)
    # Convert decision function to risk score (0 to 1, higher = riskier)
    min_score = df['anomaly_score'].min()
    max_score = df['anomaly_score'].max()
    df['risk_score'] = 1 - ((df['anomaly_score'] - min_score) / (max_score - min_score + 1e-5))
    
    # Evaluate performance
    y_true = df['is_anomaly']
    y_pred = df['predicted_anomaly']
    
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    total_flagged = int(y_pred.sum())
    total_amount_flagged = float(df[df['predicted_anomaly'] == 1]['amount'].sum())
    
    print(f"Model Metrics -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, Flagged: {total_flagged}")
    
    # Save model metrics
    metrics_report = f"""Public Sector Fraud Detection Model Metrics
=========================================
Total Transactions: {len(df)}
Total Flagged Anomalies: {total_flagged}
Total Flagged Amount: ${total_amount_flagged:,.2f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1-Score: {f1:.4f}
"""
    with open("reports/model_metrics.txt", "w") as f:
        f.write(metrics_report)
        
    # Save flagged transactions
    flagged_df = df[df['predicted_anomaly'] == 1].sort_values(by='risk_score', ascending=False)
    flagged_df.to_csv("reports/flagged_transactions.csv", index=False)
    
    # Save processed full dataset for app usage
    df.to_csv("data/transactions_scored.csv", index=False)
    
    # Save trained model
    joblib.dump(model, "models/fraud_model.joblib")
    print("Model saved to models/fraud_model.joblib and reports generated successfully.")

if __name__ == "__main__":
    main()
