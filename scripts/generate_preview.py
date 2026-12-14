import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main():
    os.makedirs("images", exist_ok=True)
    
    # Load scored data
    data_path = "data/transactions_scored.csv"
    if not os.path.exists(data_path):
        # Fallback if not run yet
        print("Running preprocessing/training first...")
        import subprocess
        subprocess.run(["python", "scripts/generate_data.py"])
        subprocess.run(["python", "src/fraud_detection.py"])
        
    df = pd.read_csv(data_path)
    
    # Set plot style
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Anomaly Scatter Plot: Amount vs Risk Score
    fig, ax = plt.subplots(figsize=(10, 6))
    
    normal = df[df['predicted_anomaly'] == 0]
    flagged = df[df['predicted_anomaly'] == 1]
    
    ax.scatter(normal['risk_score'], normal['amount'] / 1e3, color='#3498db', alpha=0.5, s=25, label='Normal Transactions')
    ax.scatter(flagged['risk_score'], flagged['amount'] / 1e3, color='#e74c3c', alpha=0.8, s=50, label='Flagged Anomalies', marker='x')
    
    ax.set_title("Transaction Amount vs Anomaly Risk Score", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Anomaly Risk Score", fontsize=12)
    ax.set_ylabel("Transaction Amount ($ in thousands)", fontsize=12)
    ax.legend(frameon=True, facecolor='white', loc='upper left')
    
    plt.tight_layout()
    plt.savefig("images/anomaly_scatter.png", dpi=300)
    plt.close()
    
    # 2. Flagged by Department Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dept_flagged = flagged.groupby('department')['amount'].sum().reset_index()
    dept_flagged = dept_flagged.sort_values(by='amount', ascending=True)
    
    bars = ax.barh(dept_flagged['department'], dept_flagged['amount'] / 1e3, color='#e67e22')
    
    ax.set_title("Flagged Transaction Amounts by Department", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Total Flagged Amount ($ in thousands)", fontsize=12)
    ax.set_ylabel("Department", fontsize=12)
    
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 2, bar.get_y() + bar.get_height()/2, f"${width:,.1f}k", 
                va='center', ha='left', fontsize=10, fontweight='bold')
                
    plt.tight_layout()
    plt.savefig("images/flagged_by_department.png", dpi=300)
    plt.close()
    
    print("Preview images generated successfully in images/")

if __name__ == "__main__":
    main()
