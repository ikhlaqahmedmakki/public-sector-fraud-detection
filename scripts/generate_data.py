import os
import numpy as np
import pandas as pd

def generate_synthetic_data(num_rows=5000, seed=42):
    np.random.seed(seed)
    
    os.makedirs("data", exist_ok=True)
    
    departments = ["Transportation", "Health and Human Services", "Public Works", "Education", "Information Technology", "Police Department"]
    categories = ["Equipment", "Consulting", "Maintenance", "Supplies", "Software Licensing", "Construction"]
    payment_methods = ["ACH", "Wire Transfer", "Government Card", "Check"]
    
    vendor_ids = [f"VEND_{i:03d}" for i in range(1, 151)]
    
    # Assign baseline risk to some vendors to simulate rogue vendors
    rogue_vendors = np.random.choice(vendor_ids, size=15, replace=False)
    
    transaction_ids = [f"TXN_{i:05d}" for i in range(10000, 10000 + num_rows)]
    
    start_date = pd.to_datetime("2024-01-01")
    end_date = pd.to_datetime("2024-12-31")
    
    dates = start_date + pd.to_timedelta(np.random.randint(0, (end_date - start_date).days, num_rows), unit='D')
    
    dept_list = np.random.choice(departments, num_rows)
    cat_list = np.random.choice(categories, num_rows)
    pmt_list = np.random.choice(payment_methods, num_rows, p=[0.4, 0.2, 0.3, 0.1])
    vend_list = np.random.choice(vendor_ids, num_rows)
    
    amounts = np.exp(np.random.normal(log_mean:=8.5, log_std:=1.2, size=num_rows))
    amounts = np.clip(amounts, 50, 250000)
    
    is_weekend = np.array([1 if d.weekday() >= 5 else 0 for d in dates])
    invoice_counts = np.random.poisson(lam=1.2, size=num_rows) + 1
    
    is_anomaly = np.zeros(num_rows, dtype=int)
    anomaly_reasons = [''] * num_rows
    
    # Inject ~5% anomalies
    num_anomalies = int(num_rows * 0.05)
    anomaly_indices = np.random.choice(num_rows, size=num_anomalies, replace=False)
    
    for idx in anomaly_indices:
        is_anomaly[idx] = 1
        pattern_type = np.random.choice([1, 2, 3, 4])
        
        if pattern_type == 1:
            # Unusually high amounts
            amounts[idx] = np.random.uniform(300000, 1000000)
            anomaly_reasons[idx] = "Unusually high transaction amount"
        elif pattern_type == 2:
            # Weekend / off-hours suspicious payment
            is_weekend[idx] = 1
            amounts[idx] = np.random.uniform(50000, 200000)
            anomaly_reasons[idx] = "Suspicious weekend payment"
        elif pattern_type == 3:
            # Duplicate / high invoice count
            invoice_counts[idx] = np.random.randint(10, 35)
            amounts[idx] = np.random.uniform(20000, 150000)
            anomaly_reasons[idx] = "Abnormal invoice frequency"
        else:
            # Rogue vendor pattern
            vend_list[idx] = np.random.choice(rogue_vendors)
            amounts[idx] = np.random.uniform(100000, 500000)
            anomaly_reasons[idx] = "High-risk vendor activity"

    df = pd.DataFrame({
        "transaction_id": transaction_ids,
        "vendor_id": vend_list,
        "department": dept_list,
        "category": cat_list,
        "amount": np.round(amounts, 2),
        "transaction_date": dates.strftime("%Y-%m-%d"),
        "payment_method": pmt_list,
        "is_weekend": is_weekend,
        "invoice_count": invoice_counts,
        "is_anomaly": is_anomaly,
        "anomaly_reason": anomaly_reasons
    })
    
    output_path = "data/transactions.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully with {num_rows} rows at {output_path}. Anomaly count: {is_anomaly.sum()}")

if __name__ == "__main__":
    generate_synthetic_data()
