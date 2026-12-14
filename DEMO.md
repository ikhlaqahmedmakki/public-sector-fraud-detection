# Public Sector Fraud Detection Investigator Guide

## Overview
This document explains how financial investigators use the Public Sector Fraud Detection dashboard and ML pipeline to uncover suspicious spending and vendor anomalies.

## 2-Minute Walkthrough

1. **Launch the Dashboard**
   Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. **Review High-Level KPIs**
   - Check total transaction volume and total dollars processed.
   - Immediately inspect the count and total dollar amount of flagged high-risk anomalies.

3. **Filter and Investigate**
   - Use the sidebar filters to isolate specific departments (e.g., Transportation, Public Works) or payment methods.
   - Adjust the Risk Score slider to focus on transactions scoring above 0.85 risk.

4. **Examine Flagged Transactions**
   - Review the detailed transaction table at the bottom of the dashboard.
   - Check the `anomaly_reason` column to identify why a payment was flagged (e.g., unusually high amount, suspicious weekend payment, abnormal invoice frequency, or high-risk vendor activity).

5. **Export & Audit**
   - Investigators can export filtered flagged CSV reports from `reports/flagged_transactions.csv` for formal audit and recovery procedures.
