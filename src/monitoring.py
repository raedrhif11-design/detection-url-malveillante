import os
import sqlite3
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

def generate_drift_report(output_path: str = "data/drift_report.html") -> str:
    ref_path = "data/reference/reference_features.csv"
    db_path = "data/predictions.db"

    if not os.path.exists(ref_path) or not os.path.exists(db_path):
        return ""

    ref_df = pd.read_csv(ref_path)
    conn = sqlite3.connect(db_path)
    prod_df = pd.read_sql_query("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 500", conn)
    conn.close()

    feature_cols = list(ref_df.columns)
    if len(prod_df) < 5:
        return ""

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df[feature_cols], current_data=prod_df[feature_cols])
    report.save_html(output_path)
    return output_path
