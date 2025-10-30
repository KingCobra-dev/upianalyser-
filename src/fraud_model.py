import pandas as pd
from sklearn.ensemble import IsolationForest
import json
import os
from pathlib import Path
import logging

# Configure logging for traceability
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
GOLD_DIR = Path("data/gold")


def load_gold_data():
    """
    Load feature-engineered gold data from Parquet for ML anomaly detection.
    """
    logger.info('Loading gold data for ML model...')
    gold_path = GOLD_DIR / "gold_transactions.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold data not found at {gold_path}. Run ETL first.")
    
    df = pd.read_parquet(gold_path)
    logger.info(f'Loaded gold data: {df.shape}')
    return df


def apply_isolation_forest(df):
    """
    Train Isolation Forest for unsupervised anomaly detection on gold data.
    Features: amount (transaction value), txn_frequency (user activity), geo_switch_count (location changes), error_code_count (system errors).
    Contamination=0.1 assumes ~10% fraudulent/anomalous transactions.
    """
    logger.info('Applying Isolation Forest anomaly detection...')
    
    # Select numeric features for anomaly detection: Focus on key fraud indicators
    feature_cols = ['amount', 'txn_frequency', 'geo_switch_count', 'error_code_count']
    X = df[feature_cols]
    
    # Initialize and fit Isolation Forest model
    model = IsolationForest(contamination=0.1, random_state=42)  # Assume 10% anomalies
    df['anomaly_score'] = model.fit_predict(X)
    df['anomaly'] = df['anomaly_score'] == -1  # -1 indicates anomaly
    
    anomaly_count = df['anomaly'].sum()
    logger.info(f'Detected {anomaly_count} anomalies out of {len(df)}')
    return df, model


def save_ml_alerts(df):
    """
    Save ML-detected anomalies as alerts in JSON format for investigation and alerting.
    """
    logger.info('Saving ML anomaly alerts...')
    alerts_df = df[df['anomaly'] == True]
    if len(alerts_df) == 0:
        logger.info('No ML alerts to save.')
        return
    
    # Select relevant columns for alerts: Include identifiers, scores, and features
    alert_columns = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp', 'anomaly_score', 
                     'anomaly', 'txn_frequency', 'geo_switch_count', 'error_code_count']
    alerts = alerts_df[alert_columns].to_dict('records')
    
    alerts_path = GOLD_DIR / "ml_alerts.json"  # Separate from rules-based alerts
    with open(alerts_path, 'w') as f:
        json.dump(alerts, f, default=str, indent=2)
    
    logger.info(f'Saved {len(alerts)} ML alerts to {alerts_path}')


if __name__ == "__main__":
    logger.info('Starting Isolation Forest anomaly detection...')
    try:
        df = load_gold_data()
        df, model = apply_isolation_forest(df)
        save_ml_alerts(df)
        logger.info('ML fraud model completed successfully.')
    except Exception as e:
        logger.error(f'ML fraud model failed: {e}')
        raise