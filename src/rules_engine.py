import pandas as pd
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
    Load feature-engineered gold data from Parquet for fraud analysis.
    """
    logger.info('Loading gold data...')
    gold_path = GOLD_DIR / "gold_transactions.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold data not found at {gold_path}. Run ETL first.")
    
    df = pd.read_parquet(gold_path)
    logger.info(f'Loaded gold data: {df.shape}')
    return df


def apply_rules(df):
    """
    Apply rule-based fraud detection:
    - Rule 1: High-value transactions (>50000) with geo-switching (>2 switches) indicating potential location fraud.
    - Rule 2: High transaction frequency (>10 txns/user) combined with error codes (>0) suggesting bot or anomalous behavior.
    """
    logger.info('Applying fraud detection rules...')
    
    # Rule 1: High value (>50000) AND geo switch count > 2
    high_value = df['amount'] > 50000
    geo_suspicious = df['geo_switch_count'] > 2
    rule1 = high_value & geo_suspicious
    
    # Rule 2: High txn frequency (>10) AND error code count > 0
    high_freq = df['txn_frequency'] > 10
    has_errors = df['error_code_count'] > 0
    rule2 = high_freq & has_errors
    
    # Overall fraud flag: Combine rules for comprehensive detection
    df['fraud_flag'] = rule1 | rule2
    
    flagged_count = df['fraud_flag'].sum()
    logger.info(f'Flagged {flagged_count} suspicious transactions out of {len(df)}')
    return df


def save_alerts(df):
    """
    Save flagged transactions as alerts in JSON format for further investigation.
    """
    logger.info('Saving fraud alerts...')
    alerts_df = df[df['fraud_flag'] == True]
    if len(alerts_df) == 0:
        logger.info('No alerts to save.')
        return
    
    # Select relevant columns for alerts: Focus on key identifiers and fraud indicators
    alert_columns = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp', 'fraud_flag', 
                     'geo_switch_count', 'txn_frequency', 'error_code_count']
    alerts = alerts_df[alert_columns].to_dict('records')
    
    alerts_path = GOLD_DIR / "alerts.json"
    with open(alerts_path, 'w') as f:
        json.dump(alerts, f, default=str, indent=2)
    
    logger.info(f'Saved {len(alerts)} alerts to {alerts_path}')


if __name__ == "__main__":
    logger.info('Starting rules-based fraud detection...')
    try:
        df = load_gold_data()
        df = apply_rules(df)
        save_alerts(df)
        logger.info('Rules engine completed successfully.')
    except Exception as e:
        logger.error(f'Rules engine failed: {e}')
        raise