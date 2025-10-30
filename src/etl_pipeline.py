# etl_pipeline.py
# ETL pipeline to process bronze data into silver (cleaned) and gold (feature-engineered) layers.
# Implements medallion architecture: bronze (raw) -> silver (cleaned) -> gold (enriched).

import json
import os
import pandas as pd
from datetime import datetime
import logging
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np

# Import configuration and validation
from config import get_config, setup_logging
from validation import DataValidator, DataQualityChecker
from exceptions import ETLError, DataValidationError, DataQualityError, FileNotFoundError
from spark_utils import is_spark_enabled, get_spark_session

# Load configuration
config = get_config()

# Setup logging
logger = setup_logging(config.logging, config.paths.logs_dir, 'etl_pipeline')

# Initialize validators
validator = DataValidator()
quality_checker = DataQualityChecker()

def load_bronze_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw JSON data from bronze layer into DataFrames with validation."""
    logger.info('Loading bronze data...')
    
    try:
        # Validate file existence
        txn_path = config.paths.bronze_dir / 'transactions.json'
        bug_path = config.paths.bronze_dir / 'bugs.json'
        
        validator.validate_file_exists(txn_path)
        validator.validate_file_exists(bug_path)
        
        # Load transactions from JSON
        with open(txn_path, 'r') as f:
            transactions = json.load(f)
        
        if not transactions:
            raise DataValidationError("Transactions file is empty")
        
        txns_df = pd.DataFrame(transactions)
        logger.info(f'Transactions loaded: {len(txns_df)} rows')
        
        # Load bug logs from JSON
        with open(bug_path, 'r') as f:
            bugs = json.load(f)
        
        if not bugs:
            logger.warning("Bug logs file is empty")
            bugs_df = pd.DataFrame()
        else:
            bugs_df = pd.DataFrame(bugs)
        
        logger.info(f'Bug logs loaded: {len(bugs_df)} rows')
        
        # Validate data structure
        expected_txn_columns = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp', 
                               'location', 'device_id', 'geo_switch_count', 'is_high_value', 
                               'repeated_device_usage', 'is_fraud']
        
        validator.validate_dataframe_schema(txns_df, expected_txn_columns, allow_partial_match=True)
        
        if not bugs_df.empty:
            expected_bug_columns = ['txn_id', 'timestamp', 'error_code', 'error_type', 'details']
            validator.validate_dataframe_schema(bugs_df, expected_bug_columns, allow_partial_match=True)
        
        logger.info(f'Successfully loaded {len(txns_df)} transactions and {len(bugs_df)} bug logs.')
        return txns_df, bugs_df
        
    except Exception as e:
        logger.error(f"Error loading bronze data: {e}")
        raise ETLError(f"Failed to load bronze data: {e}")


# ==========================
# Spark-based ETL (optional)
# ==========================
def load_bronze_data_spark(spark):
    """Load bronze data using Spark DataFrames."""
    logger.info("[Spark] Loading bronze data...")
    txn_path = str(config.paths.bronze_dir / 'transactions.json')
    bug_path = str(config.paths.bronze_dir / 'bugs.json')

    txns_df = spark.read.json(txn_path)
    try:
        bugs_df = spark.read.json(bug_path)
    except Exception:
        logger.warning("[Spark] No bugs.json found or empty; using empty DataFrame")
        bugs_df = spark.createDataFrame([], schema=None)

    logger.info(f"[Spark] Transactions loaded: {txns_df.count()} rows")
    if bugs_df.rdd.isEmpty():
        logger.info("[Spark] Bug logs loaded: 0 rows")
    else:
        logger.info(f"[Spark] Bug logs loaded: {bugs_df.count()} rows")

    return txns_df, bugs_df


def clean_to_silver_spark(txns_df, bugs_df):
    """Clean to silver using Spark."""
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    logger.info("[Spark] Cleaning data to silver layer...")

    df = txns_df
    # Drop rows with nulls in critical columns
    critical_cols = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp']
    before = df.count()
    df = df.dropna(subset=critical_cols)
    after = df.count()
    if after < before:
        logger.warning(f"[Spark] Removed {before - after} transactions with missing critical data")

    # Cast and fix types
    df = (
        df.withColumn('timestamp', F.to_timestamp('timestamp'))
          .withColumn('amount', F.col('amount').cast('double'))
          .withColumn('geo_switch_count', F.col('geo_switch_count').cast('int'))
    )

    # Remove invalid amounts
    df = df.filter((F.col('amount').isNotNull()) & (F.col('amount') > 0))

    # Bugs cleaning
    clean_bugs = bugs_df
    if not clean_bugs.rdd.isEmpty():
        clean_bugs = (
            clean_bugs.dropna(subset=['txn_id', 'timestamp', 'error_code'])
                      .withColumn('timestamp', F.to_timestamp('timestamp'))
                      .withColumn('error_code', F.col('error_code').cast('int'))
        )

    # Save to silver
    txns_path = str(config.paths.silver_dir / 'transactions.parquet')
    df.write.mode('overwrite').parquet(txns_path)
    logger.info(f"[Spark] Saved cleaned transactions to {txns_path}")

    if not clean_bugs.rdd.isEmpty():
        bugs_path = str(config.paths.silver_dir / 'bugs.parquet')
        clean_bugs.write.mode('overwrite').parquet(bugs_path)
        logger.info(f"[Spark] Saved cleaned bugs to {bugs_path}")

    return df, clean_bugs


def enrich_to_gold_spark(txns_df, bugs_df):
    """Feature engineering to gold using Spark."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    logger.info("[Spark] Enriching data to gold layer...")
    df = txns_df

    # txn_frequency per from_user
    freq = df.groupBy('from_user').agg(F.count('*').alias('txn_frequency'))
    enriched = df.join(freq, on='from_user', how='left')

    # error_code_count per txn_id
    if not bugs_df.rdd.isEmpty():
        err = bugs_df.groupBy('txn_id').agg(F.count('*').alias('error_code_count'))
        enriched = enriched.join(err, on='txn_id', how='left')
    else:
        enriched = enriched.withColumn('error_code_count', F.lit(0))

    # temporal features
    enriched = (
        enriched.withColumn('hour', F.hour('timestamp'))
                .withColumn('day_of_week', F.dayofweek('timestamp') - 1)  # 0=Mon .. 6=Sun
                .withColumn('is_weekend', F.col('day_of_week').isin([5, 6]))
    )

    # velocity feature
    w = Window.partitionBy('from_user').orderBy('timestamp')
    enriched = (
        enriched.withColumn('prev_ts', F.lag('timestamp').over(w))
                .withColumn('time_since_last_txn', F.coalesce(F.col('timestamp').cast('long') - F.col('prev_ts').cast('long'), F.lit(0)))
                .drop('prev_ts')
    )

    # amount-based features
    enriched = enriched.withColumn('amount_log', F.log1p('amount'))
    avg_amount = F.avg('amount').over(Window.partitionBy('from_user'))
    enriched = enriched.withColumn('amount_deviation', F.col('amount') / avg_amount)
    enriched = enriched.fillna({'amount_deviation': 1.0})

    # location frequency
    loc_freq = enriched.groupBy('location').agg(F.count('*').alias('location_frequency'))
    enriched = enriched.join(loc_freq, on='location', how='left')

    # suspicious hours flag based on config
    suspicious_hours = set(config.rules.suspicious_hours)
    enriched = enriched.withColumn('is_suspicious_hour', F.col('hour').isin(list(suspicious_hours)))

    # Save gold parquet
    gold_path = str(config.paths.gold_dir / 'gold_transactions.parquet')
    enriched.write.mode('overwrite').parquet(gold_path)
    logger.info(f"[Spark] Saved feature-engineered data to {gold_path}")

    return enriched


def clean_to_silver(txns_df: pd.DataFrame, bugs_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean data: handle nulls, fix schemas, ensure data quality, save as Parquet to silver layer."""
    logger.info('Cleaning data to silver layer...')
    
    try:
        # Create copies to avoid modifying original data
        clean_txns = txns_df.copy()
        clean_bugs = bugs_df.copy() if not bugs_df.empty else pd.DataFrame()
        
        # Data quality check before cleaning
        quality_rules = {
            'max_missing_percent': 10,  # Allow up to 10% missing for cleaning
            'max_duplicates': 5,
            'max_outlier_percent': 0.2
        }
        
        txn_quality = quality_checker.check_data_quality(clean_txns, quality_rules)
        logger.info(f"Initial transaction data quality score: {txn_quality['quality_score']:.2f}")
        
        # Remove rows with null values in critical columns
        critical_columns = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp']
        before_count = len(clean_txns)
        clean_txns = clean_txns.dropna(subset=critical_columns)
        after_count = len(clean_txns)
        
        if before_count > after_count:
            logger.warning(f"Removed {before_count - after_count} transactions with missing critical data")
        
        if not clean_bugs.empty:
            critical_bug_columns = ['txn_id', 'timestamp', 'error_code']
            before_bug_count = len(clean_bugs)
            clean_bugs = clean_bugs.dropna(subset=critical_bug_columns)
            after_bug_count = len(clean_bugs)
            
            if before_bug_count > after_bug_count:
                logger.warning(f"Removed {before_bug_count - after_bug_count} bug logs with missing critical data")
        
        # Standardize timestamps to datetime for time-based analysis
        try:
            clean_txns['timestamp'] = pd.to_datetime(clean_txns['timestamp'])
            if not clean_bugs.empty:
                clean_bugs['timestamp'] = pd.to_datetime(clean_bugs['timestamp'])
        except Exception as e:
            raise DataValidationError(f"Invalid timestamp format: {e}")
        
        # Ensure correct data types for numeric fields
        try:
            clean_txns['amount'] = pd.to_numeric(clean_txns['amount'], errors='coerce')
            clean_txns['geo_switch_count'] = pd.to_numeric(clean_txns['geo_switch_count'], errors='coerce')
            
            if not clean_bugs.empty:
                clean_bugs['error_code'] = pd.to_numeric(clean_bugs['error_code'], errors='coerce')
        except Exception as e:
            raise DataValidationError(f"Data type conversion failed: {e}")
        
        # Remove transactions with invalid amounts
        invalid_amounts = clean_txns['amount'].isna() | (clean_txns['amount'] <= 0)
        if invalid_amounts.any():
            invalid_count = invalid_amounts.sum()
            logger.warning(f"Removing {invalid_count} transactions with invalid amounts")
            clean_txns = clean_txns[~invalid_amounts]
        
        # Data quality check after cleaning
        final_txn_quality = quality_checker.check_data_quality(clean_txns, quality_rules)
        logger.info(f"Final transaction data quality score: {final_txn_quality['quality_score']:.2f}")
        
        if final_txn_quality['quality_score'] < 70:
            logger.warning(f"Data quality score is low: {final_txn_quality['quality_score']:.2f}")
        
        # Save cleaned datasets to silver layer as efficient Parquet format
        txns_path = config.paths.silver_dir / 'transactions.parquet'
        clean_txns.to_parquet(txns_path, index=False)
        logger.info(f'Saved cleaned transactions to {txns_path}')
        
        if not clean_bugs.empty:
            bugs_path = config.paths.silver_dir / 'bugs.parquet'
            clean_bugs.to_parquet(bugs_path, index=False)
            logger.info(f'Saved cleaned bugs to {bugs_path}')
        
        logger.info(f'Silver layer created with {len(clean_txns)} transactions and {len(clean_bugs)} bugs')
        return clean_txns, clean_bugs
        
    except Exception as e:
        logger.error(f"Error cleaning data to silver: {e}")
        raise ETLError(f"Failed to clean data: {e}")

def enrich_to_gold(txns_df: pd.DataFrame, bugs_df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: merge data, add derived features like txn frequency and error counts, save to gold layer for ML readiness."""
    logger.info('Enriching data to gold layer...')
    
    try:
        # Create copy to avoid modifying original data
        enriched_df = txns_df.copy()
        
        # Feature engineering: Calculate transaction frequency per user for fraud pattern detection
        logger.info('Calculating user transaction frequencies...')
        txn_freq = txns_df.groupby('from_user').size().reset_index(name='txn_frequency')
        enriched_df = enriched_df.merge(txn_freq, on='from_user', how='left')
        
        # Feature engineering: Count errors/bugs per transaction to flag suspicious activity
        if not bugs_df.empty:
            logger.info('Calculating error counts per transaction...')
            error_counts = bugs_df.groupby('txn_id').size().reset_index(name='error_code_count')
            enriched_df = enriched_df.merge(error_counts, on='txn_id', how='left')
        else:
            enriched_df['error_code_count'] = 0
        
        # Fill null error counts with 0
        enriched_df['error_code_count'] = enriched_df['error_code_count'].fillna(0)
        
        # Extract hour from timestamp for time-based fraud analysis (e.g., unusual hours)
        enriched_df['hour'] = enriched_df['timestamp'].dt.hour
        enriched_df['day_of_week'] = enriched_df['timestamp'].dt.dayofweek
        enriched_df['is_weekend'] = enriched_df['day_of_week'].isin([5, 6])
        
        # Add velocity features
        logger.info('Calculating velocity features...')
        enriched_df = enriched_df.sort_values(['from_user', 'timestamp'])
        enriched_df['time_since_last_txn'] = enriched_df.groupby('from_user')['timestamp'].diff().dt.total_seconds()
        enriched_df['time_since_last_txn'] = enriched_df['time_since_last_txn'].fillna(0)
        
        # Add amount-based features
        enriched_df['amount_log'] = np.log1p(enriched_df['amount'])
        user_avg_amount = enriched_df.groupby('from_user')['amount'].transform('mean')
        enriched_df['amount_deviation'] = enriched_df['amount'] / user_avg_amount
        enriched_df['amount_deviation'] = enriched_df['amount_deviation'].fillna(1.0)
        
        # Add location-based features
        location_counts = enriched_df.groupby('location').size()
        enriched_df['location_frequency'] = enriched_df['location'].map(location_counts)
        
        # Check for suspicious hours (very early morning or very late night)
        suspicious_hours = set(config.rules.suspicious_hours)
        enriched_df['is_suspicious_hour'] = enriched_df['hour'].isin(suspicious_hours)
        
        # Apply enhanced ML anomaly detection using Isolation Forest
        logger.info('Applying enhanced Isolation Forest for anomaly detection...')
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        
        # Select and prepare features for ML model
        feature_cols = [
            'amount', 'txn_frequency', 'geo_switch_count', 'error_code_count',
            'hour', 'day_of_week', 'time_since_last_txn', 'amount_log',
            'amount_deviation', 'location_frequency'
        ]
        
        # Fill any remaining null values
        feature_data = enriched_df[feature_cols].fillna(0)
        
        # Scale features for better model performance
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(feature_data)
        
        # Train Isolation Forest model
        model = IsolationForest(
            contamination=config.ml.isolation_forest_contamination,
            random_state=config.ml.isolation_forest_random_state,
            n_estimators=config.ml.isolation_forest_n_estimators
        )
        
        anomaly_scores = model.fit_predict(scaled_features)
        decision_scores = model.decision_function(scaled_features)
        
        enriched_df['anomaly_score'] = anomaly_scores
        enriched_df['anomaly_decision_score'] = decision_scores
        enriched_df['anomaly'] = anomaly_scores == -1
        
        anomaly_count = enriched_df['anomaly'].sum()
        logger.info(f'Detected {anomaly_count} anomalies in gold layer')
        
        # Validate final feature data
        final_quality = quality_checker.check_data_quality(enriched_df, {
            'max_missing_percent': 2,
            'max_duplicates': 0,
            'max_outlier_percent': 0.15
        })
        
        logger.info(f"Final gold layer quality score: {final_quality['quality_score']:.2f}")
        
        if final_quality['issues']:
            logger.warning(f"Gold layer quality issues: {final_quality['issues']}")
        
        # Save enriched dataset with ML predictions to gold layer
        gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
        enriched_df.to_parquet(gold_path, index=False)
        
        logger.info(f'Saved feature-engineered data with ML predictions to {gold_path}')
        logger.info(f'Gold data shape: {enriched_df.shape}')
        
        return enriched_df
        
    except Exception as e:
        logger.error(f"Error enriching data to gold: {e}")
        raise ETLError(f"Failed to enrich data: {e}")


def main():
    """Execute full ETL pipeline with comprehensive error handling."""
    logger.info('Starting ETL pipeline...')
    
    try:
        if is_spark_enabled():
            spark = get_spark_session()
            # Spark path
            s_txns, s_bugs = load_bronze_data_spark(spark)
            s_clean_txns, s_clean_bugs = clean_to_silver_spark(s_txns, s_bugs)
            s_gold = enrich_to_gold_spark(s_clean_txns, s_clean_bugs)
            gold_count = s_gold.count()
            anomalies_detected = 0  # ML scoring happens later in ML pipeline
            # For summary compatibility, collect minimal pandas snapshot size only
            gold_df = pd.DataFrame({'_rows': [gold_count]})
        else:
            # Pandas path
            txns_df, bugs_df = load_bronze_data()
            clean_txns, clean_bugs = clean_to_silver(txns_df, bugs_df)
            gold_df = enrich_to_gold(clean_txns, clean_bugs)
            gold_count = len(gold_df)
            anomalies_detected = int(gold_df.get('anomaly', pd.Series(dtype=bool)).sum()) if 'anomaly' in gold_df.columns else 0
        
        # Generate pipeline summary
        summary = {
            'pipeline_status': 'SUCCESS',
            'bronze_transactions': int(s_txns.count()) if is_spark_enabled() else len(txns_df),
            'bronze_bugs': int(0 if is_spark_enabled() and s_bugs.rdd.isEmpty() else (s_bugs.count() if is_spark_enabled() else len(bugs_df))),
            'silver_transactions': int(s_clean_txns.count()) if is_spark_enabled() else len(clean_txns),
            'silver_bugs': int(0 if is_spark_enabled() and s_clean_bugs.rdd.isEmpty() else (s_clean_bugs.count() if is_spark_enabled() else len(clean_bugs))),
            'gold_transactions': int(gold_count),
            'anomalies_detected': int(anomalies_detected),
            'processing_time': datetime.now().isoformat()
        }
        
        # Save pipeline summary
        summary_path = config.paths.gold_dir / 'pipeline_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info('ETL pipeline completed successfully.')
        logger.info(f"Pipeline summary: {summary}")
        
        # Stop Spark if started
        try:
            if is_spark_enabled():
                spark.stop()
        except Exception:
            pass

        return gold_df
        
    except Exception as e:
        logger.error(f'ETL pipeline failed: {e}')
        
        # Save error summary
        error_summary = {
            'pipeline_status': 'FAILED',
            'error_message': str(e),
            'error_time': datetime.now().isoformat()
        }
        
        try:
            error_path = config.paths.gold_dir / 'pipeline_error.json'
            with open(error_path, 'w') as f:
                json.dump(error_summary, f, indent=2)
        except:
            pass  # Don't fail on error logging
        
        raise ETLError(f"ETL pipeline failed: {e}")


if __name__ == '__main__':
    main()