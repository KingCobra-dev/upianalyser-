# simulate_data.py
# Generates synthetic UPI-like transaction data and bug logs for fraud detection analysis.

import json
import os
import random
from datetime import datetime, timedelta
from faker import Faker
import logging
from typing import Dict, List, Any
from pathlib import Path

# Import configuration and validation
from config import get_config, setup_logging
from validation import DataValidator
from exceptions import DataValidationError, ETLError

fake = Faker()

# Load configuration
config = get_config()

# Setup logging
logger = setup_logging(config.logging, config.paths.logs_dir, 'simulate_data')

# Initialize validator
validator = DataValidator()

# Generate synthetic transaction with fraud indicators
# For fraud cases, amounts are higher, locations are international, and patterns like geo-switching are introduced
def generate_transaction(is_fraud: bool = False) -> Dict[str, Any]:
    """Generate a synthetic UPI transaction with fraud patterns."""
    try:
        txn_id = fake.uuid4()  # Unique transaction ID
        
        # Amount based on fraud status and configuration
        if is_fraud:
            amount = random.uniform(config.data.min_amount, config.data.max_amount_fraud)
        else:
            amount = random.uniform(config.data.min_amount, config.data.max_amount_normal)
        
        from_user = fake.name()  # Sender's name
        to_user = fake.name()  # Receiver's name
        timestamp = fake.date_time_between(start_date='-1y', end_date='now')  # Transaction time within last year
        
        # Locations: Domestic for normal, international for fraud to simulate geo-switching
        if is_fraud:
            location = random.choice(config.data.international_locations)
        else:
            location = random.choice(config.data.domestic_locations)
        
        device_id = fake.uuid4()  # Device used for transaction
        
        # Fraud-specific patterns: geo switches, high value, repeated device
        geo_switch = random.choice([0, 1, 2]) if is_fraud else 0  # Number of location switches
        high_value = amount > config.data.high_value_threshold  # Flag for high-value transactions
        repeated_device = random.choice([True, False]) if is_fraud else False  # Suspicious if same device used repeatedly
        
        transaction = {
            'txn_id': txn_id,
            'amount': round(amount, 2),
            'from_user': from_user,
            'to_user': to_user,
            'timestamp': timestamp.isoformat(),
            'location': location,
            'device_id': device_id,
            'geo_switch_count': geo_switch,
            'is_high_value': high_value,
            'repeated_device_usage': repeated_device,
            'is_fraud': is_fraud
        }
        
        return transaction
        
    except Exception as e:
        logger.error(f"Error generating transaction: {e}")
        raise DataValidationError(f"Failed to generate transaction: {e}")


# Generate bug logs tied to specific transactions
# Error types vary: more severe for fraud cases like geo verification or device mismatch
def generate_bug_log(txn_id: str, error_type: str = 'transaction_failed') -> Dict[str, Any]:
    """Generate a bug log entry for a transaction."""
    try:
        return {
            'txn_id': txn_id,  # Links to the transaction
            'timestamp': datetime.now().isoformat(),  # Time of bug occurrence
            'error_code': random.randint(100, 999),  # Random error code
            'error_type': error_type,  # Type of error (e.g., transaction_failed, geo_verification_error)
            'details': fake.sentence()  # Descriptive error details
        }
    except Exception as e:
        logger.error(f"Error generating bug log: {e}")
        raise DataValidationError(f"Failed to generate bug log: {e}")


def save_data_safely(data: List[Dict[str, Any]], file_path: Path, data_type: str) -> None:
    """Safely save data to JSON file with validation."""
    try:
        # Validate data before saving
        if data_type == 'transactions':
            validated_data = validator.validate_transaction_data(data)
        elif data_type == 'bugs':
            validated_data = validator.validate_bug_log_data(data)
        else:
            validated_data = data
        
        # Ensure directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to file
        with open(file_path, 'w') as f:
            json.dump(validated_data, f, indent=2)
        
        logger.info(f"Successfully saved {len(validated_data)} {data_type} to {file_path}")
        
    except Exception as e:
        logger.error(f"Error saving {data_type} to {file_path}: {e}")
        raise ETLError(f"Failed to save {data_type}: {e}")

# Main function to generate and save synthetic data
def main():
    """Main function to generate synthetic UPI transaction data."""
    logger.info('Starting synthetic UPI transaction data generation...')
    
    try:
        # Generate transactions with configured fraud rate
        transactions = []
        bug_logs = []
        fraud_count = 0
        
        for i in range(config.data.num_transactions):
            is_fraud = random.random() < config.data.fraud_rate
            if is_fraud:
                fraud_count += 1
            
            txn = generate_transaction(is_fraud)
            transactions.append(txn)
            
            # Generate bug logs based on fraud status and configuration
            bug_rate = config.data.bug_rate_fraud if is_fraud else config.data.bug_rate_normal
            if random.random() < bug_rate:
                error_types = config.data.fraud_error_types if is_fraud else config.data.normal_error_types
                bug = generate_bug_log(txn['txn_id'], random.choice(error_types))
                bug_logs.append(bug)
            
            if (i + 1) % 200 == 0:
                logger.info(f'Generated {i + 1} transactions so far...')
        
        logger.info(f'Generated {len(transactions)} total transactions, including {fraud_count} fraud cases and {len(bug_logs)} bug logs.')
        
        # Save transactions to JSON file in bronze layer
        txn_file = config.paths.bronze_dir / 'transactions.json'
        save_data_safely(transactions, txn_file, 'transactions')
        
        # Save bug logs to JSON file
        if bug_logs:
            bug_file = config.paths.bronze_dir / 'bugs.json'
            save_data_safely(bug_logs, bug_file, 'bugs')
        else:
            logger.warning('No bug logs generated.')
        
        # Generate data quality report
        import pandas as pd
        from validation import DataQualityChecker
        
        quality_checker = DataQualityChecker()
        quality_rules = {
            'max_missing_percent': 5,
            'max_duplicates': 0,
            'max_outlier_percent': 0.1
        }
        
        # Check transaction data quality
        txn_df = pd.DataFrame(transactions)
        quality_report = quality_checker.check_data_quality(txn_df, quality_rules)
        
        logger.info(f"Data quality score: {quality_report['quality_score']:.2f}/100")
        if quality_report['issues']:
            logger.warning(f"Quality issues found: {quality_report['issues']}")
        
        # Validate business rules
        business_issues = quality_checker.validate_business_rules(txn_df)
        if business_issues:
            logger.warning(f"Business rule violations: {business_issues}")
        
        logger.info('Synthetic data generation completed successfully.')
        
    except Exception as e:
        logger.error(f'Synthetic data generation failed: {e}')
        raise ETLError(f"Data generation failed: {e}")


if __name__ == '__main__':
    main()