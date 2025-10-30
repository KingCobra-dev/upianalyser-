"""
Enhanced end-to-end test for BigUPI AuditLens.
Tests the complete pipeline from data generation to analysis with comprehensive validation.
"""

import pandas as pd
import json
import os
from pathlib import Path
import logging
import pytest
from datetime import datetime
from typing import Dict, Any, List
import numpy as np

# Import project modules
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import get_config, setup_logging
from validation import DataValidator, DataQualityChecker
from exceptions import ETLError, DataValidationError

# Setup configuration and logging
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'end_to_end_test')

# Initialize validators
validator = DataValidator()
quality_checker = DataQualityChecker()


class EndToEndTester:
    """Comprehensive end-to-end testing for the UPI analyzer pipeline."""
    
    def __init__(self):
        self.bronze_dir = config.paths.bronze_dir
        self.silver_dir = config.paths.silver_dir
        self.gold_dir = config.paths.gold_dir
        self.test_results = {}
    
    def test_bronze_layer(self) -> Dict[str, Any]:
        """Test bronze layer data with enhanced validation."""
        logger.info('Testing bronze layer with enhanced validation...')
        
        results = {
            'status': 'PASS',
            'transactions_count': 0,
            'bugs_count': 0,
            'data_quality_score': 0.0,
            'validation_errors': [],
            'business_rule_violations': []
        }
        
        try:
            # Validate file existence
            transactions_path = self.bronze_dir / 'transactions.json'
            bugs_path = self.bronze_dir / 'bugs.json'
            
            validator.validate_file_exists(transactions_path)
            validator.validate_file_exists(bugs_path)
            
            # Load and validate transaction data
            with open(transactions_path, 'r') as f:
                transactions = json.load(f)
            
            results['transactions_count'] = len(transactions)
            
            # Validate transaction schema
            try:
                validated_transactions = validator.validate_transaction_data(transactions)
                logger.info(f'All {len(validated_transactions)} transactions passed schema validation')
            except DataValidationError as e:
                results['validation_errors'].append(f"Transaction validation: {e}")
                results['status'] = 'FAIL'
            
            # Load and validate bug data
            with open(bugs_path, 'r') as f:
                bugs = json.load(f)
            
            results['bugs_count'] = len(bugs)
            
            if bugs:
                try:
                    validated_bugs = validator.validate_bug_log_data(bugs)
                    logger.info(f'All {len(validated_bugs)} bug logs passed schema validation')
                except DataValidationError as e:
                    results['validation_errors'].append(f"Bug log validation: {e}")
                    results['status'] = 'FAIL'
            
            # Data quality assessment
            txn_df = pd.DataFrame(transactions)
            quality_rules = {
                'max_missing_percent': 5,
                'max_duplicates': 1,
                'max_outlier_percent': 0.2
            }
            
            quality_report = quality_checker.check_data_quality(txn_df, quality_rules)
            results['data_quality_score'] = quality_report['quality_score']
            
            if quality_report['issues']:
                results['validation_errors'].extend(quality_report['issues'])
            
            # Business rule validation
            business_issues = quality_checker.validate_business_rules(txn_df)
            if business_issues:
                results['business_rule_violations'] = business_issues
                logger.warning(f"Business rule violations found: {business_issues}")
            
            # Expected data volume checks
            expected_min_transactions = config.data.num_transactions * 0.9  # Allow 10% variance
            expected_max_transactions = config.data.num_transactions * 1.1
            
            if not (expected_min_transactions <= len(transactions) <= expected_max_transactions):
                results['validation_errors'].append(
                    f"Transaction count {len(transactions)} outside expected range "
                    f"[{expected_min_transactions:.0f}, {expected_max_transactions:.0f}]"
                )
                results['status'] = 'FAIL'
            
            logger.info(f'Bronze layer validation: {results["status"]}')
            
        except Exception as e:
            logger.error(f'Bronze layer test failed: {e}')
            results['status'] = 'FAIL'
            results['validation_errors'].append(str(e))
        
        return results
    
    def test_silver_layer(self) -> Dict[str, Any]:
        """Test silver layer data with quality checks."""
        logger.info('Testing silver layer with quality checks...')
        
        results = {
            'status': 'PASS',
            'transactions_count': 0,
            'bugs_count': 0,
            'schema_validation': 'PASS',
            'errors': []
        }
        
        try:
            # Validate file existence
            transactions_path = self.silver_dir / 'transactions.parquet'
            bugs_path = self.silver_dir / 'bugs.parquet'
            
            validator.validate_file_exists(transactions_path)
            
            # Load silver data
            transactions_df = pd.read_parquet(transactions_path)
            results['transactions_count'] = len(transactions_df)
            
            if bugs_path.exists():
                bugs_df = pd.read_parquet(bugs_path)
                results['bugs_count'] = len(bugs_df)
            else:
                bugs_df = pd.DataFrame()
                results['bugs_count'] = 0
            
            # Schema validation
            expected_txn_columns = [
                'txn_id', 'amount', 'from_user', 'to_user', 'timestamp',
                'location', 'device_id', 'geo_switch_count', 'is_high_value',
                'repeated_device_usage', 'is_fraud'
            ]
            
            try:
                validator.validate_dataframe_schema(transactions_df, expected_txn_columns, allow_partial_match=True)
            except Exception as e:
                results['schema_validation'] = 'FAIL'
                results['errors'].append(f"Schema validation failed: {e}")
                results['status'] = 'FAIL'
            
            # Check for invalid amounts
            if (transactions_df['amount'] <= 0).any():
                results['errors'].append("Invalid amounts (<=0) found in silver data")
                results['status'] = 'FAIL'
            
            logger.info(f'Silver layer validation: {results["status"]}')
            
        except Exception as e:
            logger.error(f'Silver layer test failed: {e}')
            results['status'] = 'FAIL'
            results['errors'].append(str(e))
        
        return results
    
    def test_gold_layer(self) -> Dict[str, Any]:
        """Test gold layer data with feature validation."""
        logger.info('Testing gold layer with feature validation...')
        
        results = {
            'status': 'PASS',
            'transactions_count': 0,
            'feature_count': 0,
            'ml_features_valid': True,
            'anomaly_detection_working': False,
            'errors': []
        }
        
        try:
            # Validate file existence
            gold_path = self.gold_dir / 'gold_transactions.parquet'
            validator.validate_file_exists(gold_path)
            
            # Load gold data
            gold_df = pd.read_parquet(gold_path)
            results['transactions_count'] = len(gold_df)
            results['feature_count'] = len(gold_df.columns)
            
            # Check for required ML features
            required_features = [
                'amount', 'txn_frequency', 'geo_switch_count', 'error_code_count',
                'hour', 'anomaly_score', 'anomaly'
            ]
            
            missing_features = [f for f in required_features if f not in gold_df.columns]
            if missing_features:
                results['ml_features_valid'] = False
                results['errors'].append(f"Missing required features: {missing_features}")
                results['status'] = 'FAIL'
            
            # Check anomaly detection results
            if 'anomaly' in gold_df.columns and 'anomaly_score' in gold_df.columns:
                anomaly_count = gold_df['anomaly'].sum()
                if anomaly_count > 0:
                    results['anomaly_detection_working'] = True
                    logger.info(f'Detected {anomaly_count} anomalies')
                else:
                    results['errors'].append("No anomalies detected - possible model issue")
            
            logger.info(f'Gold layer validation: {results["status"]}')
            
        except Exception as e:
            logger.error(f'Gold layer test failed: {e}')
            results['status'] = 'FAIL'
            results['errors'].append(str(e))
        
        return results
    
    def test_alerts(self) -> Dict[str, Any]:
        """Test alert generation and validation."""
        logger.info('Testing alert generation and validation...')
        
        results = {
            'status': 'PASS',
            'rules_alerts_count': 0,
            'ml_alerts_count': 0,
            'errors': []
        }
        
        try:
            # Check rules-based alerts
            rules_alerts_path = self.gold_dir / 'alerts.json'
            if rules_alerts_path.exists():
                with open(rules_alerts_path, 'r') as f:
                    rules_alerts = json.load(f)
                results['rules_alerts_count'] = len(rules_alerts)
            
            # Check ML-based alerts
            ml_alerts_path = self.gold_dir / 'ml_alerts.json'
            if ml_alerts_path.exists():
                with open(ml_alerts_path, 'r') as f:
                    ml_alerts = json.load(f)
                results['ml_alerts_count'] = len(ml_alerts)
            
            # Alert volume validation
            total_alerts = results['rules_alerts_count'] + results['ml_alerts_count']
            if total_alerts == 0:
                results['errors'].append("No alerts generated - possible system issue")
                results['status'] = 'FAIL'
            
            logger.info(f'Alert validation: {results["status"]}')
            
        except Exception as e:
            logger.error(f'Alert test failed: {e}')
            results['status'] = 'FAIL'
            results['errors'].append(str(e))
        
        return results
    
    def run_full_test_suite(self) -> Dict[str, Any]:
        """Run the complete end-to-end test suite."""
        logger.info('Starting comprehensive end-to-end test suite...')
        
        start_time = datetime.now()
        
        # Run all tests
        self.test_results['bronze'] = self.test_bronze_layer()
        self.test_results['silver'] = self.test_silver_layer()
        self.test_results['gold'] = self.test_gold_layer()
        self.test_results['alerts'] = self.test_alerts()
        
        end_time = datetime.now()
        
        # Calculate overall status
        all_passed = all(
            result['status'] == 'PASS' 
            for result in self.test_results.values()
        )
        
        # Generate comprehensive report
        report = {
            'overall_status': 'PASS' if all_passed else 'FAIL',
            'test_duration_seconds': (end_time - start_time).total_seconds(),
            'timestamp': end_time.isoformat(),
            'layer_results': self.test_results,
            'summary': {
                'total_tests': len(self.test_results),
                'passed_tests': sum(1 for r in self.test_results.values() if r['status'] == 'PASS'),
                'failed_tests': sum(1 for r in self.test_results.values() if r['status'] == 'FAIL'),
                'total_errors': sum(len(r.get('errors', [])) + len(r.get('validation_errors', [])) 
                                  for r in self.test_results.values())
            }
        }
        
        # Save test report
        try:
            report_path = self.gold_dir / 'test_report.json'
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save test report: {e}")
        
        logger.info(f'End-to-end test completed: {report["overall_status"]}')
        logger.info(f'Test summary: {report["summary"]}')
        
        return report


# Standalone test functions for pytest compatibility
def test_bronze_layer():
    """Standalone test for bronze layer (for pytest compatibility)."""
    tester = EndToEndTester()
    result = tester.test_bronze_layer()
    assert result['status'] == 'PASS', f"Bronze layer test failed: {result.get('validation_errors', [])}"


def test_silver_layer():
    """Standalone test for silver layer (for pytest compatibility)."""
    tester = EndToEndTester()
    result = tester.test_silver_layer()
    assert result['status'] == 'PASS', f"Silver layer test failed: {result.get('errors', [])}"


def test_gold_layer():
    """Standalone test for gold layer (for pytest compatibility)."""
    tester = EndToEndTester()
    result = tester.test_gold_layer()
    assert result['status'] == 'PASS', f"Gold layer test failed: {result.get('errors', [])}"


def test_alerts():
    """Standalone test for alerts (for pytest compatibility)."""
    tester = EndToEndTester()
    result = tester.test_alerts()
    assert result['status'] == 'PASS', f"Alerts test failed: {result.get('errors', [])}"


if __name__ == '__main__':
    try:
        tester = EndToEndTester()
        report = tester.run_full_test_suite()
        
        if report['overall_status'] == 'PASS':
            logger.info('All end-to-end tests passed!')
            exit(0)
        else:
            logger.error('Some end-to-end tests failed!')
            logger.error(f"Failed tests: {report['summary']['failed_tests']}")
            exit(1)
            
    except Exception as e:
        logger.error(f'End-to-end test suite failed: {e}')
        exit(1)