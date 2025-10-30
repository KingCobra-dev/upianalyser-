"""
Comprehensive test suite for BigUPI AuditLens.
Unit tests for all major components with mocking and data validation.
"""

import pytest
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil
from typing import Dict, Any, List

# Import modules to test
from src.config import AppConfig, get_config
from src.validation import DataValidator, DataQualityChecker, TransactionSchema, BugLogSchema
from src.exceptions import (
    DataValidationError, DataQualityError, ETLError, ModelError,
    InvalidTransactionError, InvalidAmountError
)


class TestConfig:
    """Test configuration management."""
    
    def test_config_loading(self):
        """Test configuration loading and validation."""
        config = get_config()
        
        assert config.environment is not None
        assert config.data.num_transactions > 0
        assert 0 <= config.data.fraud_rate <= 1
        assert config.data.min_amount > 0
        assert config.data.max_amount_normal > config.data.min_amount
        
    def test_config_validation(self):
        """Test configuration validation with invalid values."""
        # Test invalid fraud rate
        with patch.dict('os.environ', {'UPI_FRAUD_RATE': '1.5'}):
            with pytest.raises(ValueError):
                get_config()
        
        # Test invalid amount range
        with patch.dict('os.environ', {'UPI_MIN_AMOUNT': '100', 'UPI_MAX_AMOUNT_NORMAL': '50'}):
            with pytest.raises(ValueError):
                get_config()
    
    def test_directory_creation(self):
        """Test that configuration creates necessary directories."""
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict('os.environ', {'UPI_BASE_DIR': temp_dir}):
                config = get_config()
                
                assert config.paths.bronze_dir.exists()
                assert config.paths.silver_dir.exists()
                assert config.paths.gold_dir.exists()
                assert config.paths.logs_dir.exists()


class TestDataValidation:
    """Test data validation utilities."""
    
    @pytest.fixture
    def validator(self):
        return DataValidator()
    
    @pytest.fixture
    def sample_transaction(self):
        return {
            'txn_id': '123e4567-e89b-12d3-a456-426614174000',
            'amount': 1000.50,
            'from_user': 'John Doe',
            'to_user': 'Jane Smith',
            'timestamp': '2024-01-01T12:00:00',
            'location': 'Mumbai',
            'device_id': '987e6543-e21b-43c1-b123-426614174000',
            'geo_switch_count': 0,
            'is_high_value': False,
            'repeated_device_usage': False,
            'is_fraud': False
        }
    
    @pytest.fixture
    def sample_bug_log(self):
        return {
            'txn_id': '123e4567-e89b-12d3-a456-426614174000',
            'timestamp': '2024-01-01T12:00:00',
            'error_code': 500,
            'error_type': 'transaction_failed',
            'details': 'Network timeout occurred'
        }
    
    def test_valid_transaction_schema(self, sample_transaction):
        """Test valid transaction passes schema validation."""
        schema = TransactionSchema(**sample_transaction)
        assert schema.txn_id == sample_transaction['txn_id']
        assert schema.amount == sample_transaction['amount']
    
    def test_invalid_transaction_amount(self, sample_transaction):
        """Test invalid transaction amount fails validation."""
        sample_transaction['amount'] = -100
        with pytest.raises(ValueError):
            TransactionSchema(**sample_transaction)
        
        sample_transaction['amount'] = 20000000  # Too high
        with pytest.raises(ValueError):
            TransactionSchema(**sample_transaction)
    
    def test_invalid_transaction_timestamp(self, sample_transaction):
        """Test invalid timestamp fails validation."""
        sample_transaction['timestamp'] = 'invalid-timestamp'
        with pytest.raises(ValueError):
            TransactionSchema(**sample_transaction)
    
    def test_invalid_user_names(self, sample_transaction):
        """Test invalid user names fail validation."""
        sample_transaction['from_user'] = ''
        with pytest.raises(ValueError):
            TransactionSchema(**sample_transaction)
        
        sample_transaction['from_user'] = 'x' * 150  # Too long
        with pytest.raises(ValueError):
            TransactionSchema(**sample_transaction)
    
    def test_valid_bug_log_schema(self, sample_bug_log):
        """Test valid bug log passes schema validation."""
        schema = BugLogSchema(**sample_bug_log)
        assert schema.txn_id == sample_bug_log['txn_id']
        assert schema.error_code == sample_bug_log['error_code']
    
    def test_invalid_bug_log_error_type(self, sample_bug_log):
        """Test invalid error type fails validation."""
        sample_bug_log['error_type'] = 'invalid_error_type'
        with pytest.raises(ValueError):
            BugLogSchema(**sample_bug_log)
    
    def test_transaction_data_validation(self, validator, sample_transaction):
        """Test transaction data list validation."""
        transactions = [sample_transaction, sample_transaction.copy()]
        validated = validator.validate_transaction_data(transactions)
        assert len(validated) == 2
    
    def test_transaction_validation_with_errors(self, validator, sample_transaction):
        """Test transaction validation with some invalid data."""
        invalid_transaction = sample_transaction.copy()
        invalid_transaction['amount'] = -100
        
        transactions = [sample_transaction, invalid_transaction]
        with pytest.raises(DataValidationError):
            validator.validate_transaction_data(transactions)
    
    def test_file_validation(self, validator):
        """Test file existence validation."""
        with tempfile.NamedTemporaryFile() as temp_file:
            validator.validate_file_exists(Path(temp_file.name))
        
        with pytest.raises(FileNotFoundError):
            validator.validate_file_exists(Path('/nonexistent/file.txt'))
    
    def test_dataframe_schema_validation(self, validator):
        """Test DataFrame schema validation."""
        df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
        expected_columns = ['col1', 'col2']
        
        # Should not raise
        validator.validate_dataframe_schema(df, expected_columns)
        
        # Should raise for missing columns
        with pytest.raises(DataValidationError):
            validator.validate_dataframe_schema(df, ['col1', 'col2', 'col3'])


class TestDataQuality:
    """Test data quality checking utilities."""
    
    @pytest.fixture
    def quality_checker(self):
        return DataQualityChecker()
    
    @pytest.fixture
    def sample_dataframe(self):
        return pd.DataFrame({
            'amount': [100, 200, np.nan, 1000000, 150],  # Has missing and outlier
            'user': ['Alice', 'Bob', 'Charlie', 'Alice', 'Dave'],  # Has duplicate user
            'count': [1, 2, 3, 4, 5]
        })
    
    def test_quality_check_basic(self, quality_checker, sample_dataframe):
        """Test basic data quality check."""
        quality_rules = {
            'max_missing_percent': 30,
            'max_duplicates': 10,
            'max_outlier_percent': 30
        }
        
        report = quality_checker.check_data_quality(sample_dataframe, quality_rules)
        
        assert 'total_rows' in report
        assert 'total_columns' in report
        assert 'missing_values' in report
        assert 'quality_score' in report
        assert report['total_rows'] == 5
        assert report['total_columns'] == 3
        
        # Check missing values detection
        assert report['missing_values']['amount']['count'] == 1
        assert report['missing_values']['amount']['percentage'] == 20.0
    
    def test_outlier_detection_iqr(self, quality_checker):
        """Test outlier detection using IQR method."""
        # Create data with clear outliers
        series = pd.Series([1, 2, 3, 4, 5, 100])  # 100 is an outlier
        outliers = quality_checker._detect_outliers(series, method='iqr')
        
        assert len(outliers) > 0
        assert 100 in outliers.values
    
    def test_business_rules_validation(self, quality_checker):
        """Test business-specific validation rules."""
        df = pd.DataFrame({
            'amount': [100, -50, 15000000],  # Negative and too high
            'timestamp': [
                datetime.now(),
                datetime.now() + timedelta(days=1),  # Future timestamp
                datetime.now() - timedelta(days=1)
            ],
            'from_user': ['Alice', 'Bob', 'Charlie'],
            'to_user': ['Bob', 'Bob', 'Charlie']  # Self transaction
        })
        
        issues = quality_checker.validate_business_rules(df)
        
        assert len(issues) > 0
        assert any('non-positive amounts' in issue for issue in issues)
        assert any('unrealistic amounts' in issue for issue in issues)
        assert any('future timestamps' in issue for issue in issues)
    
    def test_quality_score_calculation(self, quality_checker):
        """Test quality score calculation."""
        # Perfect data should get high score
        perfect_df = pd.DataFrame({
            'amount': [100, 200, 300, 400, 500],
            'user': ['Alice', 'Bob', 'Charlie', 'Dave', 'Eve']
        })
        
        quality_rules = {
            'max_missing_percent': 5,
            'max_duplicates': 0,
            'max_outlier_percent': 0.1
        }
        
        report = quality_checker.check_data_quality(perfect_df, quality_rules)
        assert report['quality_score'] >= 90  # Should be high quality


class TestExceptions:
    """Test custom exception classes."""
    
    def test_base_exception(self):
        """Test base UPI exception."""
        from src.exceptions import UPIAnalyzerError
        
        details = {'error_code': 500, 'module': 'test'}
        exc = UPIAnalyzerError("Test error", details)
        
        assert exc.message == "Test error"
        assert exc.details == details
        assert str(exc) == "Test error. Details: {'error_code': 500, 'module': 'test'}"
    
    def test_validation_exceptions(self):
        """Test validation-specific exceptions."""
        exc = InvalidAmountError("Invalid amount")
        assert isinstance(exc, DataValidationError)
        
        exc = InvalidTransactionError("Invalid transaction")
        assert isinstance(exc, DataValidationError)


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create temporary workspace for testing."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    def test_data_generation_pipeline(self, temp_workspace):
        """Test the complete data generation pipeline."""
        # Mock configuration to use temp workspace
        with patch('src.simulate_data.config') as mock_config:
            mock_config.paths.bronze_dir = temp_workspace / 'bronze'
            mock_config.data.num_transactions = 10
            mock_config.data.fraud_rate = 0.2
            mock_config.data.bug_rate_fraud = 0.5
            mock_config.data.bug_rate_normal = 0.1
            mock_config.data.min_amount = 10.0
            mock_config.data.max_amount_normal = 1000.0
            mock_config.data.max_amount_fraud = 2000.0
            mock_config.data.high_value_threshold = 500.0
            mock_config.data.domestic_locations = ['Mumbai', 'Delhi']
            mock_config.data.international_locations = ['New York', 'London']
            mock_config.data.fraud_error_types = ['geo_verification_error']
            mock_config.data.normal_error_types = ['transaction_failed']
            
            # Import and run the data generation
            from src.simulate_data import generate_transaction, generate_bug_log
            
            # Test transaction generation
            normal_txn = generate_transaction(is_fraud=False)
            fraud_txn = generate_transaction(is_fraud=True)
            
            assert normal_txn['is_fraud'] is False
            assert fraud_txn['is_fraud'] is True
            assert fraud_txn['amount'] <= 2000.0
            assert normal_txn['amount'] <= 1000.0
            
            # Test bug log generation
            bug_log = generate_bug_log(normal_txn['txn_id'])
            assert bug_log['txn_id'] == normal_txn['txn_id']
            assert 100 <= bug_log['error_code'] <= 999
    
    def test_etl_pipeline_error_handling(self, temp_workspace):
        """Test ETL pipeline error handling."""
        from src.etl_pipeline import load_bronze_data
        
        # Test with missing files
        with patch('src.etl_pipeline.config') as mock_config:
            mock_config.paths.bronze_dir = temp_workspace / 'bronze'
            
            with pytest.raises(ETLError):
                load_bronze_data()


class TestMockData:
    """Test utilities for creating mock data."""
    
    @staticmethod
    def create_mock_transactions(count: int = 100, fraud_rate: float = 0.1) -> List[Dict[str, Any]]:
        """Create mock transaction data for testing."""
        transactions = []
        for i in range(count):
            is_fraud = np.random.random() < fraud_rate
            txn = {
                'txn_id': f'test-txn-{i:04d}-{"fraud" if is_fraud else "normal"}',
                'amount': np.random.uniform(10, 10000 if is_fraud else 5000),
                'from_user': f'User{i % 20}',  # 20 unique users
                'to_user': f'User{(i + 1) % 20}',
                'timestamp': (datetime.now() - timedelta(days=np.random.randint(0, 365))).isoformat(),
                'location': np.random.choice(['Mumbai', 'Delhi', 'Bangalore']),
                'device_id': f'device-{i % 10}',  # 10 unique devices
                'geo_switch_count': np.random.randint(0, 3) if is_fraud else 0,
                'is_high_value': np.random.choice([True, False]),
                'repeated_device_usage': is_fraud and np.random.choice([True, False]),
                'is_fraud': is_fraud
            }
            transactions.append(txn)
        
        return transactions
    
    @staticmethod
    def create_mock_bug_logs(transaction_ids: List[str], bug_rate: float = 0.2) -> List[Dict[str, Any]]:
        """Create mock bug logs for testing."""
        bug_logs = []
        for txn_id in transaction_ids:
            if np.random.random() < bug_rate:
                bug = {
                    'txn_id': txn_id,
                    'timestamp': datetime.now().isoformat(),
                    'error_code': np.random.randint(100, 999),
                    'error_type': np.random.choice(['transaction_failed', 'geo_verification_error']),
                    'details': f'Mock error for transaction {txn_id}'
                }
                bug_logs.append(bug)
        
        return bug_logs


# Pytest fixtures and configuration
@pytest.fixture(scope="session")
def test_config():
    """Session-wide test configuration."""
    return {
        'test_data_size': 100,
        'test_fraud_rate': 0.15,
        'test_bug_rate': 0.2
    }


@pytest.fixture
def mock_transactions():
    """Fixture for mock transaction data."""
    return TestMockData.create_mock_transactions(50, 0.1)


@pytest.fixture
def mock_bug_logs(mock_transactions):
    """Fixture for mock bug log data."""
    transaction_ids = [txn['txn_id'] for txn in mock_transactions]
    return TestMockData.create_mock_bug_logs(transaction_ids, 0.2)


# Performance tests
class TestPerformance:
    """Performance tests for critical components."""
    
    def test_data_validation_performance(self):
        """Test data validation performance with large datasets."""
        import time
        
        # Create large dataset
        large_transactions = TestMockData.create_mock_transactions(1000, 0.1)
        
        validator = DataValidator()
        
        start_time = time.time()
        validated = validator.validate_transaction_data(large_transactions)
        end_time = time.time()
        
        assert len(validated) == 1000
        assert end_time - start_time < 10  # Should complete within 10 seconds
    
    def test_quality_check_performance(self):
        """Test data quality check performance."""
        import time
        
        # Create large DataFrame
        large_df = pd.DataFrame({
            'amount': np.random.uniform(10, 10000, 5000),
            'user': [f'User{i}' for i in range(5000)],
            'timestamp': [datetime.now() - timedelta(days=i) for i in range(5000)]
        })
        
        quality_checker = DataQualityChecker()
        quality_rules = {
            'max_missing_percent': 5,
            'max_duplicates': 0,
            'max_outlier_percent': 0.1
        }
        
        start_time = time.time()
        report = quality_checker.check_data_quality(large_df, quality_rules)
        end_time = time.time()
        
        assert 'quality_score' in report
        assert end_time - start_time < 30  # Should complete within 30 seconds


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])