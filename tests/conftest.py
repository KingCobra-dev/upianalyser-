"""
Shared pytest fixtures and configuration for BigUPI AuditLens tests.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any
from unittest.mock import Mock, patch

# Import project modules
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture(scope="session")
def test_workspace():
    """Create a temporary workspace for testing."""
    temp_dir = tempfile.mkdtemp(prefix="upi_test_")
    workspace_path = Path(temp_dir)
    
    # Create directory structure
    (workspace_path / "data" / "bronze").mkdir(parents=True)
    (workspace_path / "data" / "silver").mkdir(parents=True)
    (workspace_path / "data" / "gold").mkdir(parents=True)
    (workspace_path / "models").mkdir(parents=True)
    (workspace_path / "logs").mkdir(parents=True)
    
    yield workspace_path
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_config(test_workspace):
    """Mock configuration for testing."""
    from config import AppConfig, PathConfig, DataConfig, MLConfig
    
    mock_config = Mock(spec=AppConfig)
    mock_config.paths = Mock(spec=PathConfig)
    mock_config.paths.base_dir = test_workspace
    mock_config.paths.bronze_dir = test_workspace / "data" / "bronze"
    mock_config.paths.silver_dir = test_workspace / "data" / "silver"
    mock_config.paths.gold_dir = test_workspace / "data" / "gold"
    mock_config.paths.models_dir = test_workspace / "models"
    mock_config.paths.logs_dir = test_workspace / "logs"
    
    mock_config.data = Mock(spec=DataConfig)
    mock_config.data.num_transactions = 100
    mock_config.data.fraud_rate = 0.1
    mock_config.data.bug_rate_fraud = 0.3
    mock_config.data.bug_rate_normal = 0.1
    mock_config.data.min_amount = 10.0
    mock_config.data.max_amount_normal = 5000.0
    mock_config.data.max_amount_fraud = 10000.0
    mock_config.data.high_value_threshold = 1000.0
    mock_config.data.domestic_locations = ['Mumbai', 'Delhi', 'Bangalore']
    mock_config.data.international_locations = ['New York', 'London', 'Tokyo']
    mock_config.data.fraud_error_types = ['geo_verification_error', 'device_mismatch']
    mock_config.data.normal_error_types = ['transaction_failed']
    
    mock_config.ml = Mock(spec=MLConfig)
    mock_config.ml.isolation_forest_contamination = 0.1
    mock_config.ml.isolation_forest_random_state = 42
    mock_config.ml.isolation_forest_n_estimators = 10  # Smaller for testing
    mock_config.ml.feature_columns = ['amount', 'txn_frequency', 'geo_switch_count', 'error_code_count']
    
    return mock_config


@pytest.fixture
def sample_transaction():
    """Valid sample transaction for testing."""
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
def sample_bug_log():
    """Valid sample bug log for testing."""
    return {
        'txn_id': '123e4567-e89b-12d3-a456-426614174000',
        'timestamp': '2024-01-01T12:00:00',
        'error_code': 500,
        'error_type': 'transaction_failed',
        'details': 'Network timeout occurred during transaction processing'
    }


@pytest.fixture
def mock_transactions():
    """Generate mock transaction data for testing."""
    np.random.seed(42)  # For reproducible tests
    
    transactions = []
    for i in range(50):
        is_fraud = np.random.random() < 0.2  # 20% fraud rate
        txn = {
            'txn_id': f'test-txn-{i:04d}',
            'amount': round(np.random.uniform(10, 5000 if not is_fraud else 10000), 2),
            'from_user': f'User{i % 10}',  # 10 unique users
            'to_user': f'User{(i + 1) % 10}',
            'timestamp': (datetime.now() - timedelta(days=np.random.randint(0, 365))).isoformat(),
            'location': np.random.choice(['Mumbai', 'Delhi', 'Bangalore']),
            'device_id': f'device-{i % 5}',  # 5 unique devices
            'geo_switch_count': np.random.randint(0, 3) if is_fraud else 0,
            'is_high_value': np.random.choice([True, False]),
            'repeated_device_usage': is_fraud and np.random.choice([True, False]),
            'is_fraud': is_fraud
        }
        transactions.append(txn)
    
    return transactions


@pytest.fixture
def mock_bug_logs(mock_transactions):
    """Generate mock bug log data for testing."""
    np.random.seed(42)  # For reproducible tests
    
    bug_logs = []
    for txn in mock_transactions:
        if np.random.random() < 0.3:  # 30% chance of bug log
            bug = {
                'txn_id': txn['txn_id'],
                'timestamp': datetime.now().isoformat(),
                'error_code': np.random.randint(100, 999),
                'error_type': np.random.choice(['transaction_failed', 'geo_verification_error']),
                'details': f'Mock error for transaction {txn["txn_id"]}'
            }
            bug_logs.append(bug)
    
    return bug_logs


@pytest.fixture
def mock_transactions_df(mock_transactions):
    """Convert mock transactions to DataFrame."""
    df = pd.DataFrame(mock_transactions)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


@pytest.fixture
def mock_bug_logs_df(mock_bug_logs):
    """Convert mock bug logs to DataFrame."""
    if not mock_bug_logs:
        return pd.DataFrame()
    
    df = pd.DataFrame(mock_bug_logs)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


@pytest.fixture
def quality_rules():
    """Standard quality rules for testing."""
    return {
        'max_missing_percent': 5,
        'max_duplicates': 0,
        'max_outlier_percent': 0.1
    }


@pytest.fixture
def mock_ml_features():
    """Generate mock ML feature data."""
    np.random.seed(42)
    
    n_samples = 100
    features = pd.DataFrame({
        'amount': np.random.uniform(10, 10000, n_samples),
        'txn_frequency': np.random.randint(1, 20, n_samples),
        'geo_switch_count': np.random.randint(0, 5, n_samples),
        'error_code_count': np.random.randint(0, 3, n_samples),
        'hour': np.random.randint(0, 24, n_samples),
        'day_of_week': np.random.randint(0, 7, n_samples)
    })
    
    # Add some anomalies
    anomaly_indices = np.random.choice(n_samples, size=10, replace=False)
    features.loc[anomaly_indices, 'amount'] *= 10  # Make amounts very high
    
    return features


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.info = Mock()
    logger.warning = Mock()
    logger.error = Mock()
    logger.debug = Mock()
    return logger


@pytest.fixture(autouse=True)
def cleanup_test_files(test_workspace):
    """Automatically cleanup test files after each test."""
    yield
    
    # Clean up any files created during tests
    for file_pattern in ['*.json', '*.parquet', '*.log']:
        for file_path in test_workspace.rglob(file_pattern):
            try:
                file_path.unlink()
            except (OSError, PermissionError):
                pass  # Ignore cleanup errors


@pytest.fixture
def mock_isolation_forest():
    """Mock Isolation Forest model for testing."""
    mock_model = Mock()
    mock_model.fit_predict.return_value = np.array([1, -1, 1, -1, 1] * 20)  # Alternating normal/anomaly
    mock_model.decision_function.return_value = np.random.uniform(-1, 1, 100)
    return mock_model


# Custom markers for test categorization
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.performance = pytest.mark.performance
pytest.mark.slow = pytest.mark.slow


# Helper functions for tests
def create_test_file(file_path: Path, content: str):
    """Create a test file with given content."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w') as f:
        f.write(content)


def create_test_json_file(file_path: Path, data: Dict[str, Any]):
    """Create a test JSON file with given data."""
    import json
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def create_test_parquet_file(file_path: Path, df: pd.DataFrame):
    """Create a test Parquet file with given DataFrame."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(file_path, index=False)


# Test data generators
class TestDataGenerator:
    """Utility class for generating test data."""
    
    @staticmethod
    def generate_valid_transactions(count: int = 10) -> List[Dict[str, Any]]:
        """Generate valid transaction data for testing."""
        transactions = []
        for i in range(count):
            txn = {
                'txn_id': f'valid-txn-{i:04d}',
                'amount': 100.0 + i * 10,
                'from_user': f'User{i}',
                'to_user': f'Recipient{i}',
                'timestamp': (datetime.now() - timedelta(days=i)).isoformat(),
                'location': 'Mumbai',
                'device_id': f'device-{i}',
                'geo_switch_count': 0,
                'is_high_value': False,
                'repeated_device_usage': False,
                'is_fraud': False
            }
            transactions.append(txn)
        return transactions
    
    @staticmethod
    def generate_invalid_transactions(count: int = 5) -> List[Dict[str, Any]]:
        """Generate invalid transaction data for testing."""
        invalid_transactions = []
        for i in range(count):
            txn = {
                'txn_id': f'invalid-txn-{i:04d}',
                'amount': -100.0,  # Invalid negative amount
                'from_user': '',  # Invalid empty user
                'to_user': f'Recipient{i}',
                'timestamp': 'invalid-timestamp',  # Invalid timestamp
                'location': 'Mumbai',
                'device_id': f'device-{i}',
                'geo_switch_count': 0,
                'is_high_value': False,
                'repeated_device_usage': False,
                'is_fraud': False
            }
            invalid_transactions.append(txn)
        return invalid_transactions


# Performance testing utilities
def time_function(func, *args, **kwargs):
    """Time function execution for performance tests."""
    import time
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    return result, end_time - start_time


# Memory usage testing utilities
def get_memory_usage():
    """Get current memory usage for testing."""
    import psutil
    import os
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # MB