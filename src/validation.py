"""
Validation utilities for BigUPI AuditLens.
Provides data validation, quality checks, and schema validation functions.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pydantic import BaseModel, ValidationError, Field, validator
from pathlib import Path
import logging

from exceptions import (
    DataValidationError, DataQualityError, InvalidTransactionError,
    InvalidAmountError, InvalidTimestampError, MissingRequiredFieldError,
    DataSchemaError
)

logger = logging.getLogger(__name__)


class TransactionSchema(BaseModel):
    """Schema for transaction data validation."""
    txn_id: str = Field(..., min_length=1, description="Transaction ID")
    amount: float = Field(..., gt=0, description="Transaction amount")
    from_user: str = Field(..., min_length=1, description="Sender name")
    to_user: str = Field(..., min_length=1, description="Receiver name")
    timestamp: str = Field(..., description="Transaction timestamp")
    location: str = Field(..., min_length=1, description="Transaction location")
    device_id: str = Field(..., min_length=1, description="Device ID")
    geo_switch_count: int = Field(..., ge=0, description="Number of geo switches")
    is_high_value: bool = Field(..., description="High value transaction flag")
    repeated_device_usage: bool = Field(..., description="Repeated device usage flag")
    is_fraud: bool = Field(..., description="Fraud flag")
    
    @validator('amount')
    def validate_amount(cls, v):
        if v <= 0:
            raise ValueError('Amount must be positive')
        if v > 10000000:  # 10 million limit
            raise ValueError('Amount exceeds maximum limit')
        return round(v, 2)
    
    @validator('timestamp')
    def validate_timestamp(cls, v):
        try:
            datetime.fromisoformat(v.replace('Z', '+00:00'))
            return v
        except ValueError:
            raise ValueError('Invalid timestamp format')
    
    @validator('from_user', 'to_user')
    def validate_user_names(cls, v):
        if not v or v.strip() == '':
            raise ValueError('User name cannot be empty')
        if len(v) > 100:
            raise ValueError('User name too long')
        return v.strip()
    
    @validator('device_id', 'txn_id')
    def validate_ids(cls, v):
        if not re.match(r'^[a-fA-F0-9-]{36}$', v):
            raise ValueError('Invalid UUID format')
        return v


class BugLogSchema(BaseModel):
    """Schema for bug log data validation."""
    txn_id: str = Field(..., min_length=1, description="Transaction ID")
    timestamp: str = Field(..., description="Bug timestamp")
    error_code: int = Field(..., ge=100, le=999, description="Error code")
    error_type: str = Field(..., min_length=1, description="Error type")
    details: str = Field(..., min_length=1, description="Error details")
    
    @validator('timestamp')
    def validate_timestamp(cls, v):
        try:
            datetime.fromisoformat(v.replace('Z', '+00:00'))
            return v
        except ValueError:
            raise ValueError('Invalid timestamp format')
    
    @validator('error_type')
    def validate_error_type(cls, v):
        valid_types = [
            'transaction_failed', 'geo_verification_error', 'device_mismatch',
            'network_timeout', 'insufficient_balance', 'suspicious_pattern',
            'velocity_check_failed'
        ]
        if v not in valid_types:
            raise ValueError(f'Invalid error type. Must be one of: {valid_types}')
        return v


class DataValidator:
    """Comprehensive data validation utilities."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_file_exists(self, file_path: Path) -> None:
        """Validate that a file exists."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not file_path.is_file():
            raise DataValidationError(f"Path is not a file: {file_path}")
    
    def validate_directory_exists(self, dir_path: Path) -> None:
        """Validate that a directory exists."""
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")
        
        if not dir_path.is_dir():
            raise DataValidationError(f"Path is not a directory: {dir_path}")
    
    def validate_transaction_data(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate transaction data against schema."""
        validated_transactions = []
        errors = []
        
        for i, txn in enumerate(transactions):
            try:
                validated_txn = TransactionSchema(**txn)
                validated_transactions.append(validated_txn.dict())
            except ValidationError as e:
                errors.append(f"Transaction {i}: {str(e)}")
        
        if errors:
            raise DataValidationError(f"Transaction validation failed: {errors[:10]}")  # Show first 10 errors
        
        self.logger.info(f"Successfully validated {len(validated_transactions)} transactions")
        return validated_transactions
    
    def validate_bug_log_data(self, bug_logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate bug log data against schema."""
        validated_logs = []
        errors = []
        
        for i, log in enumerate(bug_logs):
            try:
                validated_log = BugLogSchema(**log)
                validated_logs.append(validated_log.dict())
            except ValidationError as e:
                errors.append(f"Bug log {i}: {str(e)}")
        
        if errors:
            raise DataValidationError(f"Bug log validation failed: {errors[:10]}")  # Show first 10 errors
        
        self.logger.info(f"Successfully validated {len(validated_logs)} bug logs")
        return validated_logs
    
    def validate_dataframe_schema(self, df: pd.DataFrame, expected_columns: List[str], allow_partial_match: bool = False) -> Dict[str, str]:
        """Validate DataFrame has expected columns.
        
        Args:
            df: DataFrame to validate
            expected_columns: List of expected column names
            allow_partial_match: If True, allows partial string matches for column names
            
        Returns:
            Dict mapping expected column names to actual column names (when allow_partial_match=True)
        """
        if allow_partial_match:
            missing_columns = []
            matched_columns = {}
            
            for expected_col in expected_columns:
                # Find columns with partial matches
                matches = []
                
                for actual_col in df.columns:
                    expected_lower = expected_col.lower()
                    actual_lower = actual_col.lower()
                    
                    # Check substring matching in both directions
                    if (expected_lower in actual_lower or actual_lower in expected_lower):
                        matches.append((actual_col, 1.0))  # Perfect substring match
                    else:
                        # Check for word-based similarity
                        expected_words = set(expected_lower.replace('_', ' ').replace('-', ' ').split())
                        actual_words = set(actual_lower.replace('_', ' ').replace('-', ' ').split())
                        common_words = expected_words.intersection(actual_words)
                        
                        if common_words:
                            score = len(common_words) / max(len(expected_words), len(actual_words))
                            if score > 0.3:  # At least 30% word overlap
                                matches.append((actual_col, score))
                
                if matches:
                    # Use the best match (highest score)
                    best_match = max(matches, key=lambda x: x[1])
                    matched_columns[expected_col] = best_match[0]
                else:
                    missing_columns.append(expected_col)
            
            if missing_columns:
                raise DataSchemaError(f"Missing required columns (no partial matches found): {missing_columns}")
            
            # Log successful partial matches
            for expected, actual in matched_columns.items():
                if expected != actual:
                    self.logger.info(f"Matched expected column '{expected}' to actual column '{actual}'")
            
            return matched_columns
        else:
            # Exact matching (original behavior)
            missing_columns = set(expected_columns) - set(df.columns)
            if missing_columns:
                raise DataSchemaError(f"Missing required columns: {missing_columns}")
            
            return {col: col for col in expected_columns}  # Return identity mapping
        
        extra_columns = set(df.columns) - set(expected_columns)
        if extra_columns:
            self.logger.warning(f"Extra columns found: {extra_columns}")
    
    def validate_data_types(self, df: pd.DataFrame, expected_types: Dict[str, str]) -> None:
        """Validate DataFrame column data types."""
        for column, expected_type in expected_types.items():
            if column not in df.columns:
                continue
            
            actual_type = str(df[column].dtype)
            if expected_type == 'datetime' and not pd.api.types.is_datetime64_any_dtype(df[column]):
                raise DataValidationError(f"Column {column} should be datetime, got {actual_type}")
            elif expected_type == 'numeric' and not pd.api.types.is_numeric_dtype(df[column]):
                raise DataValidationError(f"Column {column} should be numeric, got {actual_type}")
            elif expected_type == 'string' and not pd.api.types.is_string_dtype(df[column]) and df[column].dtype != 'object':
                raise DataValidationError(f"Column {column} should be string, got {actual_type}")


class DataQualityChecker:
    """Data quality assessment utilities."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def check_data_quality(self, df: pd.DataFrame, quality_rules: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive data quality check."""
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': {},
            'duplicates': {},
            'outliers': {},
            'data_types': {},
            'value_ranges': {},
            'quality_score': 0.0,
            'issues': []
        }
        
        # Check missing values
        for column in df.columns:
            missing_count = df[column].isnull().sum()
            missing_percent = (missing_count / len(df)) * 100
            quality_report['missing_values'][column] = {
                'count': int(missing_count),
                'percentage': round(missing_percent, 2)
            }
            
            if missing_percent > quality_rules.get('max_missing_percent', 5):
                quality_report['issues'].append(f"High missing values in {column}: {missing_percent:.2f}%")
        
        # Check duplicates
        duplicate_count = df.duplicated().sum()
        quality_report['duplicates'] = {
            'count': int(duplicate_count),
            'percentage': round((duplicate_count / len(df)) * 100, 2)
        }
        
        if duplicate_count > quality_rules.get('max_duplicates', 0):
            quality_report['issues'].append(f"Found {duplicate_count} duplicate rows")
        
        # Check data types
        for column in df.columns:
            quality_report['data_types'][column] = str(df[column].dtype)
        
        # Check outliers for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            outliers = self._detect_outliers(df[column])
            outlier_count = len(outliers)
            quality_report['outliers'][column] = {
                'count': outlier_count,
                'percentage': round((outlier_count / len(df)) * 100, 2)
            }
            
            if outlier_count / len(df) > quality_rules.get('max_outlier_percent', 0.1):
                quality_report['issues'].append(f"High outliers in {column}: {outlier_count}")
        
        # Check value ranges
        for column in numeric_columns:
            quality_report['value_ranges'][column] = {
                'min': float(df[column].min()),
                'max': float(df[column].max()),
                'mean': float(df[column].mean()),
                'std': float(df[column].std())
            }
        
        # Calculate quality score
        quality_score = self._calculate_quality_score(quality_report, quality_rules)
        quality_report['quality_score'] = quality_score
        
        self.logger.info(f"Data quality check completed. Score: {quality_score:.2f}/100")
        
        return quality_report
    
    def _detect_outliers(self, series: pd.Series, method: str = 'iqr') -> pd.Series:
        """Detect outliers using IQR method."""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return series[(series < lower_bound) | (series > upper_bound)]
        else:
            # Z-score method
            z_scores = np.abs((series - series.mean()) / series.std())
            return series[z_scores > 3]
    
    def _calculate_quality_score(self, quality_report: Dict[str, Any], quality_rules: Dict[str, Any]) -> float:
        """Calculate overall data quality score."""
        score = 100.0
        
        # Deduct for missing values
        total_missing = sum([col['percentage'] for col in quality_report['missing_values'].values()])
        score -= min(total_missing, 20)  # Max 20 points deduction
        
        # Deduct for duplicates
        score -= min(quality_report['duplicates']['percentage'], 10)  # Max 10 points deduction
        
        # Deduct for outliers
        total_outliers = sum([col['percentage'] for col in quality_report['outliers'].values()])
        score -= min(total_outliers / len(quality_report['outliers']) if quality_report['outliers'] else 0, 10)
        
        # Deduct for issues
        score -= min(len(quality_report['issues']) * 5, 30)  # 5 points per issue, max 30
        
        return max(score, 0.0)
    
    def validate_business_rules(self, df: pd.DataFrame) -> List[str]:
        """Validate business-specific rules for UPI transactions."""
        issues = []
        
        if 'amount' in df.columns:
            # Check for negative amounts
            negative_amounts = df[df['amount'] <= 0]
            if len(negative_amounts) > 0:
                issues.append(f"Found {len(negative_amounts)} transactions with non-positive amounts")
            
            # Check for extremely high amounts
            very_high_amounts = df[df['amount'] > 10000000]  # 10 million
            if len(very_high_amounts) > 0:
                issues.append(f"Found {len(very_high_amounts)} transactions with unrealistic amounts")
        
        if 'timestamp' in df.columns:
            # Check for future timestamps
            current_time = datetime.now()
            if pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                future_timestamps = df[df['timestamp'] > current_time]
                if len(future_timestamps) > 0:
                    issues.append(f"Found {len(future_timestamps)} transactions with future timestamps")
        
        if 'from_user' in df.columns and 'to_user' in df.columns:
            # Check for self-transactions
            self_transactions = df[df['from_user'] == df['to_user']]
            if len(self_transactions) > 0:
                issues.append(f"Found {len(self_transactions)} self-transactions")
        
        return issues


# Utility functions
def validate_config_parameters(config_dict: Dict[str, Any]) -> None:
    """Validate configuration parameters."""
    required_keys = ['fraud_rate', 'num_transactions', 'min_amount', 'max_amount_normal']
    missing_keys = [key for key in required_keys if key not in config_dict]
    
    if missing_keys:
        raise MissingRequiredFieldError(f"Missing required configuration keys: {missing_keys}")
    
    if not 0 <= config_dict.get('fraud_rate', 0) <= 1:
        raise InvalidAmountError("Fraud rate must be between 0 and 1")
    
    if config_dict.get('min_amount', 0) <= 0:
        raise InvalidAmountError("Minimum amount must be positive")


def sanitize_user_input(input_string: str) -> str:
    """Sanitize user input to prevent injection attacks."""
    if not isinstance(input_string, str):
        raise DataValidationError("Input must be a string")
    
    # Remove or escape potentially dangerous characters
    sanitized = re.sub(r'[<>"\';]', '', input_string)
    sanitized = sanitized.strip()
    
    return sanitized


def validate_file_format(file_path: Path, expected_format: str) -> None:
    """Validate file format."""
    if file_path.suffix.lower() != f'.{expected_format.lower()}':
        raise DataValidationError(f"Expected {expected_format} file, got {file_path.suffix}")


# Example usage and testing
if __name__ == "__main__":
    # Test transaction validation
    sample_transaction = {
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
    
    try:
        validator = DataValidator()
        validated = validator.validate_transaction_data([sample_transaction])
        print("Transaction validation passed!")
        print(validated[0])
    except ValidationError as e:
        print(f"Validation error: {e}")
    
    # Test data quality checker
    import pandas as pd
    sample_df = pd.DataFrame([sample_transaction])
    
    quality_checker = DataQualityChecker()
    quality_rules = {'max_missing_percent': 5, 'max_duplicates': 0, 'max_outlier_percent': 0.1}
    quality_report = quality_checker.check_data_quality(sample_df, quality_rules)
    
    print("\nData Quality Report:")
    print(f"Quality Score: {quality_report['quality_score']:.2f}")
    print(f"Issues: {quality_report['issues']}")