"""
Custom exceptions for BigUPI AuditLens.
Provides specific error types for better error handling and debugging.
"""

from typing import Optional, Dict, Any


class UPIAnalyzerError(Exception):
    """Base exception class for UPI Analyzer."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self):
        if self.details:
            return f"{self.message}. Details: {self.details}"
        return self.message


class DataValidationError(UPIAnalyzerError):
    """Raised when data validation fails."""
    pass


class DataQualityError(UPIAnalyzerError):
    """Raised when data quality checks fail."""
    pass


class FileNotFoundError(UPIAnalyzerError):
    """Raised when required files are not found."""
    pass


class ModelError(UPIAnalyzerError):
    """Raised when ML model operations fail."""
    pass


class ConfigurationError(UPIAnalyzerError):
    """Raised when configuration is invalid."""
    pass


class ETLError(UPIAnalyzerError):
    """Raised when ETL pipeline operations fail."""
    pass


class DashboardError(UPIAnalyzerError):
    """Raised when dashboard operations fail."""
    pass


class APIError(UPIAnalyzerError):
    """Raised when API operations fail."""
    pass


class DatabaseError(UPIAnalyzerError):
    """Raised when database operations fail."""
    pass


class AlertingError(UPIAnalyzerError):
    """Raised when alerting system fails."""
    pass


# Monitoring-specific errors
class MonitoringError(UPIAnalyzerError):
    """Raised when monitoring operations fail."""
    pass


# Specific validation errors
class InvalidTransactionError(DataValidationError):
    """Raised when transaction data is invalid."""
    pass


class InvalidAmountError(DataValidationError):
    """Raised when transaction amount is invalid."""
    pass


class InvalidTimestampError(DataValidationError):
    """Raised when timestamp format is invalid."""
    pass


class MissingRequiredFieldError(DataValidationError):
    """Raised when required fields are missing."""
    pass


class DataSchemaError(DataValidationError):
    """Raised when data doesn't match expected schema."""
    pass

# Backwards-compatibility alias used in some modules
# Prefer using DataValidationError directly in new code
ValidationError = DataValidationError


# Model-specific errors
class ModelTrainingError(ModelError):
    """Raised when model training fails."""
    pass


class ModelPredictionError(ModelError):
    """Raised when model prediction fails."""
    pass


class ModelSerializationError(ModelError):
    """Raised when model serialization/deserialization fails."""
    pass


class ModelVersionError(ModelError):
    """Raised when model version conflicts occur."""
    pass


# ETL-specific errors
class DataExtractionError(ETLError):
    """Raised when data extraction fails."""
    pass


class DataTransformationError(ETLError):
    """Raised when data transformation fails."""
    pass


class DataLoadError(ETLError):
    """Raised when data loading fails."""
    pass


class DataFormatError(ETLError):
    """Raised when data format is incorrect."""
    pass


# Alert-specific errors
class AlertGenerationError(AlertingError):
    """Raised when alert generation fails."""
    pass


class AlertDeliveryError(AlertingError):
    """Raised when alert delivery fails."""
    pass


class ThresholdError(AlertingError):
    """Raised when threshold values are invalid."""
    pass