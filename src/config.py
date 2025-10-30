"""
Configuration management for BigUPI AuditLens.
Centralizes all configuration settings, environment variables, and constants.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum


class Environment(Enum):
    """Environment types for the application."""
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


@dataclass
class PathConfig:
    """Configuration for file paths and directories."""
    base_dir: Path = field(default_factory=lambda: Path(os.getenv('UPI_BASE_DIR', 'd:\\upianalyser')))
    
    @property
    def data_dir(self) -> Path:
        return self.base_dir / 'data'
    
    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / 'bronze'
    
    @property
    def silver_dir(self) -> Path:
        return self.data_dir / 'silver'
    
    @property
    def gold_dir(self) -> Path:
        return self.data_dir / 'gold'
    
    @property
    def models_dir(self) -> Path:
        return self.base_dir / 'models'
    
    @property
    def logs_dir(self) -> Path:
        return self.base_dir / 'logs'
    
    def ensure_directories_exist(self):
        """Create all necessary directories if they don't exist."""
        for dir_path in [self.bronze_dir, self.silver_dir, self.gold_dir, 
                        self.models_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Configuration for data generation and processing."""
    # Data simulation parameters
    num_transactions: int = int(os.getenv('UPI_NUM_TRANSACTIONS', '1000'))
    fraud_rate: float = float(os.getenv('UPI_FRAUD_RATE', '0.1'))
    bug_rate_fraud: float = float(os.getenv('UPI_BUG_RATE_FRAUD', '0.3'))
    bug_rate_normal: float = float(os.getenv('UPI_BUG_RATE_NORMAL', '0.1'))
    
    # Transaction parameters
    min_amount: float = float(os.getenv('UPI_MIN_AMOUNT', '10.0'))
    max_amount_normal: float = float(os.getenv('UPI_MAX_AMOUNT_NORMAL', '50000.0'))
    max_amount_fraud: float = float(os.getenv('UPI_MAX_AMOUNT_FRAUD', '100000.0'))
    high_value_threshold: float = float(os.getenv('UPI_HIGH_VALUE_THRESHOLD', '50000.0'))
    
    # Location pools
    domestic_locations: list = field(default_factory=lambda: [
        'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 
        'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow'
    ])
    international_locations: list = field(default_factory=lambda: [
        'New York', 'London', 'Tokyo', 'Singapore', 'Dubai', 'Sydney',
        'Paris', 'Frankfurt', 'Hong Kong', 'Toronto'
    ])
    
    # Error types
    fraud_error_types: list = field(default_factory=lambda: [
        'geo_verification_error', 'device_mismatch', 'transaction_failed',
        'suspicious_pattern', 'velocity_check_failed'
    ])
    normal_error_types: list = field(default_factory=lambda: [
        'transaction_failed', 'network_timeout', 'insufficient_balance'
    ])


@dataclass
class MLConfig:
    """Configuration for machine learning models."""
    # Isolation Forest parameters
    isolation_forest_contamination: float = float(os.getenv('UPI_ML_CONTAMINATION', '0.1'))
    isolation_forest_random_state: int = int(os.getenv('UPI_ML_RANDOM_STATE', '42'))
    isolation_forest_n_estimators: int = int(os.getenv('UPI_ML_N_ESTIMATORS', '100'))
    
    # Feature engineering
    feature_columns: list = field(default_factory=lambda: [
        'amount', 'txn_frequency', 'geo_switch_count', 'error_code_count'
    ])
    
    # Model evaluation
    test_size: float = float(os.getenv('UPI_ML_TEST_SIZE', '0.2'))
    cv_folds: int = int(os.getenv('UPI_ML_CV_FOLDS', '5'))
    
    # Model versioning
    model_registry_path: str = os.getenv('UPI_MODEL_REGISTRY', 'models/registry')
    
    # Thresholds
    anomaly_score_threshold: float = float(os.getenv('UPI_ANOMALY_THRESHOLD', '-0.5'))


@dataclass
class RulesConfig:
    """Configuration for rules-based fraud detection."""
    # Amount-based rules
    high_amount_threshold: float = float(os.getenv('UPI_RULES_HIGH_AMOUNT', '50000.0'))
    very_high_amount_threshold: float = float(os.getenv('UPI_RULES_VERY_HIGH_AMOUNT', '100000.0'))
    
    # Frequency-based rules
    max_transactions_per_hour: int = int(os.getenv('UPI_RULES_MAX_TXN_HOUR', '10'))
    max_transactions_per_day: int = int(os.getenv('UPI_RULES_MAX_TXN_DAY', '50'))
    
    # Geo-based rules
    max_geo_switches: int = int(os.getenv('UPI_RULES_MAX_GEO_SWITCHES', '2'))
    
    # Error-based rules
    max_errors_per_transaction: int = int(os.getenv('UPI_RULES_MAX_ERRORS', '3'))
    
    # Time-based rules (suspicious hours)
    suspicious_hours: list = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 22, 23])


@dataclass
class DashboardConfig:
    """Configuration for Streamlit dashboard."""
    title: str = "BigUPI AuditLens: Fraud Detection & Audit Dashboard"
    port: int = int(os.getenv('UPI_DASHBOARD_PORT', '8501'))
    host: str = os.getenv('UPI_DASHBOARD_HOST', 'localhost')
    
    # Cache settings
    cache_ttl: int = int(os.getenv('UPI_CACHE_TTL', '3600'))  # 1 hour
    
    # Visualization settings
    max_data_points: int = int(os.getenv('UPI_MAX_DATA_POINTS', '10000'))
    default_chart_height: int = int(os.getenv('UPI_CHART_HEIGHT', '400'))
    
    # Alert settings
    alert_refresh_interval: int = int(os.getenv('UPI_ALERT_REFRESH', '30'))  # seconds


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = os.getenv('UPI_LOG_LEVEL', 'INFO')
    format: str = os.getenv('UPI_LOG_FORMAT', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_max_bytes: int = int(os.getenv('UPI_LOG_MAX_BYTES', '10485760'))  # 10MB
    file_backup_count: int = int(os.getenv('UPI_LOG_BACKUP_COUNT', '5'))
    
    # Log file names
    main_log_file: str = 'upi_analyzer.log'
    etl_log_file: str = 'etl_pipeline.log'
    ml_log_file: str = 'fraud_model.log'
    dashboard_log_file: str = 'dashboard.log'
    
    @property
    def log_level(self) -> int:
        return getattr(logging, self.level.upper(), logging.INFO)


@dataclass
class DatabaseConfig:
    """Configuration for database connections (for future use)."""
    url: str = os.getenv('UPI_DATABASE_URL', 'sqlite:///upi_analyzer.db')
    pool_size: int = int(os.getenv('UPI_DB_POOL_SIZE', '10'))
    max_overflow: int = int(os.getenv('UPI_DB_MAX_OVERFLOW', '20'))
    echo: bool = os.getenv('UPI_DB_ECHO', 'False').lower() == 'true'


@dataclass
class APIConfig:
    """Configuration for API endpoints (for future use)."""
    host: str = os.getenv('UPI_API_HOST', '0.0.0.0')
    port: int = int(os.getenv('UPI_API_PORT', '8000'))
    debug: bool = os.getenv('UPI_API_DEBUG', 'False').lower() == 'true'
    
    # Security
    secret_key: str = os.getenv('UPI_SECRET_KEY', 'your-secret-key-change-in-production')
    algorithm: str = os.getenv('UPI_ALGORITHM', 'HS256')
    access_token_expire_minutes: int = int(os.getenv('UPI_TOKEN_EXPIRE', '30'))
    
    # Rate limiting
    rate_limit_requests: int = int(os.getenv('UPI_RATE_LIMIT_REQUESTS', '100'))
    rate_limit_window: int = int(os.getenv('UPI_RATE_LIMIT_WINDOW', '3600'))  # 1 hour


@dataclass 
class MonitoringConfig:
    """Configuration for monitoring and alerting."""
    # Data quality thresholds
    data_freshness_threshold_hours: float = float(os.getenv('UPI_DATA_FRESHNESS_THRESHOLD', '24.0'))
    data_quality_threshold: float = float(os.getenv('UPI_DATA_QUALITY_THRESHOLD', '0.8'))
    anomaly_rate_threshold: float = float(os.getenv('UPI_ANOMALY_RATE_THRESHOLD', '0.15'))
    drift_threshold: float = float(os.getenv('UPI_DRIFT_THRESHOLD', '0.3'))
    
    # Alert settings
    alert_recipients: List[str] = field(default_factory=lambda: 
        os.getenv('UPI_ALERT_RECIPIENTS', 'admin@company.com').split(','))
    
    # SMTP configuration
    smtp_enabled: bool = os.getenv('UPI_SMTP_ENABLED', 'False').lower() == 'true'
    smtp_host: str = os.getenv('UPI_SMTP_HOST', 'smtp.gmail.com')
    smtp_port: int = int(os.getenv('UPI_SMTP_PORT', '587'))
    smtp_use_tls: bool = os.getenv('UPI_SMTP_USE_TLS', 'True').lower() == 'true'
    smtp_username: str = os.getenv('UPI_SMTP_USERNAME', '')
    smtp_password: str = os.getenv('UPI_SMTP_PASSWORD', '')
    smtp_from: str = os.getenv('UPI_SMTP_FROM', '')
    
    # Health check intervals
    health_check_interval_minutes: int = int(os.getenv('UPI_HEALTH_CHECK_INTERVAL', '30'))
    drift_check_interval_hours: int = int(os.getenv('UPI_DRIFT_CHECK_INTERVAL', '6'))


@dataclass
class AppConfig:
    """Main application configuration."""
    environment: Environment = Environment(os.getenv('UPI_ENVIRONMENT', 'development'))
    debug: bool = os.getenv('UPI_DEBUG', 'False').lower() == 'true'
    
    # Component configurations
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    api: APIConfig = field(default_factory=APIConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    
    def __post_init__(self):
        """Initialize directories and validate configuration."""
        self.paths.ensure_directories_exist()
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration values."""
        if not 0 <= self.data.fraud_rate <= 1:
            raise ValueError(f"Fraud rate must be between 0 and 1, got {self.data.fraud_rate}")
        
        if self.data.min_amount >= self.data.max_amount_normal:
            raise ValueError("Min amount must be less than max normal amount")
        
        if not 0 <= self.ml.isolation_forest_contamination <= 0.5:
            raise ValueError(f"Contamination must be between 0 and 0.5, got {self.ml.isolation_forest_contamination}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'environment': self.environment.value,
            'debug': self.debug,
            'paths': {
                'base_dir': str(self.paths.base_dir),
                'data_dir': str(self.paths.data_dir),
                'bronze_dir': str(self.paths.bronze_dir),
                'silver_dir': str(self.paths.silver_dir),
                'gold_dir': str(self.paths.gold_dir),
            },
            'data': self.data.__dict__,
            'ml': self.ml.__dict__,
            'rules': self.rules.__dict__,
            'dashboard': self.dashboard.__dict__,
            'logging': self.logging.__dict__,
        }


def get_config() -> AppConfig:
    """Get application configuration instance."""
    return AppConfig()


def setup_logging(config: LoggingConfig, log_dir: Path, logger_name: str = None) -> logging.Logger:
    """Setup logging configuration."""
    from logging.handlers import RotatingFileHandler
    
    # Create logs directory
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Get logger
    logger = logging.getLogger(logger_name or __name__)
    logger.setLevel(config.log_level)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(config.format)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(config.log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    log_file = log_dir / config.main_log_file
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=config.file_max_bytes,
        backupCount=config.file_backup_count
    )
    file_handler.setLevel(config.log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# Global configuration instance
config = get_config()

# Example usage and testing
if __name__ == "__main__":
    # Test configuration loading
    test_config = get_config()
    print("Configuration loaded successfully!")
    print(f"Environment: {test_config.environment.value}")
    print(f"Base directory: {test_config.paths.base_dir}")
    print(f"Number of transactions: {test_config.data.num_transactions}")
    print(f"Fraud rate: {test_config.data.fraud_rate}")
    print(f"ML contamination: {test_config.ml.isolation_forest_contamination}")
    
    # Test logging setup
    logger = setup_logging(test_config.logging, test_config.paths.logs_dir, "test_logger")
    logger.info("Test logging message")
    
    # Print configuration as dict
    import json
    print("\nConfiguration as JSON:")
    print(json.dumps(test_config.to_dict(), indent=2, default=str))