"""
Monitoring and alerting system for BigUPI AuditLens.
Provides data drift detection, system health monitoring, and automated alerting.
"""

import pandas as pd
import numpy as np
import json
import logging
import smtplib
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import warnings
warnings.filterwarnings('ignore')

from src.config import get_config, setup_logging
from src.validation import DataValidator
from src.exceptions import MonitoringError, AlertingError
from src.enhanced_ml_models import ModelVersionManager, ModelEvaluator

# Load configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'monitoring')


@dataclass
class HealthMetrics:
    """System health metrics."""
    timestamp: str
    data_freshness_hours: float
    pipeline_status: str
    model_performance: Dict[str, float]
    data_quality_score: float
    anomaly_rate: float
    processing_time_seconds: float
    error_count: int
    alert_count: int
    system_uptime_hours: float


@dataclass
class DriftMetrics:
    """Data drift detection metrics."""
    timestamp: str
    feature_drift_scores: Dict[str, float]
    distribution_shift: Dict[str, float]
    drift_threshold: float
    drift_detected: bool
    affected_features: List[str]
    severity: str


@dataclass
class AlertConfig:
    """Alert configuration."""
    alert_type: str
    threshold: float
    severity: str
    enabled: bool
    recipients: List[str]
    cooldown_minutes: int


class DataDriftDetector:
    """Detects data drift between training and current data."""
    
    def __init__(self):
        self.reference_stats = {}
        self.drift_threshold = config.monitoring.drift_threshold
        
    def calculate_baseline_stats(self, df: pd.DataFrame, save_path: Optional[Path] = None) -> Dict[str, Any]:
        """Calculate baseline statistics for drift detection."""
        logger.info('Calculating baseline statistics for drift detection...')
        
        try:
            stats = {}
            
            # Numerical features statistics
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                stats[col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'median': float(df[col].median()),
                    'q25': float(df[col].quantile(0.25)),
                    'q75': float(df[col].quantile(0.75)),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'skewness': float(df[col].skew()),
                    'kurtosis': float(df[col].kurtosis()),
                    'null_rate': float(df[col].isnull().mean())
                }
            
            # Categorical features statistics
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                value_counts = df[col].value_counts(normalize=True)
                stats[col] = {
                    'unique_count': int(df[col].nunique()),
                    'null_rate': float(df[col].isnull().mean()),
                    'top_values': value_counts.head(10).to_dict(),
                    'entropy': float(-np.sum(value_counts * np.log2(value_counts + 1e-10)))
                }
            
            # Overall dataset statistics
            stats['_dataset'] = {
                'shape': df.shape,
                'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024 / 1024),
                'duplicate_rate': float(df.duplicated().mean()),
                'timestamp': datetime.now().isoformat()
            }
            
            self.reference_stats = stats
            
            # Save baseline if path provided
            if save_path:
                with open(save_path, 'w') as f:
                    json.dump(stats, f, indent=2, default=str)
                logger.info(f'Baseline statistics saved to {save_path}')
            
            return stats
            
        except Exception as e:
            logger.error(f'Error calculating baseline stats: {e}')
            raise MonitoringError(f"Failed to calculate baseline statistics: {e}")
    
    def load_baseline_stats(self, baseline_path: Path) -> bool:
        """Load baseline statistics from file."""
        try:
            if baseline_path.exists():
                with open(baseline_path, 'r') as f:
                    self.reference_stats = json.load(f)
                logger.info(f'Loaded baseline statistics from {baseline_path}')
                return True
            else:
                logger.warning(f'Baseline file not found: {baseline_path}')
                return False
        except Exception as e:
            logger.error(f'Error loading baseline stats: {e}')
            return False
    
    def detect_drift(self, current_df: pd.DataFrame) -> DriftMetrics:
        """Detect data drift between baseline and current data."""
        logger.info('Detecting data drift...')
        
        try:
            if not self.reference_stats:
                raise MonitoringError("No baseline statistics available for drift detection")
            
            current_stats = self.calculate_baseline_stats(current_df)
            
            drift_scores = {}
            distribution_shifts = {}
            affected_features = []
            
            # Check numerical features
            for feature, baseline in self.reference_stats.items():
                if feature.startswith('_') or feature not in current_stats:
                    continue
                
                current = current_stats[feature]
                
                if isinstance(baseline, dict) and 'mean' in baseline:
                    # Numerical feature drift detection
                    mean_shift = abs(current['mean'] - baseline['mean']) / (baseline['std'] + 1e-10)
                    std_shift = abs(current['std'] - baseline['std']) / (baseline['std'] + 1e-10)
                    
                    # Combined drift score
                    drift_score = np.sqrt(mean_shift**2 + std_shift**2)
                    drift_scores[feature] = drift_score
                    
                    # Distribution shift using statistical distance
                    ks_stat = abs(current['median'] - baseline['median']) / (baseline['std'] + 1e-10)
                    distribution_shifts[feature] = ks_stat
                    
                    if drift_score > self.drift_threshold:
                        affected_features.append(feature)
                
                elif isinstance(baseline, dict) and 'unique_count' in baseline:
                    # Categorical feature drift detection
                    entropy_shift = abs(current['entropy'] - baseline['entropy']) / (baseline['entropy'] + 1e-10)
                    unique_shift = abs(current['unique_count'] - baseline['unique_count']) / (baseline['unique_count'] + 1e-10)
                    
                    drift_score = max(entropy_shift, unique_shift)
                    drift_scores[feature] = drift_score
                    distribution_shifts[feature] = entropy_shift
                    
                    if drift_score > self.drift_threshold:
                        affected_features.append(feature)
            
            # Overall drift assessment
            avg_drift = np.mean(list(drift_scores.values())) if drift_scores else 0.0
            max_drift = max(drift_scores.values()) if drift_scores else 0.0
            
            drift_detected = len(affected_features) > 0
            severity = 'low'
            if max_drift > self.drift_threshold * 2:
                severity = 'high'
            elif max_drift > self.drift_threshold * 1.5:
                severity = 'medium'
            
            drift_metrics = DriftMetrics(
                timestamp=datetime.now().isoformat(),
                feature_drift_scores=drift_scores,
                distribution_shift=distribution_shifts,
                drift_threshold=self.drift_threshold,
                drift_detected=drift_detected,
                affected_features=affected_features,
                severity=severity
            )
            
            logger.info(f'Drift detection completed. Drift detected: {drift_detected}, Affected features: {len(affected_features)}')
            
            return drift_metrics
            
        except Exception as e:
            logger.error(f'Error detecting drift: {e}')
            raise MonitoringError(f"Drift detection failed: {e}")


class SystemHealthMonitor:
    """Monitors overall system health and performance."""
    
    def __init__(self):
        self.model_evaluator = ModelEvaluator()
        self.validator = DataValidator()
        
    def check_data_freshness(self) -> float:
        """Check how fresh the latest data is."""
        try:
            latest_file = None
            latest_time = None
            
            # Check for latest data files
            data_dirs = [config.paths.bronze_dir, config.paths.silver_dir, config.paths.gold_dir]
            
            for data_dir in data_dirs:
                if data_dir.exists():
                    for file_path in data_dir.glob('**/*'):
                        if file_path.is_file():
                            mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
                            if latest_time is None or mtime > latest_time:
                                latest_time = mtime
                                latest_file = file_path
            
            if latest_time:
                freshness_hours = (datetime.now() - latest_time).total_seconds() / 3600
                logger.info(f'Latest data is {freshness_hours:.2f} hours old: {latest_file}')
                return freshness_hours
            else:
                logger.warning('No data files found')
                return float('inf')
                
        except Exception as e:
            logger.error(f'Error checking data freshness: {e}')
            return float('inf')
    
    def check_pipeline_status(self) -> str:
        """Check ETL pipeline status."""
        try:
            # Check if all expected files exist
            expected_files = [
                config.paths.bronze_dir / 'transactions.json',
                config.paths.silver_dir / 'transactions.parquet',
                config.paths.gold_dir / 'gold_transactions.parquet'
            ]
            
            missing_files = [f for f in expected_files if not f.exists()]
            
            if not missing_files:
                return 'healthy'
            elif len(missing_files) < len(expected_files):
                return 'partial'
            else:
                return 'failed'
                
        except Exception as e:
            logger.error(f'Error checking pipeline status: {e}')
            return 'error'
    
    def calculate_data_quality_score(self) -> float:
        """Calculate overall data quality score."""
        try:
            # Load latest gold data
            gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
            if not gold_path.exists():
                return 0.0
                
            df = pd.read_parquet(gold_path)
            
            # Calculate quality metrics
            completeness = 1 - df.isnull().mean().mean()
            uniqueness = 1 - df.duplicated().mean()
            
            # Check for data anomalies
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outlier_rate = 0
            
            if len(numeric_cols) > 0:
                for col in numeric_cols:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
                    outlier_rate += outliers / len(df)
                
                outlier_rate /= len(numeric_cols)
            
            consistency = 1 - outlier_rate
            
            # Overall quality score (weighted average)
            quality_score = (completeness * 0.4 + uniqueness * 0.3 + consistency * 0.3)
            
            return float(quality_score)
            
        except Exception as e:
            logger.error(f'Error calculating data quality score: {e}')
            return 0.0
    
    def get_system_health(self) -> HealthMetrics:
        """Get comprehensive system health metrics."""
        logger.info('Collecting system health metrics...')
        
        try:
            # Data freshness
            data_freshness = self.check_data_freshness()
            
            # Pipeline status
            pipeline_status = self.check_pipeline_status()
            
            # Model performance (if available)
            model_performance = {}
            try:
                version_manager = ModelVersionManager()
                prod_model = version_manager.get_production_model()
                if prod_model and 'metrics' in prod_model:
                    model_performance = prod_model['metrics']
            except Exception as e:
                logger.warning(f'Could not get model performance: {e}')
            
            # Data quality score
            data_quality_score = self.calculate_data_quality_score()
            
            # Anomaly rate from latest alerts
            anomaly_rate = 0.0
            try:
                alerts_path = config.paths.gold_dir / 'ml_alerts.json'
                if alerts_path.exists():
                    with open(alerts_path, 'r') as f:
                        alerts = json.load(f)
                    
                    transactions_path = config.paths.gold_dir / 'gold_transactions.parquet'
                    if transactions_path.exists():
                        df = pd.read_parquet(transactions_path)
                        anomaly_rate = len(alerts) / len(df) if len(df) > 0 else 0.0
            except Exception as e:
                logger.warning(f'Could not calculate anomaly rate: {e}')
            
            # Processing time (estimated based on file modification times)
            processing_time = 0.0
            try:
                bronze_path = config.paths.bronze_dir / 'transactions.json'
                gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
                
                if bronze_path.exists() and gold_path.exists():
                    bronze_time = datetime.fromtimestamp(bronze_path.stat().st_mtime)
                    gold_time = datetime.fromtimestamp(gold_path.stat().st_mtime)
                    processing_time = (gold_time - bronze_time).total_seconds()
            except Exception as e:
                logger.warning(f'Could not calculate processing time: {e}')
            
            # Error count from logs
            error_count = 0
            try:
                log_files = list(config.paths.logs_dir.glob('*.log'))
                for log_file in log_files:
                    if log_file.exists():
                        with open(log_file, 'r') as f:
                            content = f.read()
                            error_count += content.count('ERROR')
            except Exception as e:
                logger.warning(f'Could not count errors from logs: {e}')
            
            # Alert count
            alert_count = 0
            try:
                alerts_files = [
                    config.paths.gold_dir / 'ml_alerts.json',
                    config.paths.gold_dir / 'rules_alerts.json'
                ]
                for alerts_file in alerts_files:
                    if alerts_file.exists():
                        with open(alerts_file, 'r') as f:
                            alerts = json.load(f)
                            alert_count += len(alerts) if isinstance(alerts, list) else 0
            except Exception as e:
                logger.warning(f'Could not count alerts: {e}')
            
            # System uptime (approximate based on oldest log file)
            uptime_hours = 24.0  # Default
            try:
                log_files = list(config.paths.logs_dir.glob('*.log'))
                if log_files:
                    oldest_log = min(log_files, key=lambda f: f.stat().st_mtime)
                    oldest_time = datetime.fromtimestamp(oldest_log.stat().st_mtime)
                    uptime_hours = (datetime.now() - oldest_time).total_seconds() / 3600
            except Exception as e:
                logger.warning(f'Could not calculate uptime: {e}')
            
            health_metrics = HealthMetrics(
                timestamp=datetime.now().isoformat(),
                data_freshness_hours=data_freshness,
                pipeline_status=pipeline_status,
                model_performance=model_performance,
                data_quality_score=data_quality_score,
                anomaly_rate=anomaly_rate,
                processing_time_seconds=processing_time,
                error_count=error_count,
                alert_count=alert_count,
                system_uptime_hours=uptime_hours
            )
            
            logger.info(f'System health check completed. Status: {pipeline_status}')
            
            return health_metrics
            
        except Exception as e:
            logger.error(f'Error getting system health: {e}')
            raise MonitoringError(f"System health check failed: {e}")


class AlertManager:
    """Manages automated alerts and notifications."""
    
    def __init__(self):
        self.alert_configs = self._load_alert_configs()
        self.alert_history = {}
        
    def _load_alert_configs(self) -> Dict[str, AlertConfig]:
        """Load alert configurations."""
        default_configs = {
            'data_freshness': AlertConfig(
                alert_type='data_freshness',
                threshold=config.monitoring.data_freshness_threshold_hours,
                severity='high',
                enabled=True,
                recipients=config.monitoring.alert_recipients,
                cooldown_minutes=60
            ),
            'data_quality': AlertConfig(
                alert_type='data_quality',
                threshold=config.monitoring.data_quality_threshold,
                severity='medium',
                enabled=True,
                recipients=config.monitoring.alert_recipients,
                cooldown_minutes=30
            ),
            'anomaly_rate': AlertConfig(
                alert_type='anomaly_rate',
                threshold=config.monitoring.anomaly_rate_threshold,
                severity='medium',
                enabled=True,
                recipients=config.monitoring.alert_recipients,
                cooldown_minutes=15
            ),
            'pipeline_failure': AlertConfig(
                alert_type='pipeline_failure',
                threshold=0,
                severity='high',
                enabled=True,
                recipients=config.monitoring.alert_recipients,
                cooldown_minutes=5
            ),
            'drift_detection': AlertConfig(
                alert_type='drift_detection',
                threshold=config.monitoring.drift_threshold,
                severity='medium',
                enabled=True,
                recipients=config.monitoring.alert_recipients,
                cooldown_minutes=120
            )
        }
        
        return default_configs
    
    def _should_send_alert(self, alert_type: str) -> bool:
        """Check if alert should be sent based on cooldown period."""
        if alert_type not in self.alert_history:
            return True
            
        last_sent = self.alert_history[alert_type]
        cooldown = self.alert_configs[alert_type].cooldown_minutes
        
        time_diff = (datetime.now() - last_sent).total_seconds() / 60
        return time_diff >= cooldown
    
    def send_email_alert(self, subject: str, message: str, recipients: List[str]) -> bool:
        """Send email alert."""
        try:
            if not config.monitoring.smtp_enabled:
                logger.info(f'SMTP disabled, would send alert: {subject}')
                return True
                
            # Create message
            msg = MIMEMultipart()
            msg['From'] = config.monitoring.smtp_from
            msg['Subject'] = f"[BigUPI AuditLens] {subject}"
            msg.attach(MIMEText(message, 'html'))
            
            # Send to each recipient
            with smtplib.SMTP(config.monitoring.smtp_host, config.monitoring.smtp_port) as server:
                if config.monitoring.smtp_use_tls:
                    server.starttls()
                if config.monitoring.smtp_username:
                    server.login(config.monitoring.smtp_username, config.monitoring.smtp_password)
                
                for recipient in recipients:
                    msg['To'] = recipient
                    server.send_message(msg)
                    logger.info(f'Alert sent to {recipient}')
            
            return True
            
        except Exception as e:
            logger.error(f'Failed to send email alert: {e}')
            return False
    
    def evaluate_health_alerts(self, health_metrics: HealthMetrics) -> List[Dict[str, Any]]:
        """Evaluate health metrics and generate alerts."""
        alerts = []
        
        try:
            # Data freshness alert
            if (health_metrics.data_freshness_hours > self.alert_configs['data_freshness'].threshold 
                and self._should_send_alert('data_freshness')):
                
                alert = {
                    'type': 'data_freshness',
                    'severity': 'high',
                    'message': f'Data is {health_metrics.data_freshness_hours:.1f} hours old (threshold: {self.alert_configs["data_freshness"].threshold}h)',
                    'timestamp': datetime.now().isoformat(),
                    'value': health_metrics.data_freshness_hours,
                    'threshold': self.alert_configs['data_freshness'].threshold
                }
                alerts.append(alert)
                self.alert_history['data_freshness'] = datetime.now()
            
            # Data quality alert
            if (health_metrics.data_quality_score < self.alert_configs['data_quality'].threshold 
                and self._should_send_alert('data_quality')):
                
                alert = {
                    'type': 'data_quality',
                    'severity': 'medium',
                    'message': f'Data quality score is {health_metrics.data_quality_score:.2f} (threshold: {self.alert_configs["data_quality"].threshold})',
                    'timestamp': datetime.now().isoformat(),
                    'value': health_metrics.data_quality_score,
                    'threshold': self.alert_configs['data_quality'].threshold
                }
                alerts.append(alert)
                self.alert_history['data_quality'] = datetime.now()
            
            # Anomaly rate alert
            if (health_metrics.anomaly_rate > self.alert_configs['anomaly_rate'].threshold 
                and self._should_send_alert('anomaly_rate')):
                
                alert = {
                    'type': 'anomaly_rate',
                    'severity': 'medium',
                    'message': f'Anomaly rate is {health_metrics.anomaly_rate:.2%} (threshold: {self.alert_configs["anomaly_rate"].threshold:.2%})',
                    'timestamp': datetime.now().isoformat(),
                    'value': health_metrics.anomaly_rate,
                    'threshold': self.alert_configs['anomaly_rate'].threshold
                }
                alerts.append(alert)
                self.alert_history['anomaly_rate'] = datetime.now()
            
            # Pipeline failure alert
            if (health_metrics.pipeline_status in ['failed', 'error'] 
                and self._should_send_alert('pipeline_failure')):
                
                alert = {
                    'type': 'pipeline_failure',
                    'severity': 'high',
                    'message': f'Pipeline status is {health_metrics.pipeline_status}',
                    'timestamp': datetime.now().isoformat(),
                    'value': health_metrics.pipeline_status,
                    'threshold': 'healthy'
                }
                alerts.append(alert)
                self.alert_history['pipeline_failure'] = datetime.now()
            
            return alerts
            
        except Exception as e:
            logger.error(f'Error evaluating health alerts: {e}')
            return []
    
    def evaluate_drift_alerts(self, drift_metrics: DriftMetrics) -> List[Dict[str, Any]]:
        """Evaluate drift metrics and generate alerts."""
        alerts = []
        
        try:
            if drift_metrics.drift_detected and self._should_send_alert('drift_detection'):
                alert = {
                    'type': 'drift_detection',
                    'severity': drift_metrics.severity,
                    'message': f'Data drift detected in {len(drift_metrics.affected_features)} features: {", ".join(drift_metrics.affected_features[:5])}',
                    'timestamp': datetime.now().isoformat(),
                    'affected_features': drift_metrics.affected_features,
                    'drift_scores': drift_metrics.feature_drift_scores,
                    'threshold': drift_metrics.drift_threshold
                }
                alerts.append(alert)
                self.alert_history['drift_detection'] = datetime.now()
            
            return alerts
            
        except Exception as e:
            logger.error(f'Error evaluating drift alerts: {e}')
            return []
    
    def send_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Send all generated alerts."""
        for alert in alerts:
            try:
                alert_config = self.alert_configs.get(alert['type'])
                if not alert_config or not alert_config.enabled:
                    continue
                
                subject = f"{alert['severity'].upper()}: {alert['type'].replace('_', ' ').title()}"
                
                # Create HTML message
                message = f"""
                <html>
                <body>
                    <h2>BigUPI AuditLens Alert</h2>
                    <p><strong>Alert Type:</strong> {alert['type']}</p>
                    <p><strong>Severity:</strong> {alert['severity']}</p>
                    <p><strong>Message:</strong> {alert['message']}</p>
                    <p><strong>Timestamp:</strong> {alert['timestamp']}</p>
                    
                    <h3>Details:</h3>
                    <ul>
                """
                
                for key, value in alert.items():
                    if key not in ['type', 'severity', 'message', 'timestamp']:
                        message += f"<li><strong>{key}:</strong> {value}</li>"
                
                message += """
                    </ul>
                    
                    <p><em>This is an automated alert from BigUPI AuditLens monitoring system.</em></p>
                </body>
                </html>
                """
                
                # Send email
                if self.send_email_alert(subject, message, alert_config.recipients):
                    logger.info(f'Alert sent successfully: {alert["type"]}')
                else:
                    logger.error(f'Failed to send alert: {alert["type"]}')
                    
            except Exception as e:
                logger.error(f'Error sending alert {alert.get("type", "unknown")}: {e}')


def run_monitoring_cycle() -> Dict[str, Any]:
    """Run complete monitoring cycle."""
    logger.info('Starting monitoring cycle...')
    
    try:
        # Initialize components
        health_monitor = SystemHealthMonitor()
        drift_detector = DataDriftDetector()
        alert_manager = AlertManager()
        
        # Get system health
        health_metrics = health_monitor.get_system_health()
        
        # Check for data drift
        drift_metrics = None
        try:
            # Load baseline stats
            baseline_path = config.paths.gold_dir / 'baseline_stats.json'
            if drift_detector.load_baseline_stats(baseline_path):
                # Load current data
                gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
                if gold_path.exists():
                    current_df = pd.read_parquet(gold_path)
                    drift_metrics = drift_detector.detect_drift(current_df)
                else:
                    logger.warning('No current data available for drift detection')
            else:
                logger.warning('No baseline statistics available for drift detection')
        except Exception as e:
            logger.error(f'Drift detection failed: {e}')
        
        # Evaluate alerts
        health_alerts = alert_manager.evaluate_health_alerts(health_metrics)
        drift_alerts = alert_manager.evaluate_drift_alerts(drift_metrics) if drift_metrics else []
        
        all_alerts = health_alerts + drift_alerts
        
        # Send alerts
        if all_alerts:
            alert_manager.send_alerts(all_alerts)
        
        # Save monitoring results
        monitoring_results = {
            'timestamp': datetime.now().isoformat(),
            'health_metrics': asdict(health_metrics),
            'drift_metrics': asdict(drift_metrics) if drift_metrics else None,
            'alerts': all_alerts,
            'monitoring_status': 'completed'
        }
        
        results_path = config.paths.gold_dir / 'monitoring_results.json'
        with open(results_path, 'w') as f:
            json.dump(monitoring_results, f, indent=2, default=str)
        
        logger.info(f'Monitoring cycle completed. Generated {len(all_alerts)} alerts.')
        
        return monitoring_results
        
    except Exception as e:
        logger.error(f'Monitoring cycle failed: {e}')
        raise MonitoringError(f"Monitoring cycle failed: {e}")


if __name__ == "__main__":
    try:
        results = run_monitoring_cycle()
        print(f"Monitoring completed. Results saved to {config.paths.gold_dir / 'monitoring_results.json'}")
    except Exception as e:
        logger.error(f'Monitoring execution failed: {e}')
        raise