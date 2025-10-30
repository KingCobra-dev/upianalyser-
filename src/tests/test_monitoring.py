"""
Tests for the monitoring and alerting system.
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from src.monitoring import (
    DataDriftDetector, SystemHealthMonitor, AlertManager,
    HealthMetrics, DriftMetrics, AlertConfig,
    run_monitoring_cycle
)
from src.exceptions import MonitoringError, AlertingError


@pytest.fixture
def sample_dataframe():
    """Create sample dataframe for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'amount': np.random.normal(100, 20, 1000),
        'txn_frequency': np.random.poisson(5, 1000),
        'geo_switch_count': np.random.poisson(1, 1000),
        'error_code_count': np.random.exponential(0.1, 1000),
        'user_type': np.random.choice(['premium', 'standard', 'basic'], 1000),
        'timestamp': pd.date_range(start='2024-01-01', periods=1000, freq='1H')
    })


@pytest.fixture
def drift_detector():
    """Create drift detector instance."""
    return DataDriftDetector()


@pytest.fixture
def health_monitor():
    """Create health monitor instance."""
    return SystemHealthMonitor()


@pytest.fixture
def alert_manager():
    """Create alert manager instance."""
    return AlertManager()


class TestDataDriftDetector:
    """Test data drift detection functionality."""
    
    def test_calculate_baseline_stats(self, drift_detector, sample_dataframe):
        """Test baseline statistics calculation."""
        stats = drift_detector.calculate_baseline_stats(sample_dataframe)
        
        # Check numerical features
        assert 'amount' in stats
        assert 'mean' in stats['amount']
        assert 'std' in stats['amount']
        assert 'median' in stats['amount']
        
        # Check categorical features
        assert 'user_type' in stats
        assert 'unique_count' in stats['user_type']
        assert 'entropy' in stats['user_type']
        
        # Check dataset stats
        assert '_dataset' in stats
        assert stats['_dataset']['shape'] == sample_dataframe.shape
    
    def test_baseline_stats_save_load(self, drift_detector, sample_dataframe):
        """Test saving and loading baseline statistics."""
        with tempfile.TemporaryDirectory() as temp_dir:
            baseline_path = Path(temp_dir) / 'baseline.json'
            
            # Calculate and save
            stats = drift_detector.calculate_baseline_stats(sample_dataframe, baseline_path)
            assert baseline_path.exists()
            
            # Create new detector and load
            new_detector = DataDriftDetector()
            assert new_detector.load_baseline_stats(baseline_path)
            assert new_detector.reference_stats == stats
    
    def test_detect_no_drift(self, drift_detector, sample_dataframe):
        """Test drift detection with no drift."""
        # Set baseline
        drift_detector.calculate_baseline_stats(sample_dataframe)
        
        # Test same data (should have no drift)
        drift_metrics = drift_detector.detect_drift(sample_dataframe)
        
        assert not drift_metrics.drift_detected
        assert len(drift_metrics.affected_features) == 0
        assert drift_metrics.severity == 'low'
    
    def test_detect_drift_numerical(self, drift_detector, sample_dataframe):
        """Test drift detection with numerical drift."""
        # Set baseline
        drift_detector.calculate_baseline_stats(sample_dataframe)
        
        # Create drifted data
        drifted_df = sample_dataframe.copy()
        drifted_df['amount'] = drifted_df['amount'] * 2 + 50  # Significant drift
        
        drift_metrics = drift_detector.detect_drift(drifted_df)
        
        assert drift_metrics.drift_detected
        assert 'amount' in drift_metrics.affected_features
        assert drift_metrics.feature_drift_scores['amount'] > drift_detector.drift_threshold
    
    def test_detect_drift_categorical(self, drift_detector, sample_dataframe):
        """Test drift detection with categorical drift."""
        # Set baseline
        drift_detector.calculate_baseline_stats(sample_dataframe)
        
        # Create drifted data (change distribution)
        drifted_df = sample_dataframe.copy()
        drifted_df['user_type'] = 'premium'  # All premium users
        
        drift_metrics = drift_detector.detect_drift(drifted_df)
        
        assert drift_metrics.drift_detected
        assert 'user_type' in drift_metrics.affected_features
    
    def test_drift_detection_no_baseline(self, drift_detector, sample_dataframe):
        """Test drift detection without baseline."""
        with pytest.raises(MonitoringError, match="No baseline statistics"):
            drift_detector.detect_drift(sample_dataframe)


class TestSystemHealthMonitor:
    """Test system health monitoring functionality."""
    
    @patch('src.monitoring.config')
    def test_check_data_freshness(self, mock_config, health_monitor):
        """Test data freshness checking."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.bronze_dir = temp_path / 'bronze'
            mock_config.paths.silver_dir = temp_path / 'silver'
            mock_config.paths.gold_dir = temp_path / 'gold'
            
            # Create directories
            mock_config.paths.bronze_dir.mkdir()
            mock_config.paths.silver_dir.mkdir()
            mock_config.paths.gold_dir.mkdir()
            
            # Create test file
            test_file = mock_config.paths.gold_dir / 'test.json'
            test_file.write_text('{}')
            
            freshness = health_monitor.check_data_freshness()
            assert freshness >= 0
    
    @patch('src.monitoring.config')
    def test_check_pipeline_status(self, mock_config, health_monitor):
        """Test pipeline status checking."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.bronze_dir = temp_path / 'bronze'
            mock_config.paths.silver_dir = temp_path / 'silver'
            mock_config.paths.gold_dir = temp_path / 'gold'
            
            # Create directories
            mock_config.paths.bronze_dir.mkdir()
            mock_config.paths.silver_dir.mkdir()
            mock_config.paths.gold_dir.mkdir()
            
            # No files - should be failed
            status = health_monitor.check_pipeline_status()
            assert status == 'failed'
            
            # Create all expected files
            (mock_config.paths.bronze_dir / 'transactions.json').write_text('{}')
            (mock_config.paths.silver_dir / 'transactions.parquet').write_text('')
            (mock_config.paths.gold_dir / 'gold_transactions.parquet').write_text('')
            
            status = health_monitor.check_pipeline_status()
            assert status == 'healthy'
    
    @patch('src.monitoring.config')
    def test_calculate_data_quality_score(self, mock_config, health_monitor, sample_dataframe):
        """Test data quality score calculation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.gold_dir = temp_path
            
            # Save test data
            gold_path = temp_path / 'gold_transactions.parquet'
            sample_dataframe.to_parquet(gold_path)
            
            quality_score = health_monitor.calculate_data_quality_score()
            assert 0 <= quality_score <= 1
    
    @patch('src.monitoring.config')
    @patch('src.monitoring.ModelVersionManager')
    def test_get_system_health(self, mock_version_manager, mock_config, health_monitor):
        """Test comprehensive system health check."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.bronze_dir = temp_path / 'bronze'
            mock_config.paths.silver_dir = temp_path / 'silver'
            mock_config.paths.gold_dir = temp_path / 'gold'
            mock_config.paths.logs_dir = temp_path / 'logs'
            
            # Create directories
            for path in [mock_config.paths.bronze_dir, mock_config.paths.silver_dir, 
                        mock_config.paths.gold_dir, mock_config.paths.logs_dir]:
                path.mkdir()
            
            # Create minimal required files
            (mock_config.paths.bronze_dir / 'transactions.json').write_text('{}')
            (mock_config.paths.silver_dir / 'transactions.parquet').write_text('')
            (mock_config.paths.gold_dir / 'gold_transactions.parquet').write_text('')
            
            # Mock model version manager
            mock_vm_instance = Mock()
            mock_vm_instance.get_production_model.return_value = {
                'name': 'test_model',
                'metrics': {'accuracy': 0.95}
            }
            mock_version_manager.return_value = mock_vm_instance
            
            health_metrics = health_monitor.get_system_health()
            
            assert isinstance(health_metrics, HealthMetrics)
            assert health_metrics.pipeline_status in ['healthy', 'partial', 'failed']
            assert health_metrics.data_quality_score >= 0


class TestAlertManager:
    """Test alert management functionality."""
    
    def test_alert_config_initialization(self, alert_manager):
        """Test alert configuration initialization."""
        assert 'data_freshness' in alert_manager.alert_configs
        assert 'data_quality' in alert_manager.alert_configs
        assert 'pipeline_failure' in alert_manager.alert_configs
        
        config = alert_manager.alert_configs['data_freshness']
        assert isinstance(config, AlertConfig)
        assert config.enabled
    
    def test_cooldown_logic(self, alert_manager):
        """Test alert cooldown functionality."""
        alert_type = 'data_freshness'
        
        # Should send first alert
        assert alert_manager._should_send_alert(alert_type)
        
        # Record alert sent
        alert_manager.alert_history[alert_type] = datetime.now()
        
        # Should not send immediately
        assert not alert_manager._should_send_alert(alert_type)
        
        # Should send after cooldown
        alert_manager.alert_history[alert_type] = datetime.now() - timedelta(hours=2)
        assert alert_manager._should_send_alert(alert_type)
    
    @patch('src.monitoring.config')
    def test_evaluate_health_alerts(self, mock_config, alert_manager):
        """Test health metrics alert evaluation."""
        # Configure thresholds
        mock_config.monitoring.data_freshness_threshold_hours = 24
        mock_config.monitoring.data_quality_threshold = 0.8
        mock_config.monitoring.anomaly_rate_threshold = 0.1
        
        # Create health metrics that should trigger alerts
        health_metrics = HealthMetrics(
            timestamp=datetime.now().isoformat(),
            data_freshness_hours=48,  # Above threshold
            pipeline_status='failed',  # Should trigger alert
            model_performance={},
            data_quality_score=0.5,  # Below threshold
            anomaly_rate=0.2,  # Above threshold
            processing_time_seconds=60,
            error_count=5,
            alert_count=10,
            system_uptime_hours=100
        )
        
        alerts = alert_manager.evaluate_health_alerts(health_metrics)
        
        # Should generate multiple alerts
        assert len(alerts) > 0
        
        # Check specific alert types
        alert_types = [alert['type'] for alert in alerts]
        assert 'data_freshness' in alert_types
        assert 'pipeline_failure' in alert_types
        assert 'data_quality' in alert_types
        assert 'anomaly_rate' in alert_types
    
    def test_evaluate_drift_alerts(self, alert_manager):
        """Test drift metrics alert evaluation."""
        # Create drift metrics that should trigger alert
        drift_metrics = DriftMetrics(
            timestamp=datetime.now().isoformat(),
            feature_drift_scores={'amount': 0.8, 'frequency': 0.3},
            distribution_shift={'amount': 0.7, 'frequency': 0.2},
            drift_threshold=0.5,
            drift_detected=True,
            affected_features=['amount'],
            severity='high'
        )
        
        alerts = alert_manager.evaluate_drift_alerts(drift_metrics)
        
        assert len(alerts) == 1
        assert alerts[0]['type'] == 'drift_detection'
        assert alerts[0]['severity'] == 'high'
        assert 'amount' in alerts[0]['affected_features']
    
    @patch('smtplib.SMTP')
    @patch('src.monitoring.config')
    def test_send_email_alert(self, mock_config, mock_smtp, alert_manager):
        """Test email alert sending."""
        # Configure SMTP
        mock_config.monitoring.smtp_enabled = True
        mock_config.monitoring.smtp_host = 'smtp.test.com'
        mock_config.monitoring.smtp_port = 587
        mock_config.monitoring.smtp_from = 'test@example.com'
        mock_config.monitoring.smtp_use_tls = True
        mock_config.monitoring.smtp_username = 'user'
        mock_config.monitoring.smtp_password = 'pass'
        
        # Mock SMTP server
        mock_server = Mock()
        mock_smtp.return_value.__enter__.return_value = mock_server
        
        # Send alert
        result = alert_manager.send_email_alert(
            'Test Alert',
            'Test message',
            ['recipient@example.com']
        )
        
        assert result
        mock_server.send_message.assert_called_once()
    
    @patch('src.monitoring.config')
    def test_send_email_alert_disabled(self, mock_config, alert_manager):
        """Test email alert when SMTP is disabled."""
        mock_config.monitoring.smtp_enabled = False
        
        result = alert_manager.send_email_alert(
            'Test Alert',
            'Test message',
            ['recipient@example.com']
        )
        
        # Should return True but not actually send
        assert result


class TestMonitoringIntegration:
    """Test integrated monitoring functionality."""
    
    @patch('src.monitoring.config')
    @patch('src.monitoring.SystemHealthMonitor')
    @patch('src.monitoring.DataDriftDetector')
    @patch('src.monitoring.AlertManager')
    def test_run_monitoring_cycle(self, mock_alert_manager, mock_drift_detector, 
                                 mock_health_monitor, mock_config):
        """Test complete monitoring cycle."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.gold_dir = temp_path
            
            # Mock health monitor
            mock_hm_instance = Mock()
            mock_health_metrics = HealthMetrics(
                timestamp=datetime.now().isoformat(),
                data_freshness_hours=12,
                pipeline_status='healthy',
                model_performance={'accuracy': 0.95},
                data_quality_score=0.9,
                anomaly_rate=0.05,
                processing_time_seconds=30,
                error_count=0,
                alert_count=2,
                system_uptime_hours=48
            )
            mock_hm_instance.get_system_health.return_value = mock_health_metrics
            mock_health_monitor.return_value = mock_hm_instance
            
            # Mock drift detector
            mock_dd_instance = Mock()
            mock_dd_instance.load_baseline_stats.return_value = False
            mock_drift_detector.return_value = mock_dd_instance
            
            # Mock alert manager
            mock_am_instance = Mock()
            mock_am_instance.evaluate_health_alerts.return_value = []
            mock_am_instance.evaluate_drift_alerts.return_value = []
            mock_alert_manager.return_value = mock_am_instance
            
            # Run monitoring cycle
            results = run_monitoring_cycle()
            
            # Verify results
            assert results['monitoring_status'] == 'completed'
            assert 'health_metrics' in results
            assert 'alerts' in results
            
            # Verify results file was created
            results_file = temp_path / 'monitoring_results.json'
            assert results_file.exists()
    
    def test_monitoring_cycle_error_handling(self):
        """Test error handling in monitoring cycle."""
        with patch('src.monitoring.SystemHealthMonitor') as mock_health_monitor:
            # Make health monitor raise an exception
            mock_health_monitor.side_effect = Exception("Test error")
            
            with pytest.raises(MonitoringError, match="Monitoring cycle failed"):
                run_monitoring_cycle()


if __name__ == '__main__':
    pytest.main([__file__])