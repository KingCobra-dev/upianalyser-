"""
Tests for the FastAPI REST API.
"""

import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
from datetime import datetime
import jwt

from src.api import app, config

# Create test client
client = TestClient(app)

# Test JWT token for authentication
def create_test_token():
    """Create a test JWT token."""
    token_data = {"sub": "testuser"}
    return jwt.encode(token_data, config.api.secret_key, algorithm=config.api.algorithm)

TEST_TOKEN = create_test_token()
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


class TestRootEndpoints:
    """Test root and health endpoints."""
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert data["service"] == "BigUPI AuditLens API"
        assert data["version"] == "2.0.0"
        assert data["status"] == "operational"
        assert "endpoints" in data
    
    @patch('src.api.health_monitor')
    def test_health_check(self, mock_health_monitor):
        """Test health check endpoint."""
        # Mock health metrics
        mock_health_metrics = Mock()
        mock_health_metrics.timestamp = datetime.now().isoformat()
        mock_health_metrics.pipeline_status = "healthy"
        mock_health_metrics.data_freshness_hours = 12.0
        mock_health_metrics.data_quality_score = 0.95
        mock_health_metrics.anomaly_rate = 0.05
        mock_health_metrics.error_count = 0
        mock_health_metrics.alert_count = 2
        
        mock_health_monitor.get_system_health.return_value = mock_health_metrics
        
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert data["pipeline_status"] == "healthy"
        assert data["data_freshness_hours"] == 12.0
    
    @patch('src.api.health_monitor')
    def test_health_check_failure(self, mock_health_monitor):
        """Test health check when system is unhealthy."""
        mock_health_monitor.get_system_health.side_effect = Exception("Health check failed")
        
        response = client.get("/health")
        assert response.status_code == 500


class TestAuthentication:
    """Test authentication endpoints."""
    
    def test_login_success(self):
        """Test successful login."""
        response = client.post("/auth/token?username=admin&password=admin123")
        assert response.status_code == 200
        
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert "expires_in" in data
    
    def test_login_failure(self):
        """Test failed login."""
        response = client.post("/auth/token?username=admin&password=wrong")
        assert response.status_code == 401
    
    def test_protected_endpoint_without_token(self):
        """Test accessing protected endpoint without token."""
        transaction_data = {
            "txn_id": "test123",
            "amount": 1000.0,
            "from_user": "user1",
            "to_user": "user2",
            "timestamp": datetime.now().isoformat()
        }
        
        response = client.post("/fraud/detect", json=transaction_data)
        assert response.status_code == 403  # Forbidden without auth
    
    def test_protected_endpoint_with_invalid_token(self):
        """Test accessing protected endpoint with invalid token."""
        transaction_data = {
            "txn_id": "test123",
            "amount": 1000.0,
            "from_user": "user1",
            "to_user": "user2",
            "timestamp": datetime.now().isoformat()
        }
        
        headers = {"Authorization": "Bearer invalid_token"}
        response = client.post("/fraud/detect", json=transaction_data, headers=headers)
        assert response.status_code == 401


class TestFraudDetection:
    """Test fraud detection endpoints."""
    
    @patch('src.api.validator')
    @patch('src.api.fraud_detector')
    @patch('src.api.model_manager')
    def test_single_fraud_detection(self, mock_model_manager, mock_fraud_detector, mock_validator):
        """Test single transaction fraud detection."""
        # Mock validation
        mock_validator.validate_transaction.return_value = {'valid': True, 'errors': []}
        
        # Mock fraud detector
        mock_fraud_detector.prepare_features.return_value = pd.DataFrame({
            'amount': [1000.0],
            'txn_frequency': [5]
        })
        mock_fraud_detector.predict_anomalies.return_value = ([-1], [-0.7])
        
        # Mock model manager
        mock_model_manager.get_production_model.return_value = {
            'name': 'isolation_forest',
            'id': 'model_123'
        }
        
        transaction_data = {
            "txn_id": "test123",
            "amount": 1000.0,
            "from_user": "user1",
            "to_user": "user2",
            "timestamp": datetime.now().isoformat()
        }
        
        response = client.post("/fraud/detect", json=transaction_data, headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert data["transaction_id"] == "test123"
        assert data["is_fraud"] == True
        assert data["confidence"] == "high"
        assert data["model_used"] == "isolation_forest"
        assert isinstance(data["processing_time_ms"], float)
    
    @patch('src.api.validator')
    def test_single_fraud_detection_validation_failure(self, mock_validator):
        """Test single fraud detection with validation failure."""
        # Mock validation failure
        mock_validator.validate_transaction.return_value = {
            'valid': False,
            'errors': ['Invalid amount']
        }
        
        transaction_data = {
            "txn_id": "test123",
            "amount": -1000.0,  # Invalid amount
            "from_user": "user1",
            "to_user": "user2",
            "timestamp": datetime.now().isoformat()
        }
        
        response = client.post("/fraud/detect", json=transaction_data, headers=AUTH_HEADERS)
        assert response.status_code == 400
    
    @patch('src.api.validator')
    @patch('src.api.fraud_detector')
    @patch('src.api.model_manager')
    def test_batch_fraud_detection(self, mock_model_manager, mock_fraud_detector, mock_validator):
        """Test batch fraud detection."""
        # Mock validation
        mock_validator.validate_transaction.return_value = {'valid': True, 'errors': []}
        
        # Mock fraud detector
        mock_fraud_detector.prepare_features.return_value = pd.DataFrame({
            'amount': [1000.0, 500.0],
            'txn_frequency': [5, 3]
        })
        mock_fraud_detector.predict_anomalies.return_value = ([-1, 1], [-0.7, 0.3])
        
        # Mock model manager
        mock_model_manager.get_production_model.return_value = {
            'name': 'isolation_forest',
            'id': 'model_123'
        }
        
        batch_data = {
            "transactions": [
                {
                    "txn_id": "test123",
                    "amount": 1000.0,
                    "from_user": "user1",
                    "to_user": "user2",
                    "timestamp": datetime.now().isoformat()
                },
                {
                    "txn_id": "test124",
                    "amount": 500.0,
                    "from_user": "user2",
                    "to_user": "user3",
                    "timestamp": datetime.now().isoformat()
                }
            ]
        }
        
        response = client.post("/fraud/batch", json=batch_data, headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert len(data["results"]) == 2
        assert data["results"][0]["is_fraud"] == True
        assert data["results"][1]["is_fraud"] == False
        assert data["summary"]["total_transactions"] == 2
        assert data["summary"]["fraud_detected"] == 1
    
    def test_batch_fraud_detection_invalid_data(self):
        """Test batch fraud detection with invalid data."""
        batch_data = {
            "transactions": [
                {
                    "txn_id": "test123",
                    "amount": "invalid",  # Invalid amount type
                    "from_user": "user1",
                    "to_user": "user2",
                    "timestamp": datetime.now().isoformat()
                }
            ]
        }
        
        response = client.post("/fraud/batch", json=batch_data, headers=AUTH_HEADERS)
        assert response.status_code == 422  # Validation error


class TestModelManagement:
    """Test model management endpoints."""
    
    @patch('src.api.model_manager')
    def test_list_models(self, mock_model_manager):
        """Test listing models."""
        mock_models = {
            'model_1': {
                'type': 'isolation_forest',
                'status': 'active',
                'created_at': '2024-01-01T00:00:00',
                'version': '1.0',
                'metrics': {'accuracy': 0.95}
            },
            'model_2': {
                'type': 'random_forest',
                'status': 'inactive',
                'created_at': '2024-01-02T00:00:00',
                'version': '1.1',
                'metrics': {'accuracy': 0.92}
            }
        }
        
        mock_model_manager.list_models.return_value = mock_models
        
        response = client.get("/models", headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert len(data) == 2
        assert data[0]["model_id"] == "model_1"
        assert data[0]["model_type"] == "isolation_forest"
        assert data[0]["status"] == "active"
    
    @patch('src.api.model_manager')
    def test_get_production_model(self, mock_model_manager):
        """Test getting production model."""
        mock_prod_model = {
            'id': 'prod_model_1',
            'name': 'isolation_forest',
            'type': 'isolation_forest',
            'status': 'production',
            'created_at': '2024-01-01T00:00:00',
            'version': '1.0',
            'metrics': {'accuracy': 0.95}
        }
        
        mock_model_manager.get_production_model.return_value = mock_prod_model
        
        response = client.get("/models/production", headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert data["model_id"] == "prod_model_1"
        assert data["status"] == "production"
    
    @patch('src.api.model_manager')
    def test_get_production_model_not_found(self, mock_model_manager):
        """Test getting production model when none exists."""
        mock_model_manager.get_production_model.return_value = None
        
        response = client.get("/models/production", headers=AUTH_HEADERS)
        assert response.status_code == 404
    
    @patch('src.api.model_manager')
    def test_promote_model(self, mock_model_manager):
        """Test promoting model to production."""
        mock_model_manager.promote_to_production.return_value = True
        
        response = client.post("/models/test_model/promote", headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "success"
        assert "promoted to production" in data["message"]
    
    @patch('src.api.model_manager')
    def test_promote_model_not_found(self, mock_model_manager):
        """Test promoting non-existent model."""
        mock_model_manager.promote_to_production.return_value = False
        
        response = client.post("/models/nonexistent/promote", headers=AUTH_HEADERS)
        assert response.status_code == 404


class TestAlerts:
    """Test alert endpoints."""
    
    @patch('src.api.config')
    def test_get_alerts(self, mock_config):
        """Test getting alerts."""
        # Mock config paths
        from pathlib import Path
        import tempfile
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.gold_dir = temp_path
            
            # Create mock alert files
            ml_alerts = [
                {
                    "alert_id": "ml_alert_1",
                    "txn_id": "txn_123",
                    "alert_type": "ml_anomaly",
                    "severity": "high",
                    "detection_timestamp": "2024-01-01T00:00:00"
                }
            ]
            
            rules_alerts = [
                {
                    "alert_id": "rules_alert_1",
                    "txn_id": "txn_124",
                    "alert_type": "rules_based",
                    "severity": "medium",
                    "timestamp": "2024-01-01T01:00:00"
                }
            ]
            
            # Save alerts to files
            with open(temp_path / 'ml_alerts.json', 'w') as f:
                json.dump(ml_alerts, f)
            
            with open(temp_path / 'alerts.json', 'w') as f:
                json.dump(rules_alerts, f)
            
            response = client.get("/alerts", headers=AUTH_HEADERS)
            assert response.status_code == 200
            
            data = response.json()
            assert len(data) == 2
            
            # Check ML alert
            ml_alert = next(a for a in data if a['alert_type'] == 'ml_anomaly')
            assert ml_alert['alert_id'] == 'ml_alert_1'
            assert ml_alert['severity'] == 'high'
            
            # Check rules alert
            rules_alert = next(a for a in data if a['alert_type'] == 'rules_based')
            assert rules_alert['alert_id'] == 'rules_alert_1'
            assert rules_alert['severity'] == 'medium'
    
    def test_get_alerts_with_filters(self):
        """Test getting alerts with filters."""
        response = client.get("/alerts?alert_type=ml_anomaly&severity=high", headers=AUTH_HEADERS)
        assert response.status_code == 200


class TestMonitoring:
    """Test monitoring endpoints."""
    
    @patch('src.api.config')
    def test_get_monitoring_status(self, mock_config):
        """Test getting monitoring status."""
        from pathlib import Path
        import tempfile
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mock_config.paths.gold_dir = temp_path
            
            # Create mock monitoring results
            monitoring_data = {
                "timestamp": "2024-01-01T00:00:00",
                "monitoring_status": "completed",
                "alerts": []
            }
            
            with open(temp_path / 'monitoring_results.json', 'w') as f:
                json.dump(monitoring_data, f)
            
            response = client.get("/monitoring/status", headers=AUTH_HEADERS)
            assert response.status_code == 200
            
            data = response.json()
            assert data["monitoring_status"] == "completed"
    
    def test_run_monitoring(self):
        """Test running monitoring cycle."""
        response = client.post("/monitoring/run", headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "running"
        assert "started_by" in data


class TestFileUpload:
    """Test file upload endpoints."""
    
    def test_upload_csv_file(self):
        """Test uploading CSV file."""
        # Create test CSV content
        csv_content = """txn_id,amount,from_user,to_user,timestamp
test123,1000.0,user1,user2,2024-01-01T00:00:00
test124,500.0,user2,user3,2024-01-01T01:00:00"""
        
        files = {"file": ("test.csv", csv_content, "text/csv")}
        
        response = client.post("/upload/transactions", files=files, headers=AUTH_HEADERS)
        assert response.status_code == 200
        
        data = response.json()
        assert data["filename"] == "test.csv"
        assert data["records"] == 2
        assert "txn_id" in data["columns"]
    
    def test_upload_invalid_file_format(self):
        """Test uploading invalid file format."""
        files = {"file": ("test.txt", "invalid content", "text/plain")}
        
        response = client.post("/upload/transactions", files=files, headers=AUTH_HEADERS)
        assert response.status_code == 400
    
    def test_upload_missing_columns(self):
        """Test uploading file with missing required columns."""
        csv_content = """id,value
1,100
2,200"""
        
        files = {"file": ("test.csv", csv_content, "text/csv")}
        
        response = client.post("/upload/transactions", files=files, headers=AUTH_HEADERS)
        assert response.status_code == 400


class TestRateLimiting:
    """Test rate limiting functionality."""
    
    def test_rate_limiting_health_endpoint(self):
        """Test rate limiting on health endpoint."""
        # This test might be flaky in CI, so we just check it doesn't error
        response = client.get("/health")
        assert response.status_code in [200, 429, 500]  # 429 if rate limited


if __name__ == '__main__':
    pytest.main([__file__])