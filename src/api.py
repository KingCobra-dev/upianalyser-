"""
FastAPI REST API for BigUPI AuditLens.
Provides endpoints for fraud detection, model management, and system monitoring.
"""

from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks, UploadFile, File
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
import pandas as pd
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
import jwt
import hashlib
import io
import asyncio
from contextlib import asynccontextmanager

# Import our modules
from config import get_config, setup_logging
from validation import DataValidator, TransactionSchema
from enhanced_ml_models import EnhancedFraudDetector, ModelVersionManager
from monitoring import run_monitoring_cycle, SystemHealthMonitor, DataDriftDetector
from exceptions import ValidationError, ModelError, MonitoringError

# Load configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'api')

# Initialize components
validator = DataValidator()
fraud_detector = EnhancedFraudDetector()
model_manager = ModelVersionManager()
health_monitor = SystemHealthMonitor()
drift_detector = DataDriftDetector()

# Security
security = HTTPBearer()


# Pydantic models for API
class TransactionRequest(BaseModel):
    """Single transaction for fraud detection."""
    txn_id: str = Field(..., description="Transaction ID")
    amount: float = Field(..., gt=0, description="Transaction amount")
    from_user: str = Field(..., description="Sender user ID")
    to_user: str = Field(..., description="Recipient user ID")
    timestamp: str = Field(..., description="Transaction timestamp")
    location: Optional[str] = Field(None, description="Transaction location")
    device_id: Optional[str] = Field(None, description="Device ID")


class BatchTransactionRequest(BaseModel):
    """Batch transactions for fraud detection."""
    transactions: List[TransactionRequest] = Field(..., description="List of transactions")


class FraudDetectionResponse(BaseModel):
    """Fraud detection response."""
    transaction_id: str
    is_fraud: bool
    fraud_score: float
    confidence: str
    model_used: str
    rules_triggered: List[str]
    processing_time_ms: float


class BatchFraudDetectionResponse(BaseModel):
    """Batch fraud detection response."""
    results: List[FraudDetectionResponse]
    summary: Dict[str, Any]
    processing_time_ms: float


class SystemHealthResponse(BaseModel):
    """System health response."""
    status: str
    timestamp: str
    data_freshness_hours: float
    pipeline_status: str
    data_quality_score: float
    anomaly_rate: float
    error_count: int
    alert_count: int


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_id: str
    model_type: str
    status: str
    created_at: str
    version: str
    metrics: Dict[str, float]


class AlertResponse(BaseModel):
    """Alert response."""
    alert_id: str
    alert_type: str
    severity: str
    message: str
    timestamp: str
    transaction_id: Optional[str]
    details: Dict[str, Any]


# Authentication and authorization
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify JWT token."""
    try:
        payload = jwt.decode(
            credentials.credentials,
            config.api.secret_key,
            algorithms=[config.api.algorithm]
        )
        username = payload.get("sub")
        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials"
            )
        return username
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials"
        )


async def get_current_user(username: str = Depends(verify_token)):
    """Get current authenticated user."""
    return {"username": username}


# Rate limiting middleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)


# Application lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    logger.info("Starting BigUPI AuditLens API...")
    
    # Startup: Load models, check system health
    try:
        fraud_detector.load_production_model()
        logger.info("Production model loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load production model: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down BigUPI AuditLens API...")


# Create FastAPI app
app = FastAPI(
    title="BigUPI AuditLens API",
    description="Fraud Detection and Audit API for UPI Transactions",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Add rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "service": "BigUPI AuditLens API",
        "version": "2.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
        "endpoints": [
            "/fraud/detect",
            "/fraud/batch",
            "/health",
            "/models",
            "/alerts",
            "/monitoring"
        ]
    }


# Health check endpoint
@app.get("/health", response_model=SystemHealthResponse, tags=["Health"])
@limiter.limit("10/minute")
async def health_check(request):
    """Get system health status."""
    try:
        health_metrics = health_monitor.get_system_health()
        
        return SystemHealthResponse(
            status="healthy" if health_metrics.pipeline_status == "healthy" else "degraded",
            timestamp=health_metrics.timestamp,
            data_freshness_hours=health_metrics.data_freshness_hours,
            pipeline_status=health_metrics.pipeline_status,
            data_quality_score=health_metrics.data_quality_score,
            anomaly_rate=health_metrics.anomaly_rate,
            error_count=health_metrics.error_count,
            alert_count=health_metrics.alert_count
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


# Fraud detection endpoints
@app.post("/fraud/detect", response_model=FraudDetectionResponse, tags=["Fraud Detection"])
@limiter.limit("100/minute")
async def detect_fraud(
    request,
    transaction: TransactionRequest,
    user: dict = Depends(get_current_user)
):
    """Detect fraud in a single transaction."""
    start_time = datetime.now()
    
    try:
        # Validate transaction
        transaction_dict = transaction.dict()
        validation_result = validator.validate_transaction(transaction_dict)
        
        if not validation_result['valid']:
            raise HTTPException(
                status_code=400,
                detail=f"Transaction validation failed: {validation_result['errors']}"
            )
        
        # Convert to DataFrame for processing
        df = pd.DataFrame([transaction_dict])
        
        # Prepare features
        features_df = fraud_detector.prepare_features(df)
        
        # Get production model for predictions
        prod_model = model_manager.get_production_model()
        model_name = prod_model['name'] if prod_model else 'isolation_forest'
        
        # Make prediction
        predictions, scores = fraud_detector.predict_anomalies(features_df, model_name)
        
        # Calculate confidence
        score = scores[0]
        prediction = predictions[0]
        is_fraud = prediction == -1
        
        if score < -0.5:
            confidence = 'high'
        elif score < 0:
            confidence = 'medium'
        else:
            confidence = 'low'
        
        # Check rules (simplified)
        rules_triggered = []
        if transaction.amount > config.rules.high_amount_threshold:
            rules_triggered.append("high_amount")
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return FraudDetectionResponse(
            transaction_id=transaction.txn_id,
            is_fraud=is_fraud,
            fraud_score=float(score),
            confidence=confidence,
            model_used=model_name,
            rules_triggered=rules_triggered,
            processing_time_ms=processing_time
        )
        
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ModelError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {e}")
    except Exception as e:
        logger.error(f"Fraud detection failed: {e}")
        raise HTTPException(status_code=500, detail="Fraud detection failed")


@app.post("/fraud/batch", response_model=BatchFraudDetectionResponse, tags=["Fraud Detection"])
@limiter.limit("10/minute")
async def detect_fraud_batch(
    request,
    batch_request: BatchTransactionRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user)
):
    """Detect fraud in batch transactions."""
    start_time = datetime.now()
    
    try:
        transactions = [t.dict() for t in batch_request.transactions]
        
        # Validate all transactions
        validation_errors = []
        valid_transactions = []
        
        for i, transaction in enumerate(transactions):
            validation_result = validator.validate_transaction(transaction)
            if validation_result['valid']:
                valid_transactions.append(transaction)
            else:
                validation_errors.append(f"Transaction {i}: {validation_result['errors']}")
        
        if validation_errors:
            raise HTTPException(
                status_code=400,
                detail=f"Validation errors: {'; '.join(validation_errors)}"
            )
        
        # Process valid transactions
        df = pd.DataFrame(valid_transactions)
        features_df = fraud_detector.prepare_features(df)
        
        # Get production model
        prod_model = model_manager.get_production_model()
        model_name = prod_model['name'] if prod_model else 'isolation_forest'
        
        # Make predictions
        predictions, scores = fraud_detector.predict_anomalies(features_df, model_name)
        
        # Process results
        results = []
        fraud_count = 0
        
        for i, (transaction, prediction, score) in enumerate(zip(valid_transactions, predictions, scores)):
            is_fraud = prediction == -1
            if is_fraud:
                fraud_count += 1
            
            confidence = 'high' if score < -0.5 else 'medium' if score < 0 else 'low'
            
            rules_triggered = []
            if transaction['amount'] > config.rules.high_amount_threshold:
                rules_triggered.append("high_amount")
            
            results.append(FraudDetectionResponse(
                transaction_id=transaction['txn_id'],
                is_fraud=is_fraud,
                fraud_score=float(score),
                confidence=confidence,
                model_used=model_name,
                rules_triggered=rules_triggered,
                processing_time_ms=0  # Will be set after total processing
            ))
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Update processing time for all results
        for result in results:
            result.processing_time_ms = processing_time / len(results)
        
        summary = {
            "total_transactions": len(valid_transactions),
            "fraud_detected": fraud_count,
            "fraud_rate": fraud_count / len(valid_transactions) if valid_transactions else 0,
            "model_used": model_name,
            "avg_processing_time_ms": processing_time / len(valid_transactions) if valid_transactions else 0
        }
        
        # Background task: save results if needed
        background_tasks.add_task(log_batch_detection, summary, user['username'])
        
        return BatchFraudDetectionResponse(
            results=results,
            summary=summary,
            processing_time_ms=processing_time
        )
        
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch fraud detection failed: {e}")
        raise HTTPException(status_code=500, detail="Batch fraud detection failed")


# Model management endpoints
@app.get("/models", response_model=List[ModelInfoResponse], tags=["Models"])
async def list_models(user: dict = Depends(get_current_user)):
    """List all available models."""
    try:
        models = model_manager.list_models()
        
        model_list = []
        for model_id, model_info in models.items():
            model_list.append(ModelInfoResponse(
                model_id=model_id,
                model_type=model_info['type'],
                status=model_info['status'],
                created_at=model_info['created_at'],
                version=model_info.get('version', 'N/A'),
                metrics=model_info.get('metrics', {})
            ))
        
        return model_list
        
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail="Failed to list models")


@app.get("/models/production", response_model=ModelInfoResponse, tags=["Models"])
async def get_production_model(user: dict = Depends(get_current_user)):
    """Get current production model information."""
    try:
        prod_model = model_manager.get_production_model()
        
        if not prod_model:
            raise HTTPException(status_code=404, detail="No production model found")
        
        return ModelInfoResponse(
            model_id=prod_model['id'],
            model_type=prod_model['type'],
            status=prod_model['status'],
            created_at=prod_model['created_at'],
            version=prod_model.get('version', 'N/A'),
            metrics=prod_model.get('metrics', {})
        )
        
    except Exception as e:
        logger.error(f"Failed to get production model: {e}")
        raise HTTPException(status_code=500, detail="Failed to get production model")


@app.post("/models/{model_id}/promote", tags=["Models"])
async def promote_model(
    model_id: str,
    user: dict = Depends(get_current_user)
):
    """Promote a model to production."""
    try:
        success = model_manager.promote_to_production(model_id)
        
        if not success:
            raise HTTPException(status_code=404, detail="Model not found")
        
        return {"message": f"Model {model_id} promoted to production", "status": "success"}
        
    except Exception as e:
        logger.error(f"Failed to promote model: {e}")
        raise HTTPException(status_code=500, detail="Failed to promote model")


# Alert endpoints
@app.get("/alerts", response_model=List[AlertResponse], tags=["Alerts"])
async def get_alerts(
    alert_type: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = 100,
    user: dict = Depends(get_current_user)
):
    """Get system alerts."""
    try:
        alerts = []
        
        # Load ML alerts
        ml_alerts_path = config.paths.gold_dir / 'ml_alerts.json'
        if ml_alerts_path.exists():
            with open(ml_alerts_path, 'r') as f:
                ml_alerts = json.load(f)
                
            for alert in ml_alerts:
                if alert_type and alert.get('alert_type') != alert_type:
                    continue
                if severity and alert.get('severity') != severity:
                    continue
                
                alerts.append(AlertResponse(
                    alert_id=alert.get('alert_id', 'unknown'),
                    alert_type=alert.get('alert_type', 'ml_anomaly'),
                    severity=alert.get('severity', 'medium'),
                    message=f"ML anomaly detected for transaction {alert.get('txn_id')}",
                    timestamp=alert.get('detection_timestamp', datetime.now().isoformat()),
                    transaction_id=alert.get('txn_id'),
                    details=alert
                ))
        
        # Load rules alerts
        rules_alerts_path = config.paths.gold_dir / 'alerts.json'
        if rules_alerts_path.exists():
            with open(rules_alerts_path, 'r') as f:
                rules_alerts = json.load(f)
                
            for alert in rules_alerts:
                if alert_type and alert.get('alert_type') != alert_type:
                    continue
                if severity and alert.get('severity') != severity:
                    continue
                
                alerts.append(AlertResponse(
                    alert_id=alert.get('alert_id', 'unknown'),
                    alert_type=alert.get('alert_type', 'rules_based'),
                    severity=alert.get('severity', 'medium'),
                    message=f"Rules violation for transaction {alert.get('txn_id')}",
                    timestamp=alert.get('timestamp', datetime.now().isoformat()),
                    transaction_id=alert.get('txn_id'),
                    details=alert
                ))
        
        # Sort by timestamp and limit
        alerts.sort(key=lambda x: x.timestamp, reverse=True)
        return alerts[:limit]
        
    except Exception as e:
        logger.error(f"Failed to get alerts: {e}")
        raise HTTPException(status_code=500, detail="Failed to get alerts")


# Monitoring endpoints
@app.get("/monitoring/status", tags=["Monitoring"])
async def get_monitoring_status(user: dict = Depends(get_current_user)):
    """Get monitoring status."""
    try:
        monitoring_path = config.paths.gold_dir / 'monitoring_results.json'
        
        if monitoring_path.exists():
            with open(monitoring_path, 'r') as f:
                monitoring_data = json.load(f)
            return monitoring_data
        else:
            return {"status": "no_monitoring_data", "message": "No monitoring data available"}
            
    except Exception as e:
        logger.error(f"Failed to get monitoring status: {e}")
        raise HTTPException(status_code=500, detail="Failed to get monitoring status")


@app.post("/monitoring/run", tags=["Monitoring"])
async def run_monitoring(
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user)
):
    """Run monitoring cycle."""
    try:
        # Run monitoring in background
        background_tasks.add_task(background_monitoring_cycle)
        
        return {
            "message": "Monitoring cycle started",
            "status": "running",
            "started_by": user['username'],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to start monitoring: {e}")
        raise HTTPException(status_code=500, detail="Failed to start monitoring")


# File upload endpoint
@app.post("/upload/transactions", tags=["Data Upload"])
async def upload_transactions(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user)
):
    """Upload transaction file for processing."""
    try:
        if not file.filename.endswith(('.csv', '.xlsx', '.json')):
            raise HTTPException(
                status_code=400,
                detail="Unsupported file format. Use CSV, Excel, or JSON."
            )
        
        # Read file content
        content = await file.read()
        
        # Process based on file type
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(io.BytesIO(content))
        else:  # JSON
            data = json.loads(content.decode('utf-8'))
            df = pd.DataFrame(data)
        
        # Validate required columns
        required_columns = ['txn_id', 'amount', 'from_user', 'to_user', 'timestamp']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {', '.join(missing_columns)}"
            )
        
        # Save uploaded file
        upload_dir = config.paths.data_dir / 'uploads'
        upload_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        saved_path = upload_dir / f"upload_{timestamp}_{file.filename}"
        
        df.to_parquet(saved_path, index=False)
        
        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "records": len(df),
            "columns": list(df.columns),
            "saved_path": str(saved_path),
            "uploaded_by": user['username'],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"File upload failed: {e}")


# Background tasks
async def background_monitoring_cycle():
    """Run monitoring cycle in background."""
    try:
        logger.info("Starting background monitoring cycle")
        results = run_monitoring_cycle()
        logger.info("Background monitoring cycle completed")
        return results
    except Exception as e:
        logger.error(f"Background monitoring cycle failed: {e}")


async def log_batch_detection(summary: dict, username: str):
    """Log batch detection results."""
    try:
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "user": username,
            "operation": "batch_fraud_detection",
            "summary": summary
        }
        
        log_path = config.paths.logs_dir / 'api_operations.log'
        with open(log_path, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
            
    except Exception as e:
        logger.error(f"Failed to log batch detection: {e}")


# Authentication endpoints
@app.post("/auth/token", tags=["Authentication"])
async def login(username: str, password: str):
    """Get access token (simplified authentication)."""
    # In production, verify against a proper user database
    if username == "admin" and password == "admin123":  # Change this!
        token_data = {
            "sub": username,
            "exp": datetime.utcnow() + timedelta(minutes=config.api.access_token_expire_minutes)
        }
        token = jwt.encode(token_data, config.api.secret_key, algorithm=config.api.algorithm)
        
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": config.api.access_token_expire_minutes * 60
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password"
        )


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting BigUPI AuditLens API on {config.api.host}:{config.api.port}")
    
    uvicorn.run(
        "api:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.debug,
        log_level="info"
    )