# 🕵️ BigUPI AuditLens: Advanced Fraud Detection & Audit System

BigUPI AuditLens is a comprehensive fraud detection and audit system for UPI (Unified Payments Interface) transactions. It combines rule-based detection, machine learning anomaly detection, real-time monitoring, and interactive dashboards to provide enterprise-grade fraud detection capabilities.

## 🌟 Features

### Core Capabilities
- **Multi-Algorithm ML Detection**: Isolation Forest, One-Class SVM, Local Outlier Factor, Random Forest, XGBoost
- **Rules-Based Detection**: Configurable business rules for known fraud patterns
- **Real-Time Monitoring**: Data drift detection, system health monitoring, automated alerting
- **Interactive Dashboard**: Streamlit-based dashboard with advanced visualizations
- **REST API**: FastAPI-based API with authentication, rate limiting, and comprehensive endpoints
- **Model Management**: Model versioning, evaluation, and production deployment
- **Data Quality**: Comprehensive data validation and quality checks

### Enterprise Features
- **Scalable Architecture**: Docker-based deployment with microservices
- **Monitoring & Alerting**: Prometheus metrics, Grafana dashboards, email alerts
- **Security**: JWT authentication, rate limiting, input validation
- **Configuration Management**: Environment-based configuration with validation
- **Comprehensive Testing**: Unit tests, integration tests, API tests
- **Documentation**: API documentation, user guides, deployment guides

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │───▶│  ETL Pipeline   │───▶│  Gold Layer     │
│                 │    │                 │    │  (Features)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐             │
│   Streamlit     │◀───│   ML Models     │◀────────────┘
│   Dashboard     │    │   (Multiple)    │
└─────────────────┘    └─────────────────┘
                                │
┌─────────────────┐    ┌─────────────────┐
│   FastAPI       │◀───│   Monitoring    │
│   REST API      │    │   & Alerting    │
└─────────────────┘    └─────────────────┘
```

### Data Flow

1. **Bronze Layer**: Raw transaction and bug log data
2. **Silver Layer**: Cleaned and validated data
3. **Gold Layer**: Feature-engineered data ready for ML
4. **ML Processing**: Multiple algorithms for fraud detection
5. **Monitoring**: Continuous system health and data drift monitoring
6. **Alerting**: Real-time alerts via email and dashboard
7. **API**: RESTful endpoints for integration
8. **Dashboard**: Interactive visualization and management

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.8+ (for local development)
- 8GB+ RAM recommended
- 10GB+ disk space

### 1. Clone and Setup

```bash
git clone <repository-url>
cd upianalyser

# Copy environment template
cp env.example .env

# Edit configuration (IMPORTANT!)
# Change UPI_SECRET_KEY and database passwords
nano .env
```

### 2. Deploy with Docker (Recommended)

```bash
# Linux/Mac
chmod +x scripts/deploy.sh
./scripts/deploy.sh

# Windows
scripts\deploy.bat
```

### 3. Access Services

- **Dashboard**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin123)

### 4. Manual Setup (Development)

```bash
# Install dependencies
pip install -r requirements.txt

# Run data simulation
python src/simulate_data.py

# Run ETL pipeline
python src/etl_pipeline.py

# Run fraud detection
python src/fraud_model.py

# Start API
uvicorn src.api:app --reload

# Start dashboard (in another terminal)
streamlit run src/dashboard_enhanced.py
```

## 📊 Usage Guide

### Dashboard Usage

1. **Overview**: System metrics, transaction volume, alert distribution
2. **Analytics**: Geographic analysis, financial patterns, temporal analysis
3. **Alerts**: Manage and investigate fraud alerts
4. **ML Models**: Model performance, registry management
5. **Monitoring**: System health, drift detection results
6. **Data Explorer**: Raw data inspection and analysis
7. **Upload & Audit**: Upload external files for fraud detection

### API Usage

#### Authentication
```bash
# Get access token
curl -X POST "http://localhost:8000/auth/token" \
     -d "username=admin&password=admin123"

# Use token in requests
curl -H "Authorization: Bearer <token>" \
     "http://localhost:8000/models"
```

#### Fraud Detection
```bash
# Single transaction
curl -X POST "http://localhost:8000/fraud/detect" \
     -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{
       "txn_id": "TXN123",
       "amount": 50000,
       "from_user": "user1",
       "to_user": "user2",
       "timestamp": "2024-01-01T10:00:00"
     }'

# Batch detection
curl -X POST "http://localhost:8000/fraud/batch" \
     -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{
       "transactions": [...]
     }'
```

#### Model Management
```bash
# List models
curl -H "Authorization: Bearer <token>" \
     "http://localhost:8000/models"

# Get production model
curl -H "Authorization: Bearer <token>" \
     "http://localhost:8000/models/production"

# Promote model
curl -X POST -H "Authorization: Bearer <token>" \
     "http://localhost:8000/models/{model_id}/promote"
```

## ⚙️ Configuration

### Environment Variables

Key configuration options in `.env`:

```bash
# Application
UPI_ENVIRONMENT=production
UPI_SECRET_KEY=your-secure-secret-key-32-chars

# ML Parameters
UPI_ML_CONTAMINATION=0.1
UPI_ANOMALY_THRESHOLD=-0.5

# Rules Configuration
UPI_RULES_HIGH_AMOUNT=50000.0
UPI_RULES_MAX_TXN_HOUR=10

# Monitoring
UPI_DATA_FRESHNESS_THRESHOLD=24.0
UPI_DATA_QUALITY_THRESHOLD=0.8
UPI_DRIFT_THRESHOLD=0.3

# SMTP for Alerts
UPI_SMTP_ENABLED=true
UPI_SMTP_HOST=smtp.gmail.com
UPI_SMTP_USERNAME=your-email@gmail.com
UPI_SMTP_PASSWORD=your-app-password
UPI_ALERT_RECIPIENTS=admin@company.com
```

### Model Configuration

Configure ML models in `src/config.py`:

```python
@dataclass
class MLConfig:
    isolation_forest_contamination: float = 0.1
    isolation_forest_n_estimators: int = 100
    feature_columns: list = field(default_factory=lambda: [
        'amount', 'txn_frequency', 'geo_switch_count', 'error_code_count'
    ])
```

## 🧪 Testing

### Run Tests

```bash
# All tests
pytest

# With coverage
pytest --cov=src

# Specific test file
pytest src/tests/test_api.py

# Verbose output
pytest -v
```

### Test Coverage

The system includes:
- Unit tests for all core modules
- Integration tests for ETL pipeline
- API endpoint tests
- ML model tests
- Monitoring system tests

## 📈 Monitoring & Observability

### Health Monitoring

- **System Health**: Data freshness, pipeline status, quality scores
- **Data Drift**: Statistical drift detection between training and current data
- **Performance**: Processing times, error rates, throughput
- **Alerts**: Automated email notifications for anomalies

### Metrics Collection

- **Prometheus**: System metrics, API metrics, custom business metrics
- **Grafana**: Pre-configured dashboards for visualization
- **Logging**: Structured logging with configurable levels

### Alert Types

1. **Data Quality**: Low quality scores, missing data
2. **System Health**: Pipeline failures, high error rates
3. **Data Drift**: Significant changes in data distribution
4. **Fraud Detection**: High anomaly rates, suspicious patterns

## 🔧 Development

### Project Structure

```
upianalyser/
├── src/                    # Source code
│   ├── api.py             # FastAPI application
│   ├── config.py          # Configuration management
│   ├── dashboard_enhanced.py # Streamlit dashboard
│   ├── enhanced_ml_models.py # ML infrastructure
│   ├── etl_pipeline.py    # Data processing
│   ├── exceptions.py      # Custom exceptions
│   ├── fraud_model.py     # Fraud detection
│   ├── monitoring.py      # System monitoring
│   ├── rules_engine.py    # Business rules
│   ├── simulate_data.py   # Data generation
│   ├── validation.py      # Data validation
│   └── tests/             # Test suite
├── data/                  # Data storage
│   ├── bronze/           # Raw data
│   ├── silver/           # Cleaned data
│   └── gold/             # Feature-engineered data
├── scripts/              # Deployment scripts
├── nginx/                # Nginx configuration
├── prometheus/           # Prometheus configuration
├── grafana/              # Grafana dashboards
├── Dockerfile            # Container definition
├── docker-compose.yml    # Multi-service deployment
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

### Adding New Features

1. **New ML Model**: Add to `enhanced_ml_models.py`
2. **New Rule**: Add to `rules_engine.py`
3. **New API Endpoint**: Add to `api.py`
4. **New Dashboard Page**: Add to `dashboard_enhanced.py`
5. **New Monitor**: Add to `monitoring.py`

### Code Quality

```bash
# Format code
black src/

# Lint code
flake8 src/

# Type checking
mypy src/

# Sort imports
isort src/
```

## 🐳 Deployment

### Docker Deployment

The system is designed for containerized deployment:

```bash
# Production deployment
./scripts/deploy.sh

# Development deployment
docker-compose -f docker-compose.dev.yml up

# Scale services
docker-compose up --scale api=3 --scale monitoring=2
```

### Kubernetes Deployment

For Kubernetes deployment, see `k8s/` directory:

```bash
kubectl apply -f k8s/
```

### Cloud Deployment

- **AWS**: Use ECS/EKS with RDS and ElastiCache
- **GCP**: Use GKE with Cloud SQL and Memorystore
- **Azure**: Use AKS with Azure SQL and Redis Cache

## 🔒 Security

### Security Features

- **Authentication**: JWT-based with configurable expiration
- **Rate Limiting**: Configurable per-endpoint rate limits
- **Input Validation**: Pydantic schemas for all inputs
- **SQL Injection Prevention**: Parameterized queries
- **HTTPS**: SSL/TLS encryption support
- **Secrets Management**: Environment-based configuration

### Security Best Practices

1. **Change Default Passwords**: Update all default credentials
2. **Use Strong Secrets**: Generate secure JWT secrets
3. **Enable HTTPS**: Use proper SSL certificates in production
4. **Network Security**: Use firewalls and VPNs
5. **Regular Updates**: Keep dependencies updated
6. **Access Control**: Implement proper user roles

## 📝 API Reference

### Endpoints

#### Fraud Detection
- `POST /fraud/detect` - Single transaction detection
- `POST /fraud/batch` - Batch transaction detection

#### Model Management
- `GET /models` - List all models
- `GET /models/production` - Get production model
- `POST /models/{id}/promote` - Promote model to production

#### Monitoring
- `GET /health` - System health check
- `GET /monitoring/status` - Monitoring status
- `POST /monitoring/run` - Run monitoring cycle

#### Alerts
- `GET /alerts` - Get system alerts
- `GET /alerts?type=ml_anomaly` - Filter alerts by type

#### Data Upload
- `POST /upload/transactions` - Upload transaction file

### Authentication
All endpoints (except `/health` and `/`) require JWT authentication:

```bash
Authorization: Bearer <jwt_token>
```

### Error Responses

The API returns structured error responses:

```json
{
  "detail": "Error message",
  "status_code": 400,
  "timestamp": "2024-01-01T10:00:00Z"
}
```

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Run quality checks
5. Submit pull request

### Code Standards

- **Python**: Follow PEP 8
- **Docstrings**: Use Google style
- **Type Hints**: Add type annotations
- **Tests**: Maintain >90% coverage
- **Commits**: Use conventional commits

## 📞 Support

### Troubleshooting

#### Common Issues

1. **Docker Issues**: Check Docker Desktop is running
2. **Port Conflicts**: Ensure ports 8000, 8501 are free
3. **Memory Issues**: Increase Docker memory limit
4. **SSL Issues**: Use self-signed certs for development

#### Log Locations

- **API Logs**: `logs/api.log`
- **Dashboard Logs**: `logs/dashboard.log`
- **ETL Logs**: `logs/etl_pipeline.log`
- **Monitoring Logs**: `logs/monitoring.log`

#### Debug Mode

Enable debug mode in `.env`:

```bash
UPI_DEBUG=True
UPI_LOG_LEVEL=DEBUG
```

### Performance Tuning

1. **Database**: Add proper indexes
2. **Caching**: Configure Redis properly
3. **Model Serving**: Use model caching
4. **API**: Tune rate limits and timeouts
5. **Monitoring**: Adjust check intervals

## 📋 Changelog

### Version 2.0.0 (Current)
- ✅ Enhanced ML infrastructure with multiple algorithms
- ✅ Comprehensive monitoring and alerting system
- ✅ FastAPI REST API with authentication
- ✅ Advanced Streamlit dashboard
- ✅ Docker-based deployment
- ✅ Prometheus/Grafana integration
- ✅ Data validation and quality checks
- ✅ Model versioning and management

### Version 1.0.0 (Previous)
- Basic fraud detection with Isolation Forest
- Simple Streamlit dashboard
- Rules-based detection
- ETL pipeline
- Basic logging

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Scikit-learn**: Machine learning library
- **FastAPI**: Modern web framework
- **Streamlit**: Interactive dashboard framework
- **Docker**: Containerization platform
- **Prometheus/Grafana**: Monitoring stack

---

**BigUPI AuditLens** - Protecting your payments, one transaction at a time. 🛡️