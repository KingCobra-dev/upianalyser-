#!/bin/bash

# BigUPI AuditLens Deployment Script
# This script sets up and deploys the entire system using Docker Compose

set -e  # Exit on any error

echo "🚀 Starting BigUPI AuditLens Deployment..."

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    print_status "Checking Docker installation..."
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_success "Docker and Docker Compose are installed"
}

# Check if .env file exists
check_env_file() {
    print_status "Checking environment configuration..."
    if [ ! -f .env ]; then
        print_warning ".env file not found. Creating from template..."
        cp env.example .env
        print_warning "Please edit .env file with your configuration before running again."
        print_warning "Important: Change UPI_SECRET_KEY and database passwords!"
        exit 1
    fi
    print_success "Environment configuration found"
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."
    
    directories=("data/bronze" "data/silver" "data/gold" "data/uploads" "logs" "models/registry" "nginx" "prometheus" "grafana/dashboards" "grafana/datasources" "sql")
    
    for dir in "${directories[@]}"; do
        mkdir -p "$dir"
        print_status "Created directory: $dir"
    done
    
    print_success "All directories created"
}

# Generate SSL certificates (self-signed for development)
generate_ssl_certs() {
    print_status "Generating SSL certificates..."
    
    if [ ! -d "nginx/ssl" ]; then
        mkdir -p nginx/ssl
    fi
    
    if [ ! -f "nginx/ssl/cert.pem" ]; then
        openssl req -x509 -newkey rsa:4096 -keyout nginx/ssl/key.pem -out nginx/ssl/cert.pem -days 365 -nodes \
            -subj "/C=US/ST=State/L=City/O=Organization/OU=OrgUnit/CN=localhost"
        print_success "SSL certificates generated"
    else
        print_status "SSL certificates already exist"
    fi
}

# Create Nginx configuration
create_nginx_config() {
    print_status "Creating Nginx configuration..."
    
    cat > nginx/nginx.conf << 'EOF'
events {
    worker_connections 1024;
}

http {
    upstream api {
        server api:8000;
    }
    
    upstream dashboard {
        server dashboard:8501;
    }
    
    server {
        listen 80;
        server_name localhost;
        
        # Redirect HTTP to HTTPS
        return 301 https://$server_name$request_uri;
    }
    
    server {
        listen 443 ssl;
        server_name localhost;
        
        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        
        # API endpoints
        location /api/ {
            proxy_pass http://api/;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
        
        # Dashboard
        location / {
            proxy_pass http://dashboard/;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # WebSocket support for Streamlit
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection "upgrade";
        }
        
        # Health check endpoint
        location /health {
            proxy_pass http://api/health;
            proxy_set_header Host $host;
        }
    }
}
EOF
    
    print_success "Nginx configuration created"
}

# Create Prometheus configuration
create_prometheus_config() {
    print_status "Creating Prometheus configuration..."
    
    cat > prometheus/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  # - "first_rules.yml"
  # - "second_rules.yml"

scrape_configs:
  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']

  - job_name: 'upi-analyzer-api'
    static_configs:
      - targets: ['api:8000']
    metrics_path: '/metrics'
    scrape_interval: 30s

  - job_name: 'node-exporter'
    static_configs:
      - targets: ['node-exporter:9100']
EOF
    
    print_success "Prometheus configuration created"
}

# Create database initialization script
create_db_init() {
    print_status "Creating database initialization script..."
    
    cat > sql/init.sql << 'EOF'
-- BigUPI AuditLens Database Initialization
-- Create necessary tables for future database integration

-- Users table for authentication
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Audit log table
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    action VARCHAR(100) NOT NULL,
    resource VARCHAR(100),
    details JSONB,
    ip_address INET,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Model registry table
CREATE TABLE IF NOT EXISTS model_registry (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_type VARCHAR(50) NOT NULL,
    version VARCHAR(20) NOT NULL,
    is_production BOOLEAN DEFAULT FALSE,
    metrics JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    created_by INTEGER REFERENCES users(id)
);

-- Alerts table
CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    alert_type VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    message TEXT NOT NULL,
    transaction_id VARCHAR(100),
    details JSONB,
    status VARCHAR(20) DEFAULT 'open',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP,
    resolved_by INTEGER REFERENCES users(id)
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp ON audit_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_log_user_id ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(created_at);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_model_registry_production ON model_registry(is_production);

-- Insert default admin user (password: admin123)
INSERT INTO users (username, email, password_hash) 
VALUES ('admin', 'admin@company.com', '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewstFOAPVNe1Eim.')
ON CONFLICT (username) DO NOTHING;

COMMIT;
EOF
    
    print_success "Database initialization script created"
}

# Build and start services
deploy_services() {
    print_status "Building and starting services..."
    
    # Pull latest images
    docker-compose pull
    
    # Build custom images
    docker-compose build --no-cache
    
    # Start services
    docker-compose up -d
    
    print_success "Services started successfully"
}

# Wait for services to be ready
wait_for_services() {
    print_status "Waiting for services to be ready..."
    
    # Wait for API
    print_status "Waiting for API service..."
    timeout=60
    while [ $timeout -gt 0 ]; do
        if curl -s http://localhost:8000/health >/dev/null 2>&1; then
            print_success "API service is ready"
            break
        fi
        sleep 2
        timeout=$((timeout-2))
    done
    
    if [ $timeout -le 0 ]; then
        print_error "API service failed to start within 60 seconds"
        exit 1
    fi
    
    # Wait for Dashboard
    print_status "Waiting for Dashboard service..."
    timeout=60
    while [ $timeout -gt 0 ]; do
        if curl -s http://localhost:8501 >/dev/null 2>&1; then
            print_success "Dashboard service is ready"
            break
        fi
        sleep 2
        timeout=$((timeout-2))
    done
    
    if [ $timeout -le 0 ]; then
        print_error "Dashboard service failed to start within 60 seconds"
        exit 1
    fi
}

# Run initial data setup
setup_initial_data() {
    print_status "Setting up initial data..."
    
    # Run data simulation
    docker-compose exec api python src/simulate_data.py
    
    # Run ETL pipeline
    docker-compose exec api python src/etl_pipeline.py
    
    # Run fraud detection
    docker-compose exec api python src/fraud_model.py
    
    print_success "Initial data setup completed"
}

# Display deployment information
show_deployment_info() {
    print_success "🎉 BigUPI AuditLens deployed successfully!"
    echo ""
    echo "Access your services:"
    echo "📊 Dashboard: http://localhost:8501"
    echo "🔗 API Documentation: http://localhost:8000/docs"
    echo "🏥 Health Check: http://localhost:8000/health"
    echo "📈 Prometheus: http://localhost:9090"
    echo "📊 Grafana: http://localhost:3000 (admin/admin123)"
    echo ""
    echo "HTTPS Access (with self-signed certificates):"
    echo "🔒 Dashboard: https://localhost"
    echo "🔒 API: https://localhost/api"
    echo ""
    echo "Useful commands:"
    echo "  View logs: docker-compose logs -f [service_name]"
    echo "  Stop services: docker-compose down"
    echo "  Restart services: docker-compose restart"
    echo "  Update services: docker-compose pull && docker-compose up -d"
    echo ""
    print_warning "Note: Change default passwords in production!"
}

# Main deployment flow
main() {
    echo "🕵️ BigUPI AuditLens - Fraud Detection System"
    echo "=============================================="
    echo ""
    
    check_docker
    check_env_file
    create_directories
    generate_ssl_certs
    create_nginx_config
    create_prometheus_config
    create_db_init
    deploy_services
    wait_for_services
    setup_initial_data
    show_deployment_info
}

# Handle script arguments
case "${1:-deploy}" in
    deploy)
        main
        ;;
    down)
        print_status "Stopping all services..."
        docker-compose down
        print_success "All services stopped"
        ;;
    clean)
        print_status "Stopping and removing all containers, networks, and volumes..."
        docker-compose down -v --remove-orphans
        docker system prune -f
        print_success "Cleanup completed"
        ;;
    logs)
        docker-compose logs -f "${2:-}"
        ;;
    restart)
        print_status "Restarting services..."
        docker-compose restart "${2:-}"
        print_success "Services restarted"
        ;;
    update)
        print_status "Updating services..."
        docker-compose pull
        docker-compose up -d
        print_success "Services updated"
        ;;
    *)
        echo "Usage: $0 {deploy|down|clean|logs|restart|update}"
        echo ""
        echo "Commands:"
        echo "  deploy  - Deploy the complete system (default)"
        echo "  down    - Stop all services"
        echo "  clean   - Stop services and clean up all data"
        echo "  logs    - View logs (optionally specify service name)"
        echo "  restart - Restart services (optionally specify service name)"
        echo "  update  - Update and restart services"
        exit 1
        ;;
esac