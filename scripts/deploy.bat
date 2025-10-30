@echo off
REM BigUPI AuditLens Deployment Script for Windows
REM This script sets up and deploys the entire system using Docker Compose

setlocal enabledelayedexpansion

echo 🚀 Starting BigUPI AuditLens Deployment...

REM Check if Docker is installed
echo [INFO] Checking Docker installation...
docker --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not installed. Please install Docker Desktop first.
    pause
    exit /b 1
)

docker-compose --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Compose is not installed. Please install Docker Compose first.
    pause
    exit /b 1
)

echo [SUCCESS] Docker and Docker Compose are installed

REM Check if .env file exists
echo [INFO] Checking environment configuration...
if not exist .env (
    echo [WARNING] .env file not found. Creating from template...
    copy env.example .env
    echo [WARNING] Please edit .env file with your configuration before running again.
    echo [WARNING] Important: Change UPI_SECRET_KEY and database passwords!
    pause
    exit /b 1
)
echo [SUCCESS] Environment configuration found

REM Create necessary directories
echo [INFO] Creating necessary directories...
for %%d in (data\bronze data\silver data\gold data\uploads logs models\registry nginx prometheus grafana\dashboards grafana\datasources sql) do (
    if not exist "%%d" mkdir "%%d"
    echo [INFO] Created directory: %%d
)
echo [SUCCESS] All directories created

REM Create Nginx configuration
echo [INFO] Creating Nginx configuration...
if not exist nginx\nginx.conf (
    (
        echo events {
        echo     worker_connections 1024;
        echo }
        echo.
        echo http {
        echo     upstream api {
        echo         server api:8000;
        echo     }
        echo.    
        echo     upstream dashboard {
        echo         server dashboard:8501;
        echo     }
        echo.    
        echo     server {
        echo         listen 80;
        echo         server_name localhost;
        echo.        
        echo         location /api/ {
        echo             proxy_pass http://api/;
        echo             proxy_set_header Host $host;
        echo             proxy_set_header X-Real-IP $remote_addr;
        echo             proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        echo             proxy_set_header X-Forwarded-Proto $scheme;
        echo         }
        echo.        
        echo         location / {
        echo             proxy_pass http://dashboard/;
        echo             proxy_set_header Host $host;
        echo             proxy_set_header X-Real-IP $remote_addr;
        echo             proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        echo             proxy_set_header X-Forwarded-Proto $scheme;
        echo.            
        echo             proxy_http_version 1.1;
        echo             proxy_set_header Upgrade $http_upgrade;
        echo             proxy_set_header Connection "upgrade";
        echo         }
        echo.        
        echo         location /health {
        echo             proxy_pass http://api/health;
        echo             proxy_set_header Host $host;
        echo         }
        echo     }
        echo }
    ) > nginx\nginx.conf
    echo [SUCCESS] Nginx configuration created
)

REM Create Prometheus configuration
echo [INFO] Creating Prometheus configuration...
if not exist prometheus\prometheus.yml (
    (
        echo global:
        echo   scrape_interval: 15s
        echo   evaluation_interval: 15s
        echo.
        echo rule_files:
        echo.
        echo scrape_configs:
        echo   - job_name: 'prometheus'
        echo     static_configs:
        echo       - targets: ['localhost:9090']
        echo.
        echo   - job_name: 'upi-analyzer-api'
        echo     static_configs:
        echo       - targets: ['api:8000']
        echo     metrics_path: '/metrics'
        echo     scrape_interval: 30s
    ) > prometheus\prometheus.yml
    echo [SUCCESS] Prometheus configuration created
)

REM Create database initialization script
echo [INFO] Creating database initialization script...
if not exist sql\init.sql (
    (
        echo -- BigUPI AuditLens Database Initialization
        echo CREATE TABLE IF NOT EXISTS users (
        echo     id SERIAL PRIMARY KEY,
        echo     username VARCHAR(50^) UNIQUE NOT NULL,
        echo     email VARCHAR(100^) UNIQUE NOT NULL,
        echo     password_hash VARCHAR(255^) NOT NULL,
        echo     is_active BOOLEAN DEFAULT TRUE,
        echo     created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        echo     updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        echo ^);
        echo.
        echo CREATE TABLE IF NOT EXISTS audit_log (
        echo     id SERIAL PRIMARY KEY,
        echo     user_id INTEGER REFERENCES users(id^),
        echo     action VARCHAR(100^) NOT NULL,
        echo     resource VARCHAR(100^),
        echo     details JSONB,
        echo     ip_address INET,
        echo     timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        echo ^);
        echo.
        echo INSERT INTO users (username, email, password_hash^) 
        echo VALUES ('admin', 'admin@company.com', '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewstFOAPVNe1Eim.'
        echo ON CONFLICT (username^) DO NOTHING;
        echo.
        echo COMMIT;
    ) > sql\init.sql
    echo [SUCCESS] Database initialization script created
)

REM Handle command line arguments
set COMMAND=%1
if "%COMMAND%"=="" set COMMAND=deploy

if "%COMMAND%"=="deploy" goto deploy
if "%COMMAND%"=="down" goto down
if "%COMMAND%"=="clean" goto clean
if "%COMMAND%"=="logs" goto logs
if "%COMMAND%"=="restart" goto restart
if "%COMMAND%"=="update" goto update
goto usage

:deploy
echo [INFO] Building and starting services...
docker-compose pull
docker-compose build --no-cache
docker-compose up -d

echo [INFO] Waiting for services to be ready...
timeout /t 30 /nobreak >nul

echo [INFO] Setting up initial data...
docker-compose exec api python src/simulate_data.py
docker-compose exec api python src/etl_pipeline.py
docker-compose exec api python src/fraud_model.py

echo [SUCCESS] 🎉 BigUPI AuditLens deployed successfully!
echo.
echo Access your services:
echo 📊 Dashboard: http://localhost:8501
echo 🔗 API Documentation: http://localhost:8000/docs
echo 🏥 Health Check: http://localhost:8000/health
echo 📈 Prometheus: http://localhost:9090
echo 📊 Grafana: http://localhost:3000 (admin/admin123)
echo.
echo Useful commands:
echo   View logs: docker-compose logs -f [service_name]
echo   Stop services: docker-compose down
echo   Restart services: docker-compose restart
echo   Update services: docker-compose pull ^&^& docker-compose up -d
echo.
echo [WARNING] Note: Change default passwords in production!
goto end

:down
echo [INFO] Stopping all services...
docker-compose down
echo [SUCCESS] All services stopped
goto end

:clean
echo [INFO] Stopping and removing all containers, networks, and volumes...
docker-compose down -v --remove-orphans
docker system prune -f
echo [SUCCESS] Cleanup completed
goto end

:logs
docker-compose logs -f %2
goto end

:restart
echo [INFO] Restarting services...
docker-compose restart %2
echo [SUCCESS] Services restarted
goto end

:update
echo [INFO] Updating services...
docker-compose pull
docker-compose up -d
echo [SUCCESS] Services updated
goto end

:usage
echo Usage: %0 {deploy^|down^|clean^|logs^|restart^|update}
echo.
echo Commands:
echo   deploy  - Deploy the complete system (default)
echo   down    - Stop all services
echo   clean   - Stop services and clean up all data
echo   logs    - View logs (optionally specify service name)
echo   restart - Restart services (optionally specify service name)
echo   update  - Update and restart services
goto end

:end
pause