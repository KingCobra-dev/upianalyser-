@echo off
REM BigUPI AuditLens Development Helper Script for Windows
REM Usage: dev.bat [command]

if "%1"=="" goto help
if "%1"=="help" goto help
if "%1"=="install" goto install
if "%1"=="install-dev" goto install-dev
if "%1"=="clean" goto clean
if "%1"=="test" goto test
if "%1"=="lint" goto lint
if "%1"=="format" goto format
if "%1"=="type-check" goto type-check
if "%1"=="run-dashboard" goto run-dashboard
if "%1"=="run-api" goto run-api
if "%1"=="run-etl" goto run-etl
if "%1"=="docker-build" goto docker-build
if "%1"=="docker-run" goto docker-run
if "%1"=="docker-stop" goto docker-stop
if "%1"=="setup-env" goto setup-env
if "%1"=="quickstart" goto quickstart
goto invalid

:help
echo BigUPI AuditLens - Windows Development Commands:
echo.
echo   install          Install production dependencies
echo   install-dev      Install development dependencies
echo   setup-env        Set up development environment
echo   clean            Clean build artifacts and cache files
echo   test             Run all tests
echo   lint             Run linting checks
echo   format           Format code with black and isort
echo   type-check       Run type checking with mypy
echo   run-dashboard    Start Streamlit dashboard
echo   run-api          Start FastAPI server
echo   run-etl          Run ETL pipeline
echo   docker-build     Build Docker image
echo   docker-run       Run application in Docker
echo   docker-stop      Stop Docker containers
echo   quickstart       Quick setup for new developers
echo   help             Show this help message
echo.
goto end

:install
echo Installing production dependencies...
pip install -e .
goto end

:install-dev
echo Installing development dependencies...
pip install -e ".[dev,monitoring,api]"
pre-commit install
goto end

:setup-env
echo Setting up development environment...
python -m venv venv
echo Virtual environment created.
echo Activate with: venv\Scripts\activate
echo Then run: dev.bat install-dev
goto end

:clean
echo Cleaning build artifacts and cache files...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist *.egg-info rmdir /s /q *.egg-info
if exist .pytest_cache rmdir /s /q .pytest_cache
if exist .coverage del .coverage
if exist htmlcov rmdir /s /q htmlcov
if exist .mypy_cache rmdir /s /q .mypy_cache
for /d /r . %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d"
for /r . %%f in (*.pyc) do @if exist "%%f" del "%%f"
echo Cleanup complete.
goto end

:test
echo Running all tests...
pytest
goto end

:lint
echo Running linting checks...
flake8 src/
bandit -r src/
interrogate src/
goto end

:format
echo Formatting code...
black src/
isort src/
goto end

:type-check
echo Running type checking...
mypy src/
goto end

:run-dashboard
echo Starting Streamlit dashboard...
streamlit run src/dashboard_app.py
goto end

:run-api
echo Starting FastAPI server...
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
goto end

:run-etl
echo Running ETL pipeline...
python src/etl_pipeline.py
goto end

:docker-build
echo Building Docker image...
docker build -t bigupi-auditlens .
goto end

:docker-run
echo Running application in Docker...
docker-compose up -d
goto end

:docker-stop
echo Stopping Docker containers...
docker-compose down
goto end

:quickstart
echo 🚀 BigUPI AuditLens Quick Start for Windows
echo.
echo 1. Setting up environment...
call :setup-env
echo.
echo 2. Next steps:
echo    - Activate virtual environment: venv\Scripts\activate
echo    - Install dependencies: dev.bat install-dev
echo    - Run tests: dev.bat test
echo    - Start dashboard: dev.bat run-dashboard
echo    - Start API: dev.bat run-api
echo.
goto end

:invalid
echo Invalid command: %1
echo Run 'dev.bat help' to see available commands.
goto end

:end