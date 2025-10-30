# BigUPI AuditLens Development Makefile
# Run 'make help' to see available commands

.PHONY: help install install-dev clean test test-unit test-integration test-api test-ml lint format type-check security-check docs run-dashboard run-api run-etl docker-build docker-run docker-stop monitoring setup-env

# Default target
help: ## Show this help message
	@echo "BigUPI AuditLens - Available Commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# Installation
install: ## Install production dependencies
	pip install -e .

install-dev: ## Install development dependencies
	pip install -e ".[dev,monitoring,api]"
	pre-commit install

# Environment setup
setup-env: ## Set up development environment
	@echo "Setting up development environment..."
	python -m venv venv
	@echo "Virtual environment created. Activate with:"
	@echo "  Windows: venv\\Scripts\\activate"
	@echo "  Linux/Mac: source venv/bin/activate"
	@echo "Then run: make install-dev"

# Cleaning
clean: ## Clean build artifacts and cache files
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

# Testing
test: ## Run all tests
	pytest

test-unit: ## Run unit tests only
	pytest -m "unit"

test-integration: ## Run integration tests only
	pytest -m "integration"

test-api: ## Run API tests only
	pytest -m "api"

test-ml: ## Run ML model tests only
	pytest -m "ml"

test-coverage: ## Run tests with coverage report
	pytest --cov=src --cov-report=html --cov-report=term-missing

# Code Quality
lint: ## Run all linting checks
	flake8 src/
	bandit -r src/
	interrogate src/

format: ## Format code with black and isort
	black src/
	isort src/

format-check: ## Check code formatting without making changes
	black --check src/
	isort --check-only src/

type-check: ## Run type checking with mypy
	mypy src/

security-check: ## Run security checks
	bandit -r src/

pre-commit: ## Run all pre-commit hooks
	pre-commit run --all-files

quality: ## Run all quality checks
	make format-check
	make lint
	make type-check
	make security-check

# Application Running
run-dashboard: ## Start Streamlit dashboard
	streamlit run src/dashboard_app.py

run-api: ## Start FastAPI server
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

run-etl: ## Run ETL pipeline
	python src/etl_pipeline.py

run-fraud-detection: ## Run fraud detection
	python src/fraud_model.py

# Data operations
generate-data: ## Generate sample data
	python src/simulate_data.py

# Docker operations
docker-build: ## Build Docker image
	docker build -t bigupi-auditlens .

docker-run: ## Run application in Docker
	docker-compose up -d

docker-stop: ## Stop Docker containers
	docker-compose down

docker-logs: ## View Docker logs
	docker-compose logs -f

docker-clean: ## Clean Docker images and containers
	docker-compose down -v
	docker system prune -f

# Monitoring
monitoring-up: ## Start monitoring services (Prometheus/Grafana)
	docker-compose -f docker-compose.monitoring.yml up -d

monitoring-down: ## Stop monitoring services
	docker-compose -f docker-compose.monitoring.yml down

# Documentation
docs: ## Generate documentation
	@echo "Generating documentation..."
	interrogate --generate-badge .
	@echo "Documentation badge generated."

docs-serve: ## Serve documentation locally
	@echo "Documentation available in README.md"

# Development workflow
dev-setup: ## Complete development setup
	make setup-env
	@echo "Please activate virtual environment and run:"
	@echo "make install-dev && make pre-commit"

dev-test: ## Development testing workflow
	make format
	make lint
	make type-check
	make test

# CI/CD helpers
ci-install: ## Install dependencies for CI
	pip install -e ".[dev,monitoring,api]"

ci-test: ## Run CI test suite
	make quality
	make test-coverage

# Database operations (if needed)
db-migrate: ## Run database migrations (placeholder)
	@echo "No database migrations configured yet"

db-seed: ## Seed database with sample data
	python src/simulate_data.py

# Performance testing
perf-test: ## Run performance tests
	@echo "Performance tests not yet implemented"

# Deployment
deploy-staging: ## Deploy to staging environment
	@echo "Staging deployment not configured"

deploy-prod: ## Deploy to production environment
	@echo "Production deployment not configured"

# Utilities
check-deps: ## Check for dependency updates
	pip list --outdated

requirements: ## Generate requirements.txt from current environment
	pip freeze > requirements-generated.txt
	@echo "Generated requirements-generated.txt"

# Git hooks
hooks-install: ## Install git hooks
	pre-commit install
	pre-commit install --hook-type commit-msg

hooks-run: ## Run pre-commit hooks on all files
	pre-commit run --all-files

# Quick start for new developers
quickstart: ## Quick setup for new developers
	@echo "🚀 BigUPI AuditLens Quick Start"
	@echo "1. Setting up environment..."
	make setup-env
	@echo ""
	@echo "2. Next steps:"
	@echo "   - Activate virtual environment:"
	@echo "     Windows: venv\\Scripts\\activate"
	@echo "     Linux/Mac: source venv/bin/activate"
	@echo ""
	@echo "   - Install dependencies:"
	@echo "     make install-dev"
	@echo ""
	@echo "   - Run tests:"
	@echo "     make test"
	@echo ""
	@echo "   - Start dashboard:"
	@echo "     make run-dashboard"
	@echo ""
	@echo "   - Start API:"
	@echo "     make run-api"