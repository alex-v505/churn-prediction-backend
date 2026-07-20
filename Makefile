.PHONY: install install-dev download-data train test lint format run docker-build docker-run clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

download-data:
	python scripts/download_data.py

train:
	python scripts/train_model.py

test:
	pytest --cov=src/churn_backend --cov-report=term-missing

lint:
	ruff check src tests
	mypy src

format:
	ruff check --fix src tests
	ruff format src tests

run:
	uvicorn churn_backend.api.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -t churn-prediction-backend:latest .

docker-run:
	docker compose up --build

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
