.PHONY: install test lint format clean download-data

install:
	pip install -e ".[dev]"
	pre-commit install || true

test:
	pytest tests/ -v

lint:
	ruff check celery/ cli/ api/ scripts/
	mypy celery/ --ignore-missing-imports || true

format:
	black celery/ cli/ api/ scripts/ tests/
	ruff check --fix celery/ cli/ api/ scripts/ || true

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache

download-data:
	python scripts/download_data.py --datasets disprot
