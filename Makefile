.PHONY: install check lint test demo docker-test

install:
	pip install -e ".[dev,analysis]"

lint:
	ruff check src tests
	ruff format --check src tests

test:
	pytest

check: lint test

demo:
	capylab demo --out runs/demo

docker-test:
	docker pull python:3.11-slim
	pytest -m docker
