.DEFAULT_GOAL := help
.PHONY: help install format check test services services-down eval-data

-include .env
POSTGRES_PORT ?= 5432
TEST_DATABASE_ADMIN_URL ?= postgresql://postgres:$(POSTGRES_PASSWORD)@localhost:$(POSTGRES_PORT)/postgres
TEST_REDIS_URL ?= redis://localhost:6379/15
TEST_QDRANT_URL ?= http://localhost:6333
export TEST_DATABASE_ADMIN_URL TEST_REDIS_URL TEST_QDRANT_URL

CUAD_URL := https://github.com/TheAtticusProject/cuad/raw/main/data.zip
CUAD_SHA256 := f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a
CUAD_ZIP := evals/data/cuad_data.zip

help:
	@echo "install        install dependencies from uv.lock"
	@echo "format         format and auto-fix lint findings"
	@echo "check          everything CI runs: format, lint, import rules, types, tests, coverage"
	@echo "test           tests only (integration tests need 'make services')"
	@echo "services       start PostgreSQL, Redis and Qdrant from compose.yaml"
	@echo "services-down  stop them (data volumes are kept)"
	@echo "eval-data      download and verify the CUAD dataset for evals/"

install:
	uv sync --locked

format:
	uv run ruff format .
	uv run ruff check --fix .

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run lint-imports
	uv run mypy
	uv run coverage run -m pytest
	uv run coverage report

test:
	uv run pytest

services:
	docker compose up --detach --wait postgres redis qdrant

services-down:
	docker compose stop postgres redis qdrant

eval-data: $(CUAD_ZIP)

$(CUAD_ZIP):
	mkdir -p $(@D)
	curl --fail --location --retry 3 --output $@.part $(CUAD_URL)
	echo "$(CUAD_SHA256)  $@.part" | sha256sum --check --quiet
	mv $@.part $@
