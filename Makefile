.DEFAULT_GOAL := help
.PHONY: help install format check test env up down smoke services services-down eval-data eval

-include .env
POSTGRES_PORT ?= 5432
REDIS_PORT ?= 6379
QDRANT_PORT ?= 6333
TEST_DATABASE_ADMIN_URL ?= postgresql://postgres:$(POSTGRES_PASSWORD)@localhost:$(POSTGRES_PORT)/postgres
TEST_REDIS_URL ?= redis://localhost:$(REDIS_PORT)/15
TEST_QDRANT_URL ?= http://localhost:$(QDRANT_PORT)
# The Compose database already has the roles, with the passwords from .env.
TEST_OWNER_PASSWORD ?= $(CA_OWNER_PASSWORD)
TEST_APP_PASSWORD ?= $(CA_APP_PASSWORD)
export TEST_DATABASE_ADMIN_URL TEST_REDIS_URL TEST_QDRANT_URL TEST_OWNER_PASSWORD TEST_APP_PASSWORD
# A global PYTHONPATH, such as the one a sourced ROS 2 setup sets, would put its
# packages and pytest plugins ahead of the virtual environment's.
unexport PYTHONPATH

CUAD_URL := https://github.com/TheAtticusProject/cuad/raw/main/data.zip
CUAD_SHA256 := f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a
CUAD_ZIP := evals/data/cuad_data.zip
SET ?= test
PROVIDER ?=
CONCURRENCY ?=

help:
	@echo "install        install dependencies from uv.lock"
	@echo "format         format and auto-fix lint findings"
	@echo "check          everything CI runs: format, lint, import rules, types, tests, coverage"
	@echo "test           tests only (integration tests need 'make services')"
	@echo "env            write .env with generated passwords and keys (then add a provider key)"
	@echo "up             build the image and start the whole stack"
	@echo "down           stop the stack (data volumes are kept)"
	@echo "smoke          end-to-end check of the running stack, every component"
	@echo "services       start PostgreSQL, Redis and Qdrant from compose.yaml"
	@echo "services-down  stop them (data volumes are kept)"
	@echo "eval-data      download and verify the CUAD dataset for evals/"
	@echo "eval           run the extraction on CUAD's test set (SET=dev: the development set;"
	@echo "               PROVIDER=anthropic or gemini: that provider instead of LLM_PROVIDER;"
	@echo "               CONCURRENCY=1: one contract at a time, for a low rate limit)"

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

env:
	@test ! -e .env || { echo ".env exists; move it away to generate a new one"; exit 1; }
	sed -e "s|^POSTGRES_PASSWORD=$$|POSTGRES_PASSWORD=$$(openssl rand -hex 24)|" \
	    -e "s|^CA_OWNER_PASSWORD=$$|CA_OWNER_PASSWORD=$$(openssl rand -hex 24)|" \
	    -e "s|^CA_APP_PASSWORD=$$|CA_APP_PASSWORD=$$(openssl rand -hex 24)|" \
	    -e "s|^WEBHOOK_SECRET_KEY=$$|WEBHOOK_SECRET_KEY=$$(openssl rand -base64 32)|" \
	    -e "s|^# WEBHOOK_ALLOW_PRIVATE_URLS=false$$|WEBHOOK_ALLOW_PRIVATE_URLS=true|" \
	    .env.example > .env
	chmod 600 .env
	@echo "Wrote .env. Add OPENAI_API_KEY or GEMINI_API_KEY and set LLM_PROVIDER and EMBEDDING_PROVIDER to match."

up:
	docker compose up --build --detach

down:
	docker compose down

smoke:
	docker compose run --rm smoke

services:
	docker compose up --detach --wait postgres redis qdrant

services-down:
	docker compose stop postgres redis qdrant

eval-data: $(CUAD_ZIP)

eval: $(CUAD_ZIP)
	uv run python -m evals.run extraction --set $(SET)$(if $(PROVIDER), --provider $(PROVIDER))$(if $(CONCURRENCY), --concurrency $(CONCURRENCY))

$(CUAD_ZIP):
	mkdir -p $(@D)
	curl --fail --location --retry 3 --output $@.part $(CUAD_URL)
	echo "$(CUAD_SHA256)  $@.part" | sha256sum --check --quiet
	mv $@.part $@
