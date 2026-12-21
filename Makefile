.PHONY: install lint test eval demo run up down

install:
	pip install -e ".[dev]"

lint:
	ruff check . && mypy aml evals tests

test:
	pytest -q

eval:
	python -m evals.run_eval

demo:
	aml demo

run:
	uvicorn aml.main:app --reload

up:
	docker compose up --build -d

down:
	docker compose down -v
