.PHONY: data features train evaluate test lint all

data:
	uv run python -m src.data.download
	uv run python -m src.data.load

features:
	uv run python -m src.features.build

train:
	uv run python -m src.models.train

evaluate:
	uv run python -m src.evaluation.final

test:
	uv run pytest -q

lint:
	uv run ruff check .

all: data features train evaluate
