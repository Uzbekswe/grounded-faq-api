.PHONY: install check test run demo data-validate data-prepare data-index data-rebuild data-evaluate docker-build

install:
	uv sync --all-groups

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

test:
	uv run pytest --cov-fail-under=90

run:
	uv run grounded-faq-api

demo:
	bash scripts/demo.sh

data-validate:
	uv run grounded-faq-index validate data/demo/faqs.jsonl

data-prepare:
	uv run grounded-faq-index prepare data/demo/source.jsonl --output data/demo/faqs.jsonl

data-index:
	uv run grounded-faq-index build --input data/demo/faqs.jsonl

data-rebuild:
	uv run grounded-faq-index rebuild --input data/demo/faqs.jsonl

data-evaluate:
	uv run grounded-faq-index evaluate data/demo/eval.json

docker-build:
	docker build -t grounded-faq-api:local .
