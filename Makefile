.PHONY: install test lint demo

install:
	pip install -e ".[app,dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

demo:
	tumorseg demo-data --out demo/data
	tumorseg run --config configs/demo.yaml --data demo/data --work demo/work --out demo/run
