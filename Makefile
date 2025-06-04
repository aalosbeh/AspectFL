.PHONY: install test clean run

install:
	pip install -e .

test:
	python -m unittest discover -s tests

run:
	python experiments/run_experiments.py

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
	find . -name "*.pyc" -delete
