.PHONY: run data test demo clean
PY ?= python3

run:            ## venv + install + audit/EDA/readiness report  (same as ./run.sh)
	./run.sh

data:           ## regenerate the synthetic stand-in dataset
	$(PY) -m doomscroll generate

test:
	$(PY) -m unittest discover -s tests -v

demo:           ## smoke-test the classifier template on SIMULATED data
	$(PY) -m doomscroll demo

clean:
	rm -rf .venv outputs/demo outputs/model
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
