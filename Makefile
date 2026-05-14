.PHONY: install clean train infer serve test lint

PYTHON ?= python
PIP ?= pip

install:
	$(PIP) install -e ".[dev,api,tensorboard]"

clean:
	rm -rf data/processed/*
	rm -rf checkpoints/*.pth checkpoints/*.pkl
	rm -rf logs/*.log runs/

train:
	$(PYTHON) scripts/train.py --config configs/train.yaml

infer:
	$(PYTHON) scripts/infer.py --config configs/train.yaml

serve:
	$(PYTHON) scripts/serve.py --config configs/train.yaml --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

lint:
	ruff check src/ scripts/ tests/
