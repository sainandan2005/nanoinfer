# nanoinfer developer tasks. `make help` lists them.
PY ?= python
MODEL ?= smollm2-135m
MODEL_DIR ?= models/$(MODEL)

.PHONY: help install install-dev download serve generate test test-real lint format bench plots info parity policy quantize clean

help:
	@echo "install      install runtime dependencies (editable)"
	@echo "install-dev  install dev dependencies (pytest, ruff)"
	@echo "download     fetch the default checkpoint into $(MODEL_DIR)"
	@echo "serve        run the OpenAI-compatible server on :8000"
	@echo "generate     one-shot generation (PROMPT='...')"
	@echo "test         run the offline test suite"
	@echo "test-real    run the real-checkpoint test (needs models/$(MODEL))"
	@echo "lint         ruff check"
	@echo "format       ruff format + check --fix"
	@echo "bench        full benchmark sweep -> bench/results + bench/plots"
	@echo "plots        regenerate plots from the committed CSVs"
	@echo "parity       compare the tokenizer against the reference implementation"
	@echo "policy       A/B the per-phase BLAS thread policy"
	@echo "quantize     measure int8 weight-only accuracy and CPU speed"
	@echo "info         show model + KV cache sizing for this machine"
	@echo "clean        remove caches and build artefacts"

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]"

download:
	$(PY) -m nanoinfer.cli download $(MODEL) --out models

serve:
	$(PY) -m nanoinfer.cli serve --model-dir $(MODEL_DIR)

generate:
	$(PY) -m nanoinfer.cli generate --model-dir $(MODEL_DIR) --prompt "$(PROMPT)"

test:
	$(PY) -m pytest -q

test-real:
	NANOINFER_MODEL_DIR=$(MODEL_DIR) $(PY) -m pytest -q -m real_model

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format nanoinfer tests bench
	$(PY) -m ruff check . --fix

bench:
	$(PY) bench/run_sweep.py --model-dir $(MODEL_DIR) --repeat 3

plots:
	$(PY) bench/plot.py

PARITY_MAX ?= 0

parity:
	$(PY) bench/diagnostics/tokenizer_parity.py \
		--tokenizer-json $(MODEL_DIR)/tokenizer.json --max-mismatches $(PARITY_MAX)

policy:
	$(PY) bench/diagnostics/blas_policy.py --model-dir $(MODEL_DIR)

quantize:
	$(PY) bench/diagnostics/quantization.py --model-dir $(MODEL_DIR)

info:
	$(PY) -m nanoinfer.cli info --model-dir $(MODEL_DIR)

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
