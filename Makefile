.PHONY: install data train experiments test app
install: ; pip install -r requirements.txt
data: ; python scripts/download_data.py
train: ; python scripts/train.py
experiments: ; python scripts/run_experiments.py loso && python scripts/run_experiments.py robust
test: ; python -m pytest -q tests
app: ; python app/server.py
