VENV=.venv
PYTHON=$(VENV)/bin/python
PIP=$(VENV)/bin/pip

.PHONY: help venv install run evaluate train predict clean

help:
	@echo "Make targets: venv, install, run, evaluate, train, predict, clean"

venv:
	python3 -m venv $(VENV)
	@echo "Created virtualenv at $(VENV)"

install: venv
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt

run:
	$(PYTHON) app/app.py

evaluate:
	cd src && ../$(PYTHON) evaluate.py

train:
	$(PYTHON) src/train.py

predict:
	python -c "from src.predict import predict_waste; print(predict_waste('dataset/test/paper/paper283.jpg'))"

clean:
	rm -rf $(VENV) .ipynb_checkpoints
