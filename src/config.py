import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH_RELATIVE = "../models/waste_classifier.keras"
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, MODEL_PATH_RELATIVE))
CLASS_NAMES_PATH = os.path.join(MODELS_DIR, "class_names.json")
TEMPERATURE_PATH = os.path.join(MODELS_DIR, "temperature.json")
