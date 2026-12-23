
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent


# Dataset directory
DATA_DIR = BASE_DIR / "data"


# Dataset file
DATA_PATH = DATA_DIR / "titanic.csv"


# Saved model directory
MODEL_DIR = BASE_DIR / "models" / "saved_models"


# Application title
APP_TITLE = "Titanic Analytics & Machine Learning"


# Application icon
APP_ICON = "🚢"


# Dataset target columns
CLASSIFICATION_TARGET = "survived"

REGRESSION_TARGET = "fare"


# Create required directories if they do not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
