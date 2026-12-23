
import joblib

from config import MODEL_DIR

from preprocessing.data_loader import load_data
from preprocessing.data_cleaning import clean_data

from models.classification import train_classification_models
from models.regression import train_regression_models


# ------------------------------------------------
# LOAD AND CLEAN DATA
# ------------------------------------------------

df = load_data()

cleaned_df = clean_data(df)


# ------------------------------------------------
# TRAIN CLASSIFICATION MODELS
# ------------------------------------------------

print("\nTraining Classification Models...")

classification_models, classification_results = (
    train_classification_models(cleaned_df)
)


# Save classification models
classification_path = (
    MODEL_DIR / "classification_models.joblib"
)

joblib.dump(
    classification_models,
    classification_path
)


# ------------------------------------------------
# TRAIN REGRESSION MODELS
# ------------------------------------------------

print("\nTraining Regression Models...")

regression_models, regression_results = (
    train_regression_models(cleaned_df)
)


# Save regression models
regression_path = (
    MODEL_DIR / "regression_models.joblib"
)

joblib.dump(
    regression_models,
    regression_path
)


# ------------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------------

print("\nCLASSIFICATION RESULTS")

print(classification_results.to_string(index=False))

print("\nREGRESSION RESULTS")

print(regression_results.to_string(index=False))


print("\n======================================")
print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY")
print("======================================")

print("\nSaved Files:")

print(classification_path)

print(regression_path)
