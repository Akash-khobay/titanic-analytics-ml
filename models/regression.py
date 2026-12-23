
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ------------------------------------------------
# FEATURE CONFIGURATION
# ------------------------------------------------

FEATURES = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "embarked",
    "alone"
]

TARGET = "fare"


# ------------------------------------------------
# CREATE PREPROCESSING PIPELINE
# ------------------------------------------------

def create_preprocessor():

    numerical_features = [
        "pclass",
        "age",
        "sibsp",
        "parch"
    ]

    categorical_features = [
        "sex",
        "embarked",
        "alone"
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# ------------------------------------------------
# CREATE REGRESSION MODELS
# ------------------------------------------------

def get_regression_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

    }

    return models


# ------------------------------------------------
# TRAIN AND EVALUATE MODELS
# ------------------------------------------------

def train_regression_models(df):

    data = df[FEATURES + [TARGET]].dropna(
        subset=[TARGET]
    )

    X = data[FEATURES]

    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    models = get_regression_models()

    trained_models = {}

    results = []

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("regressor", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        mse = mean_squared_error(
            y_test,
            predictions
        )

        rmse = mse ** 0.5

        r2 = r2_score(
            y_test,
            predictions
        )

        trained_models[model_name] = pipeline

        results.append({

            "Model": model_name,

            "MAE": round(mae, 2),

            "MSE": round(mse, 2),

            "RMSE": round(rmse, 2),

            "R2 Score": round(r2, 4)

        })

    results_df = pd.DataFrame(results)

    return trained_models, results_df


# ------------------------------------------------
# TESTING
# ------------------------------------------------

if __name__ == "__main__":

    from preprocessing.data_loader import load_data
    from preprocessing.data_cleaning import clean_data

    df = load_data()

    cleaned_df = clean_data(df)

    trained_models, results = train_regression_models(
        cleaned_df
    )

    print("\nREGRESSION MODEL PERFORMANCE")

    print(results.to_string(index=False))
