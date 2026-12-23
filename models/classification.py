
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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
    "fare",
    "embarked",
    "alone"
]

TARGET = "survived"


# ------------------------------------------------
# CREATE PREPROCESSING PIPELINE
# ------------------------------------------------

def create_preprocessor():

    numerical_features = [
        "pclass",
        "age",
        "sibsp",
        "parch",
        "fare"
    ]

    categorical_features = [
        "sex",
        "embarked",
        "alone"
    ]

    # Numerical data preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical data preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# ------------------------------------------------
# CREATE CLASSIFICATION MODELS
# ------------------------------------------------

def get_classification_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

    }

    return models


# ------------------------------------------------
# TRAIN AND EVALUATE MODELS
# ------------------------------------------------

def train_classification_models(df):

    # Select input features and target
    data = df[FEATURES + [TARGET]].dropna(subset=[TARGET])

    X = data[FEATURES]
    y = data[TARGET]

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = get_classification_models()

    trained_models = {}

    results = []

    # Train each classification model
    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        # Make predictions
        predictions = pipeline.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Store trained model
        trained_models[model_name] = pipeline

        # Store evaluation results
        results.append({

            "Model": model_name,

            "Accuracy": round(accuracy, 4),

            "Precision": round(precision, 4),

            "Recall": round(recall, 4),

            "F1 Score": round(f1, 4)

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

    trained_models, results = train_classification_models(
        cleaned_df
    )

    print("\nCLASSIFICATION MODEL PERFORMANCE")

    print(results.to_string(index=False))
