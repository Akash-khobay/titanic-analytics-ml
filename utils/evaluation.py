
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# -----------------------------------------
# CLASSIFICATION EVALUATION
# -----------------------------------------

def evaluate_classification(y_actual, y_predicted):

    results = {

        "Accuracy": round(
            accuracy_score(y_actual, y_predicted), 4
        ),

        "Precision": round(
            precision_score(
                y_actual,
                y_predicted,
                zero_division=0
            ), 4
        ),

        "Recall": round(
            recall_score(
                y_actual,
                y_predicted,
                zero_division=0
            ), 4
        ),

        "F1 Score": round(
            f1_score(
                y_actual,
                y_predicted,
                zero_division=0
            ), 4
        )

    }

    matrix = confusion_matrix(
        y_actual,
        y_predicted
    )

    return results, matrix


# -----------------------------------------
# REGRESSION EVALUATION
# -----------------------------------------

def evaluate_regression(y_actual, y_predicted):

    mse = mean_squared_error(
        y_actual,
        y_predicted
    )

    results = {

        "MAE": round(
            mean_absolute_error(
                y_actual,
                y_predicted
            ), 2
        ),

        "MSE": round(mse, 2),

        "RMSE": round(mse ** 0.5, 2),

        "R2 Score": round(
            r2_score(
                y_actual,
                y_predicted
            ), 4
        )

    }

    return results
