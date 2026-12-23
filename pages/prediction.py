
import streamlit as st
import pandas as pd
import joblib

from config import MODEL_DIR


# ------------------------------------------------
# LOAD SAVED MODELS
# ------------------------------------------------

@st.cache_resource
def load_saved_models():

    classification_models = joblib.load(
        MODEL_DIR / "classification_models.joblib"
    )

    regression_models = joblib.load(
        MODEL_DIR / "regression_models.joblib"
    )

    return classification_models, regression_models


# ------------------------------------------------
# PASSENGER INPUT
# ------------------------------------------------

def get_passenger_input(include_fare=True):

    st.subheader("Enter Passenger Information")

    col1, col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0
        )

        sibsp = st.number_input(
            "Siblings/Spouses",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:

        parch = st.number_input(
            "Parents/Children",
            min_value=0,
            max_value=10,
            value=0
        )

        embarked = st.selectbox(
            "Embarkation Port",
            ["S", "C", "Q"]
        )

        alone = st.selectbox(
            "Travelling Alone?",
            [False, True],
            format_func=lambda x: "Yes" if x else "No"
        )

    passenger_data = {
        "pclass": [pclass],
        "sex": [sex],
        "age": [age],
        "sibsp": [sibsp],
        "parch": [parch],
        "embarked": [embarked],
        "alone": [alone]
    }

    if include_fare:

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=32.0
        )

        passenger_data["fare"] = [fare]

    return pd.DataFrame(passenger_data)


# ------------------------------------------------
# MAIN PREDICTION PAGE
# ------------------------------------------------

def show_prediction():

    st.title("Machine Learning Predictions")

    st.write(
        "Use trained machine learning models to predict "
        "passenger survival or ticket fare."
    )

    classification_models, regression_models = (
        load_saved_models()
    )

    problem_type = st.radio(
        "Select Prediction Type",
        ["Classification", "Regression"],
        horizontal=True
    )

    st.divider()

    passenger_data = get_passenger_input(
        include_fare=(problem_type == "Classification")
    )

    st.divider()

    if problem_type == "Classification":

        st.subheader("Survival Prediction")

        model_name = st.selectbox(
            "Select Classification Model",
            list(classification_models.keys())
        )

        if st.button("Predict Survival", type="primary"):

            model = classification_models[model_name]

            prediction = model.predict(passenger_data)[0]

            probability = model.predict_proba(
                passenger_data
            )[0]

            if prediction == 1:

                st.success(
                    "Prediction: Passenger may survive."
                )

            else:

                st.error(
                    "Prediction: Passenger may not survive."
                )

            st.metric(
                "Survival Probability",
                f"{probability[1] * 100:.2f}%"
            )

    else:

        st.subheader("Ticket Fare Prediction")

        model_name = st.selectbox(
            "Select Regression Model",
            list(regression_models.keys())
        )

        if st.button("Predict Fare", type="primary"):

            model = regression_models[model_name]

            predicted_fare = model.predict(
                passenger_data
            )[0]

            st.success(
                f"Predicted Ticket Fare: ${predicted_fare:.2f}"
            )


if __name__ == "__main__":

    show_prediction()
