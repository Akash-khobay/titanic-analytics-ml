
import streamlit as st


def apply_filters(df):

    """
    Apply interactive filters to the Titanic dataset.
    """

    st.sidebar.subheader("Dashboard Filters")

    # Gender filter
    gender_options = df["sex"].dropna().unique().tolist()

    selected_gender = st.sidebar.multiselect(
        "Select Gender",
        options=gender_options,
        default=gender_options
    )

    # Passenger class filter
    class_options = sorted(df["pclass"].dropna().unique().tolist())

    selected_class = st.sidebar.multiselect(
        "Select Passenger Class",
        options=class_options,
        default=class_options
    )

    # Survival status filter
    survival_options = [0, 1]

    selected_survival = st.sidebar.multiselect(
        "Select Survival Status",
        options=survival_options,
        default=survival_options,
        format_func=lambda x: "Survived" if x == 1 else "Not Survived"
    )

    # Apply filters
    filtered_df = df[
        (df["sex"].isin(selected_gender)) &
        (df["pclass"].isin(selected_class)) &
        (df["survived"].isin(selected_survival))
    ]

    return filtered_df
