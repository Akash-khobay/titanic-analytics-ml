
import streamlit as st

from preprocessing.data_loader import load_data
from preprocessing.data_cleaning import clean_data

from dashboard.overview import show_overview
from dashboard.visualizations import show_visualizations
from dashboard.filters import apply_filters


def show_dashboard():

    """
    Main function to display the Titanic analytics dashboard.
    """

    # Sidebar heading
    st.sidebar.title("Titanic Analytics")

    # Load dataset
    df = load_data()

    # Clean dataset
    cleaned_df = clean_data(df)

    # Apply interactive filters
    filtered_df = apply_filters(cleaned_df)

    # Check whether filtered data is available
    if filtered_df.empty:

        st.warning(
            "No passengers found for the selected filters. "
            "Please change your filter selections."
        )

        return

    # Display dashboard overview
    show_overview(filtered_df)

    st.divider()

    # Display charts and visualizations
    show_visualizations(filtered_df)
