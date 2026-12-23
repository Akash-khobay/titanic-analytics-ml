
import streamlit as st

from config import APP_TITLE, APP_ICON

from pages.dashboard import show_dashboard
from pages.prediction import show_prediction


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide"
)


def main():

    st.title("🚢 Titanic Analytics & Machine Learning")

    st.write(
        "An interactive application to explore Titanic "
        "passenger data and build machine learning models."
    )

    st.sidebar.title("Navigation")

    selected_page = st.sidebar.radio(
        "Select Section",
        [
            "Home",
            "Analytics Dashboard",
            "Machine Learning"
        ]
    )

    if selected_page == "Home":

        st.header("Welcome!")

        st.markdown(
            """
            ### Project Overview

            This application provides two major functionalities:

            **1. Analytics Dashboard**
            - Explore passenger information.
            - Analyze survival statistics.
            - Visualize passenger demographics.
            - Apply interactive filters.

            **2. Machine Learning**
            - Classification models.
            - Regression models.
            - Passenger survival prediction.
            - Ticket fare prediction.
            """
        )

        st.info(
            "Select an option from the sidebar to get started."
        )

    elif selected_page == "Analytics Dashboard":

        show_dashboard()

    elif selected_page == "Machine Learning":

        show_prediction()


if __name__ == "__main__":

    main()
