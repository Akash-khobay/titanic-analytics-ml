
import streamlit as st


def show_overview(df):

    """
    Display the main overview of the Titanic dataset.
    """

    # Page heading
    st.title("Titanic Analytics Dashboard")

    st.write(
        "Explore passenger information and survival statistics "
        "from the Titanic dataset."
    )

    # Calculate important statistics
    total_passengers = len(df)

    total_survivors = df["survived"].sum()

    total_deaths = total_passengers - total_survivors

    survival_rate = (total_survivors / total_passengers) * 100

    average_age = df["age"].mean()

    average_fare = df["fare"].mean()

    # Display section heading
    st.subheader("Key Performance Indicators")

    # Create three columns for metrics
    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            label="Total Passengers",
            value=f"{total_passengers:,}"
        )

    with col2:

        st.metric(
            label="Total Survivors",
            value=f"{total_survivors:,}"
        )

    with col3:

        st.metric(
            label="Total Deaths",
            value=f"{total_deaths:,}"
        )

    # Second row of metrics
    col4, col5, col6 = st.columns(3)

    with col4:

        st.metric(
            label="Survival Rate",
            value=f"{survival_rate:.2f}%"
        )

    with col5:

        st.metric(
            label="Average Age",
            value=f"{average_age:.2f} years"
        )

    with col6:

        st.metric(
            label="Average Fare",
            value=f"${average_fare:.2f}"
        )

    # Dataset preview
    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # Dataset dimensions
    st.write(
        f"Dataset contains **{df.shape[0]} rows** "
        f"and **{df.shape[1]} columns**."
    )
