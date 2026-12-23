
import streamlit as st
import plotly.express as px


def show_visualizations(df):

    """
    Display different visualizations of Titanic dataset.
    """

    st.header("Passenger Data Analysis")

    # --------------------------------
    # 1. Survival Analysis
    # --------------------------------

    st.subheader("1. Passenger Survival Analysis")

    survival_data = (
        df["survived"]
        .value_counts()
        .reset_index()
    )

    survival_data.columns = ["Survival", "Passengers"]

    survival_data["Survival"] = survival_data["Survival"].map({
        0: "Not Survived",
        1: "Survived"
    })

    fig1 = px.bar(
        survival_data,
        x="Survival",
        y="Passengers",
        color="Survival",
        title="Survived vs Not Survived",
        text="Passengers",
        color_discrete_sequence=["#E76F51", "#2A9D8F"]
    )

    st.plotly_chart(fig1, use_container_width=True)


    # --------------------------------
    # 2. Gender-wise Survival Analysis
    # --------------------------------

    st.subheader("2. Gender-wise Survival Analysis")

    gender_data = (
        df.groupby(["sex", "survived"])
        .size()
        .reset_index(name="Passengers")
    )

    gender_data["survived"] = gender_data["survived"].map({
        0: "Not Survived",
        1: "Survived"
    })

    fig2 = px.bar(
        gender_data,
        x="sex",
        y="Passengers",
        color="survived",
        barmode="group",
        title="Survival Based on Gender",
        color_discrete_sequence=["#E76F51", "#2A9D8F"]
    )

    st.plotly_chart(fig2, use_container_width=True)


    # --------------------------------
    # 3. Passenger Class Analysis
    # --------------------------------

    st.subheader("3. Passenger Class Analysis")

    class_data = (
        df.groupby(["pclass", "survived"])
        .size()
        .reset_index(name="Passengers")
    )

    class_data["survived"] = class_data["survived"].map({
        0: "Not Survived",
        1: "Survived"
    })

    fig3 = px.bar(
        class_data,
        x="pclass",
        y="Passengers",
        color="survived",
        barmode="group",
        title="Survival Based on Passenger Class",
        labels={
            "pclass": "Passenger Class",
            "Passengers": "Number of Passengers",
            "survived": "Survival Status"
        },
        color_discrete_sequence=["#E76F51", "#2A9D8F"]
    )

    st.plotly_chart(fig3, use_container_width=True)


    # --------------------------------
    # 4. Age Distribution
    # --------------------------------

    st.subheader("4. Passenger Age Distribution")

    fig4 = px.histogram(
        df,
        x="age",
        nbins=30,
        title="Distribution of Passenger Age",
        labels={
            "age": "Passenger Age"
        },
        color_discrete_sequence=["#457B9D"]
    )

    st.plotly_chart(fig4, use_container_width=True)


    # --------------------------------
    # 5. Fare Distribution
    # --------------------------------

    st.subheader("5. Passenger Fare Distribution")

    fig5 = px.histogram(
        df,
        x="fare",
        nbins=30,
        title="Distribution of Passenger Fare",
        labels={
            "fare": "Ticket Fare"
        },
        color_discrete_sequence=["#6C63FF"]
    )

    st.plotly_chart(fig5, use_container_width=True)
