
import pandas as pd


def check_missing_values(df):

    """
    Display missing values in each column.
    """

    print("\nMissing Values Before Cleaning:")

    missing = df.isnull().sum()

    print(missing)

    return missing


def clean_data(df):

    """
    Clean the Titanic dataset.
    """

    df = df.copy()

    # Remove duplicate records
    # Keep all passenger records

    # Fill missing numerical values
    df["age"] = df["age"].fillna(df["age"].median())

    df["fare"] = df["fare"].fillna(df["fare"].median())

    # Fill missing categorical values
    df["embarked"] = df["embarked"].fillna(
        df["embarked"].mode()[0]
    )

    df["embark_town"] = df["embark_town"].fillna(
        df["embark_town"].mode()[0]
    )

    # Fill missing values in the deck column
    df["deck"] = df["deck"].astype("object").fillna("Unknown")

    # Fill missing values in the categorical column
    df["alone"] = df["alone"].fillna(
        df["alone"].mode()[0]
    )

    return df


def display_cleaning_results(df):

    """
    Display dataset information after cleaning.
    """

    print("\n========== CLEANING RESULTS ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nMissing Values After Cleaning:")
    print(df.isnull().sum())

    print("\nRemaining Missing Values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\n======================================")


if __name__ == "__main__":

    from .data_loader import load_data

    df = load_data()

    check_missing_values(df)

    cleaned_df = clean_data(df)

    display_cleaning_results(cleaned_df)
