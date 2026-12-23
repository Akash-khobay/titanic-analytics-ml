
import pandas as pd
import seaborn as sns

from config import DATA_PATH, DATA_DIR


def load_data():

    """
    Load the Titanic dataset.

    Load from local CSV if available.
    Otherwise, download it through Seaborn.
    """

    if DATA_PATH.exists():

        print("Loading dataset from local CSV...")

        df = pd.read_csv(DATA_PATH)

    else:

        print("Loading dataset from Seaborn...")

        df = sns.load_dataset("titanic")

        DATA_DIR.mkdir(parents=True, exist_ok=True)

        df.to_csv(DATA_PATH, index=False)

        print("Dataset saved successfully!")

    return df


def get_data_information(df):

    """
    Display basic information about the dataset.
    """

    print("\n========== DATASET INFORMATION ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst Five Records:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\n=========================================")


if __name__ == "__main__":

    titanic_df = load_data()

    get_data_information(titanic_df)
