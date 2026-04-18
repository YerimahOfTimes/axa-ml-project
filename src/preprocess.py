import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    df = df.copy()

    # Encode categorical columns
    le = LabelEncoder()

    df["sex"] = le.fit_transform(df["sex"])
    df["smoker"] = le.fit_transform(df["smoker"])
    df["region"] = le.fit_transform(df["region"])

    return df


def split_data(df):
    X = df.drop("charges", axis=1)
    y = df["charges"]

    return train_test_split(X, y, test_size=0.2, random_state=42)
