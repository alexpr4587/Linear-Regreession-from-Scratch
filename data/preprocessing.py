import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df.drop_duplicates()
    return df

def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()
    return df

def split_features_target(df: pd.DataFrame, target_column: str):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def preprocess_data(file_path, target_column):
    df = load_data(file_path)
    cleaned_df = clean_data(df)
    normalized_df = normalize_data(cleaned_df)
    X, y = split_features_target(normalized_df, target_column)
    processed_df = normalized_df.copy()
    processed_df[target_column] = y
    return processed_df
