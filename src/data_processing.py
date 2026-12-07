import pandas as pd
import numpy as np
import re

def to_camel_case(column_name: str) -> str:
    """Convert a column name to CamelCase."""
    cleaned = re.sub(r'[^a-zA-Z0-9]', ' ', column_name)
    return ''.join(word.capitalize() for word in cleaned.split())


def convert_columns_to_camel_case(df: pd.DataFrame) -> pd.DataFrame:
    """Converts DataFrame column names to CamelCase."""
    df = df.copy()
    df.columns = [to_camel_case(col) for col in df.columns]
    return df


def convert_column_types(df: pd.DataFrame) -> pd.DataFrame:
    """Dynamically convert column types: numeric where possible, datetime where likely."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            converted_numeric = pd.to_numeric(df[col], errors="coerce")
            if converted_numeric.notna().sum() / len(df[col]) > 0.8:
                df[col] = converted_numeric
                continue

            # Datetime conversion (if majority of values look like dates)
            non_null_values = df[col].dropna()
            date_like_count = non_null_values.astype(str).str.match(
                r"^\d{4}-\d{2}-\d{2}|^\d{1,2}/\d{1,2}/\d{2,4}$"
            ).sum()

            if len(non_null_values) > 0 and date_like_count / len(non_null_values) > 0.8:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def clean_data(df: pd.DataFrame, target_variable: str | None = None) -> pd.DataFrame:
    """Clean feature values and preserve the observed labels on retained rows."""
    df = df.copy()
    feature_columns = df.columns
    if target_variable is not None:
        is_target = df.columns == target_variable
        if is_target.sum() != 1:
            raise ValueError(f"Expected exactly one target column named '{target_variable}'.")
        df = df.dropna(subset=[target_variable])
        if df.empty:
            raise ValueError(f"Target column '{target_variable}' has no labeled rows.")
        feature_columns = df.columns[~is_target]

    missing_percentage = df[feature_columns].isnull().mean()

    # Drop columns with more than 50% missing data
    cols_to_drop = missing_percentage[missing_percentage > 0.50].index
    if not cols_to_drop.empty:
        df.drop(columns=cols_to_drop, inplace=True)
        feature_columns = feature_columns.drop(cols_to_drop)
        print(f"Dropped columns with >50% missing values: {list(cols_to_drop)}")

    for col in feature_columns:
        if df[col].isnull().sum() > 0:
            missing_pct = df[col].isnull().sum() / len(df)
            
            if pd.api.types.is_numeric_dtype(df[col]):
                
                df[col] = df[col].fillna(df[col].median())
            else:
                if missing_pct < 0.15:
                    # For categorical data with low missing values,  mode imputation.
                    try:
                        df[col] = df[col].fillna(df[col].mode()[0])
                    except IndexError:
                        # If mode is empty  (NaN) then 'Unknown'
                        df[col] = df[col].fillna("Unknown")
                else: # 15% to 50% missing
                    # For categorical data with moderate missing values, use 'Unknown'.
                    df[col] = df[col].fillna("Unknown")

    # Remove Duplicates
    df = df.drop_duplicates()

    # Outliers (IQR) Handling 
    numeric_cols = df[feature_columns].select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)

    df[feature_columns] = convert_column_types(df[feature_columns])

    return df

def process_data(df: pd.DataFrame, target_variable: str | None = None) -> pd.DataFrame:
    """Normalize column names and clean the data with an optional raw target name."""
    print(f"Original shape: {df.shape}")

    target_column = to_camel_case(target_variable) if target_variable is not None else None
    if target_column == "":
        raise ValueError("The target column name needs at least one ASCII letter or digit.")

    df = convert_columns_to_camel_case(df)
    df = clean_data(df, target_variable=target_column)
    
    print(f"Shape after cleaning: {df.shape}")
    return df





