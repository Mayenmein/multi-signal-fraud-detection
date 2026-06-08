"""
Data Preprocessing Module for Feature Engineering and Pipeline Transformations.
Contains functional building blocks to transform raw data into ML-ready matrices.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split 
from category_encoders import TargetEncoder
from sklearn.model_selection import StratifiedKFold


def handle_skewed_features(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Applies log1p transformation to highly skewed features to normalize distributions.
    """
    df_transformed = df.copy()
    for col in columns:
        if col in df_transformed.columns:
            # log1p handles zero values safely: log(x + 1)
            df_transformed[col] = np.log1p(df_transformed[col])
    return df_transformed

def split_and_prepare_data(df:pd.DataFrame, target_col: str='fraud_flag', test_size:float=0.20, random_state:int=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=y,          # Preserves exact class ratios across both folds
        random_state=random_state      # Replaces manual permutation for strict reproducibility
    )

    # Re-combine into clean train and test DataFrames for downstream feature engineering steps
    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test_df = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)

    # Verification metrics to guarantee class consistency
    print(f"Training Partition Bounds: {train_df.shape[0]:,} records")
    print(f"└─ Baseline Fraud Class Ratio: {train_df[target_col].mean() * 100:.3f}%\n")

    print(f"Testing Partition Bounds:  {test_df.shape[0]:,} records")
    print(f"└─ Baseline Fraud Class Ratio: {test_df[target_col].mean() * 100:.3f}%")
    
    return train_df, test_df


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """
    Normalizes continuous features using a StandardScaler.
    Fits exclusively on the training slice to prevent data leakage.
    """
    scaler = StandardScaler()
    
    # Fit and transform training matrix, only transform test matrix
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Cast back to DataFrame structures to preserve column names for feature importances
    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    return X_train_df, X_test_df


def get_imbalance_ratio(y: pd.Series) -> float:
    """
    Calculates the exact ratio of the positive class (fraud) vs the negative class.
    """
    counts = y.value_counts()
    if len(counts) < 2:
        return 0.0
    return float(counts[1] / counts[0])



def generate_smooth_target_encoding(train_df, test_df, cat_cols, target_col, folds=5, smoothing=10):
    # Set up your 5-fold split strategy
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    # 2. Create the encoder using your smoothing value
    encoder = TargetEncoder(cols=cat_cols, smoothing=smoothing)

    # 3. Create a clean copy of your training dataframe to hold the OOF results
    train_df_encoded = train_df.copy()

    # Initialize the target columns with zeros/empty values to safely override them
    for col in cat_cols:
        train_df_encoded[col] = 0.0

    # 4. Manual Out-of-Fold Loop using the library (Leakage-free!)
    for train_idx, val_idx in skf.split(train_df, train_df[target_col]):
        # Fit the encoder strictly on the training partition
        encoder.fit(train_df.iloc[train_idx], train_df[target_col].iloc[train_idx])
        
        # Transform ONLY the validation partition rows and assign them
        val_encoded = encoder.transform(train_df.iloc[val_idx])
        train_df_encoded.iloc[val_idx, train_df_encoded.columns.get_indexer(cat_cols)] = val_encoded[cat_cols]
 
    # Fit the encoder on the ENTIRE training dataset, then map it to the test dataset
    encoder.fit(train_df, train_df[target_col])
    test_df_encoded = encoder.transform(test_df)
    
    return train_df_encoded, test_df_encoded