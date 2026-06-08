"""
Machine Learning Models for Fraud Detection.

This module defines an object-oriented modeling hierarchy for training,
predicting, and evaluating statistical estimators. Linear baselines and 
tree ensembles inherit from a unified abstract interface to ensure API consistency.
"""

import pickle
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

class BaseFraudModel(ABC):
    """
    Abstract Base Class for all fraud classification models.
    Enforces a consistent API across estimators and encapsulates boilerplate 
    training, prediction, model persistence, and feature evaluation logic.
    """
    
    def __init__(self, model, name: str):
        self.model = model
        self.name = name

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train the underlying Scikit-Learn estimator."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Make hard binary predictions (True/False or 1/0)."""
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Get raw prediction probabilities for both negative and positive classes."""
        return self.model.predict_proba(X_test)

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        Safely extracts feature significance indices across different model architectures.
        
        Returns Mean Decrease in Impurity (MDI) importance arrays for tree ensembles,
        normalized absolute coefficients for linear frameworks, or None if unsupported.
        """
        # Case 1: Tree-based ensembles (Random Forest / Gradient Boosting)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            
        # Case 2: Fallback for Linear Models (Logistic Regression)
        elif hasattr(self.model, 'coef_'):
            # Take absolute value of log-odds coefficients to isolate predictive magnitude
            raw_coefficients = np.abs(self.model.coef_[0])
            # Normalize scores to sum up to 1.0 to match ensemble scale baselines
            importances = raw_coefficients / np.sum(raw_coefficients)
            
        # Case 3: Backup safety catch for unsupported estimators
        else:
            print(f"Warning: [{self.name}] does not inherently support feature tracking attributes.")
            return None

        # Format and sort statistical importances into a unified Dataframe schema
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        return feature_importance_df


class LogisticRegressionModel(BaseFraudModel):
    """
    Linear Model Baseline.
    Establishes a highly interpretable structural baseline utilizing regularized
    log-odds calculations. Uses balanced class weights to mitigate fraud sparsity.
    """
    def __init__(self):
        model = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
        super().__init__(model=model, name="Logistic Regression")


class RandomForestModel(BaseFraudModel):
    """
    Random Forest Ensemble.
    Constructs an ensemble of independent bagging parallel decision trees
    to capture non-linear multidimensional interaction flags without overfitting.
    """
    def __init__(self):
        model = RandomForestClassifier(
            n_estimators=500,
            class_weight='balanced',
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        super().__init__(model=model, name="Random Forest")


class GradientBoostingModel(BaseFraudModel):
    """
    Gradient Boosting Ensemble.
    Constructs sequential boosting tree models minimizing loss gradients step-by-step
    to achieve high predictive power over tight structural margins.
    """
    def __init__(self):
        model = GradientBoostingClassifier(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            subsample=0.8
        )
        super().__init__(model=model, name="Gradient Boosting")