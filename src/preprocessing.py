"""
Data preprocessing module for fraud detection.

This module handles data loading, cleaning, feature engineering, and transformation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging

logger = logging.getLogger(__name__)


class FraudDataLoader:
    """
    Data loader for fraud detection dataset.
    
    Handles loading, initial validation, and basic preprocessing of fraud data.
    """
    
    def __init__(self, filepath: str):
        """
        Initialize data loader.
        
        Args:
            filepath (str): Path to the CSV data file.
        """
        self.filepath = filepath
        self.data = None
        self.logger = logging.getLogger(__name__)
    
    def load(self) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Returns:
            pd.DataFrame: Loaded dataframe.
            
        Raises:
            FileNotFoundError: If data file doesn't exist.
        """
        try:
            self.logger.info(f"Loading data from {self.filepath}")
            self.data = pd.read_csv(self.filepath, low_memory=False)
            self.logger.info(f"Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            return self.data
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def get_basic_info(self) -> Dict[str, Any]:
        """
        Get basic information about the dataset.
        
        Returns:
            Dict[str, Any]: Basic dataset statistics.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        return {
            "n_rows": len(self.data),
            "n_columns": len(self.data.columns),
            "columns": list(self.data.columns),
            "dtypes": self.data.dtypes.to_dict(),
            "missing_values": self.data.isnull().sum().to_dict(),
            "memory_usage_mb": self.data.memory_usage(deep=True).sum() / 1024**2
        }


class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract features from datetime columns.
    
    Creates features like hour, day of week, month, etc.
    """
    
    def __init__(self, datetime_columns: List[str]):
        """
        Initialize datetime feature extractor.
        
        Args:
            datetime_columns (List[str]): List of datetime column names.
        """
        self.datetime_columns = datetime_columns
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the transformer (no-op for this transformer)."""
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform datetime columns into multiple features.
        
        Args:
            X (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Transformed dataframe with datetime features.
        """
        X = X.copy()
        
        for col in self.datetime_columns:
            if col not in X.columns:
                continue
            
            try:
                # Convert to datetime
                dt_series = pd.to_datetime(X[col], errors='coerce')
                
                # Extract features
                X[f'{col}_year'] = dt_series.dt.year
                X[f'{col}_month'] = dt_series.dt.month
                X[f'{col}_day'] = dt_series.dt.day
                X[f'{col}_hour'] = dt_series.dt.hour
                X[f'{col}_dayofweek'] = dt_series.dt.dayofweek
                X[f'{col}_is_weekend'] = (dt_series.dt.dayofweek >= 5).astype(int)
                X[f'{col}_quarter'] = dt_series.dt.quarter
                
                # Drop original column
                X = X.drop(columns=[col])
                
                self.logger.debug(f"Extracted datetime features from {col}")
                
            except Exception as e:
                self.logger.warning(f"Error processing datetime column {col}: {e}")
        
        return X


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create domain-specific features for fraud detection.
    
    Includes transaction patterns, velocity features, and risk indicators.
    """
    
    def __init__(self):
        """Initialize feature engineer."""
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the transformer (no-op for this transformer)."""
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features.
        
        Args:
            X (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Dataframe with engineered features.
        """
        X = X.copy()
        
        # Transaction amount features
        if 'Valor' in X.columns:
            X['transaction_amount_log'] = np.log1p(X['Valor'])
            X['transaction_amount_sqrt'] = np.sqrt(X['Valor'])
        
        # Processing value vs original value
        if 'Valor' in X.columns and 'Processing value' in X.columns:
            X['value_difference'] = X['Valor'] - X['Processing value']
            X['value_ratio'] = np.where(
                X['Processing value'] > 0,
                X['Valor'] / X['Processing value'],
                1.0
            )
        
        # Response code analysis
        if 'Response code' in X.columns:
            X['is_approved'] = (X['Response code'] == 'APPROVED').astype(int)
            X['is_declined'] = (X['Response code'].isin(['DECLINED', 'INSUFFICIENT_FUNDS'])).astype(int)
            X['is_fraud_rejected'] = (X['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
        
        # Transaction type analysis
        if 'Transaction type' in X.columns:
            X['is_refund'] = (X['Transaction type'] == 'REFUND').astype(int)
            X['is_auth_capture'] = (X['Transaction type'] == 'AUTHORIZATION_AND_CAPTURE').astype(int)
        
        # Card type features
        if 'Card type' in X.columns:
            X['is_credit'] = (X['Card type'] == 'CREDIT').astype(int)
            X['is_debit'] = (X['Card type'] == 'DEBIT').astype(int)
        
        # NOTE: Removed leakage features that were derived from post-transaction fields:
        # - 'has_deposit_delay' from 'Days to deposit' (empty for 100% of fraud)
        # - 'has_error_message' from 'Message response error' (post-transaction)
        # - 'has_authorization' from 'Authorization code' (empty for 100% of fraud)
        
        self.logger.debug(f"Created {len(X.columns)} features after engineering")
        
        return X


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Encode categorical variables with target encoding and frequency encoding.
    
    Handles high cardinality categorical features efficiently.
    """
    
    def __init__(
        self,
        categorical_columns: List[str],
        encoding_method: str = 'target',
        min_samples_leaf: int = 10,
        smoothing: float = 1.0
    ):
        """
        Initialize categorical encoder.
        
        Args:
            categorical_columns (List[str]): List of categorical column names.
            encoding_method (str): Encoding method ('target', 'frequency', 'onehot').
            min_samples_leaf (int): Minimum samples for target encoding.
            smoothing (float): Smoothing parameter for target encoding.
        """
        self.categorical_columns = categorical_columns
        self.encoding_method = encoding_method
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing
        self.encodings_ = {}
        self.global_mean_ = None
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fit encoder on training data.
        
        Args:
            X (pd.DataFrame): Training features.
            y (Optional[pd.Series]): Target variable for target encoding.
        """
        if self.encoding_method == 'target' and y is None:
            raise ValueError("Target encoding requires y parameter")
        
        if y is not None:
            self.global_mean_ = y.mean()
        
        for col in self.categorical_columns:
            if col not in X.columns:
                continue
            
            if self.encoding_method == 'target' and y is not None:
                # Target encoding with smoothing
                col_encodings = self._calculate_target_encoding(X[col], y)
                self.encodings_[col] = col_encodings
            
            elif self.encoding_method == 'frequency':
                # Frequency encoding
                value_counts = X[col].value_counts(normalize=True)
                self.encodings_[col] = value_counts.to_dict()
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform categorical columns.
        
        Args:
            X (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Transformed dataframe.
        """
        X = X.copy()
        
        for col in self.categorical_columns:
            if col not in X.columns or col not in self.encodings_:
                continue
            
            # Apply encoding
            encoded_col = X[col].map(self.encodings_[col])
            
            # Handle unseen categories
            if self.encoding_method == 'target':
                encoded_col = encoded_col.fillna(self.global_mean_)
            else:
                encoded_col = encoded_col.fillna(0)
            
            X[f'{col}_encoded'] = encoded_col
            X = X.drop(columns=[col])
        
        return X
    
    def _calculate_target_encoding(self, series: pd.Series, y: pd.Series) -> Dict:
        """
        Calculate target encoding with smoothing.
        
        Args:
            series (pd.Series): Categorical series.
            y (pd.Series): Target series.
            
        Returns:
            Dict: Encoding dictionary.
        """
        # Calculate statistics per category
        stats = pd.DataFrame({'category': series, 'target': y})
        grouped = stats.groupby('category')['target'].agg(['mean', 'count'])
        
        # Apply smoothing
        smoothed = (
            grouped['count'] * grouped['mean'] + 
            self.smoothing * self.global_mean_
        ) / (grouped['count'] + self.smoothing)
        
        return smoothed.to_dict()


class FraudPreprocessor:
    """
    Complete preprocessing pipeline for fraud detection.
    
    Orchestrates data loading, cleaning, feature engineering, and transformation.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize preprocessor with configuration.
        
        Args:
            config (Dict[str, Any]): Preprocessing configuration.
        """
        self.config = config
        self.datetime_extractor = None
        self.feature_engineer = None
        self.categorical_encoder = None
        self.scaler = None
        self.feature_names_ = None
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FraudPreprocessor':
        """
        Fit preprocessing pipeline on training data.
        
        Args:
            X (pd.DataFrame): Training features.
            y (Optional[pd.Series]): Target variable.
            
        Returns:
            FraudPreprocessor: Fitted preprocessor.
        """
        self.logger.info("Fitting preprocessing pipeline")
        
        # Datetime features
        datetime_cols = self.config.get('features', {}).get('datetime', [])
        if datetime_cols:
            self.datetime_extractor = DateTimeFeatureExtractor(datetime_cols)
            X = self.datetime_extractor.fit_transform(X)
        
        # Feature engineering
        self.feature_engineer = FraudFeatureEngineer()
        X = self.feature_engineer.fit_transform(X)
        
        # Identify target column for encoding
        if 'Status' in X.columns and 'Response code' in X.columns:
            # Create simple fraud label if not provided
            if y is None:
                y = self._create_fraud_labels(X)
        
        # Categorical encoding
        categorical_cols = [col for col in self.config.get('features', {}).get('categorical', []) 
                          if col in X.columns]
        
        if categorical_cols:
            encoding_method = self.config.get('encoding', {}).get('categorical', 'target')
            self.categorical_encoder = CategoricalEncoder(
                categorical_columns=categorical_cols,
                encoding_method=encoding_method
            )
            self.categorical_encoder.fit(X, y)
            X = self.categorical_encoder.transform(X)
        
        # Remove non-numeric columns
        X = self._remove_non_numeric(X)
        
        # Handle missing values
        X = self._handle_missing_values(X)
        
        # Scaling
        scaling_method = self.config.get('scaling', {}).get('method', 'robust')
        if scaling_method == 'robust':
            self.scaler = RobustScaler()
        elif scaling_method == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()
        
        self.scaler.fit(X)
        self.feature_names_ = X.columns.tolist()
        
        self.logger.info(f"Preprocessing pipeline fitted with {len(self.feature_names_)} features")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessing pipeline.
        
        Args:
            X (pd.DataFrame): Input features.
            
        Returns:
            pd.DataFrame: Transformed features.
        """
        # Apply transformations
        if self.datetime_extractor:
            X = self.datetime_extractor.transform(X)
        
        if self.feature_engineer:
            X = self.feature_engineer.transform(X)
        
        if self.categorical_encoder:
            X = self.categorical_encoder.transform(X)
        
        # Remove non-numeric columns
        X = self._remove_non_numeric(X)
        
        # Handle missing values
        X = self._handle_missing_values(X)
        
        # Ensure same columns as training
        for col in self.feature_names_:
            if col not in X.columns:
                X[col] = 0
        
        X = X[self.feature_names_]
        
        # Scale
        X_scaled = self.scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=self.feature_names_, index=X.index)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X (pd.DataFrame): Input features.
            y (Optional[pd.Series]): Target variable.
            
        Returns:
            pd.DataFrame: Transformed features.
        """
        self.fit(X, y)
        return self.transform(X)
    
    def _create_fraud_labels(self, X: pd.DataFrame) -> pd.Series:
        """
        Create fraud labels based on response codes and status.
        
        Args:
            X (pd.DataFrame): Input features.
            
        Returns:
            pd.Series: Fraud labels (1 = fraud, 0 = legitimate).
        """
        fraud_labels = pd.Series(0, index=X.index)
        
        if 'Response code' in X.columns:
            fraud_labels = (X['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
        
        return fraud_labels
    
    def _remove_non_numeric(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Remove non-numeric columns from dataframe.
        
        Args:
            X (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Dataframe with only numeric columns.
        """
        # Remove features that would cause data leakage
        # These fields contain information that would not be available at prediction time
        leakage_features = [
            'is_fraud_rejected',       # Direct indicator of fraud
            'is_approved',             # Direct indicator of legitimate
            'is_declined',             # Correlated with fraud label
            'Response code_encoded',   # Encoded version of response code
            'Status_encoded',          # May contain fraud info
            'Authorization code_encoded',  # Empty for 100% of fraud cases
            'Days to deposit_encoded',     # Empty for 100% of fraud cases
            'Accreditation model_encoded'  # "IMMEDIATE" for 99.99% of fraud
        ]
        
        X = X.drop(columns=[col for col in leakage_features if col in X.columns], errors='ignore')
        
        # Select only numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        non_numeric = set(X.columns) - set(numeric_cols)
        
        if non_numeric:
            self.logger.debug(f"Removing non-numeric columns: {non_numeric}")
            X = X[numeric_cols]
        
        return X
    
    def _handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in numeric columns.
        
        Args:
            X (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Dataframe with handled missing values.
        """
        # Fill missing values with median for numeric columns
        for col in X.columns:
            if X[col].isnull().any():
                X[col] = X[col].fillna(X[col].median())
        
        return X
