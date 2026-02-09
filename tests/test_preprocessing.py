"""
Unit tests for preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np

from src.preprocessing import (
    FraudDataLoader,
    DateTimeFeatureExtractor,
    FraudFeatureEngineer,
    CategoricalEncoder,
    FraudPreprocessor
)


def test_datetime_feature_extractor(sample_transactions):
    """Test datetime feature extraction."""
    extractor = DateTimeFeatureExtractor(['Creation date'])
    
    result = extractor.fit_transform(sample_transactions.copy())
    
    # Check that datetime columns were created
    assert 'Creation date_year' in result.columns
    assert 'Creation date_month' in result.columns
    assert 'Creation date_hour' in result.columns
    assert 'Creation date_dayofweek' in result.columns
    assert 'Creation date_is_weekend' in result.columns
    
    # Check that original column was removed
    assert 'Creation date' not in result.columns


def test_fraud_feature_engineer(sample_transactions):
    """Test fraud-specific feature engineering."""
    engineer = FraudFeatureEngineer()
    
    result = engineer.fit_transform(sample_transactions.copy())
    
    # Check engineered features
    assert 'transaction_amount_log' in result.columns
    assert 'is_approved' in result.columns
    assert 'is_fraud_rejected' in result.columns
    assert 'is_credit' in result.columns
    
    # Verify values
    assert result['is_fraud_rejected'].iloc[3] == 1
    assert result['is_approved'].iloc[0] == 1


def test_categorical_encoder_target(sample_transactions, sample_labels):
    """Test target encoding."""
    encoder = CategoricalEncoder(
        categorical_columns=['Country', 'Status'],
        encoding_method='target'
    )
    
    encoder.fit(sample_transactions, sample_labels)
    result = encoder.transform(sample_transactions.copy())
    
    # Check encoded columns exist
    assert 'Country_encoded' in result.columns
    assert 'Status_encoded' in result.columns
    
    # Check original columns removed
    assert 'Country' not in result.columns
    assert 'Status' not in result.columns


def test_categorical_encoder_frequency(sample_transactions):
    """Test frequency encoding."""
    encoder = CategoricalEncoder(
        categorical_columns=['Country'],
        encoding_method='frequency'
    )
    
    encoder.fit(sample_transactions)
    result = encoder.transform(sample_transactions.copy())
    
    assert 'Country_encoded' in result.columns


def test_fraud_preprocessor_fit_transform(sample_config, sample_transactions, sample_labels):
    """Test full preprocessing pipeline."""
    preprocessor = FraudPreprocessor(sample_config['preprocessing'])
    
    result = preprocessor.fit_transform(sample_transactions.copy(), sample_labels)
    
    # Check result is numeric
    assert result.select_dtypes(include=[np.number]).shape[1] == result.shape[1]
    
    # Check no missing values
    assert result.isnull().sum().sum() == 0
    
    # Check feature names saved
    assert preprocessor.feature_names_ is not None
    assert len(preprocessor.feature_names_) > 0


def test_fraud_preprocessor_transform(sample_config, sample_transactions, sample_labels):
    """Test preprocessing transform on new data."""
    preprocessor = FraudPreprocessor(sample_config['preprocessing'])
    
    # Fit on training data
    preprocessor.fit(sample_transactions.copy(), sample_labels)
    
    # Transform new data
    new_data = sample_transactions.iloc[:2].copy()
    result = preprocessor.transform(new_data)
    
    # Check shape matches
    assert result.shape[1] == len(preprocessor.feature_names_)
