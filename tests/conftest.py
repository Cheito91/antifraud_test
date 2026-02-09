"""
Testing utilities and fixtures for fraud detection system.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture
def sample_config():
    """Create sample configuration for testing."""
    return {
        'model': {
            'name': 'xgboost',
            'params': {
                'max_depth': 3,
                'n_estimators': 10,
                'random_state': 42
            }
        },
        'preprocessing': {
            'features': {
                'numeric': ['Valor', 'Processing value'],
                'categorical': ['Country', 'Status'],
                'datetime': ['Creation date']
            },
            'encoding': {
                'categorical': 'target'
            },
            'scaling': {
                'method': 'robust'
            }
        },
        'training': {
            'test_size': 0.2,
            'validation_size': 0.2,
            'random_state': 42,
            'imbalance': {
                'strategy': 'none'
            }
        },
        'evaluation': {
            'cost_matrix': {
                'false_positive_cost': 1,
                'false_negative_cost': 10
            }
        },
        'inference': {
            'decision': {
                'auto_approve_threshold': 0.3,
                'manual_review_threshold': 0.7,
                'auto_reject_threshold': 0.9
            }
        },
        'paths': {
            'models': 'models',
            'logs': 'logs',
            'monitoring': 'monitoring'
        },
        'logging': {
            'level': 'INFO',
            'file': 'logs/test.log'
        }
    }


@pytest.fixture
def sample_transactions():
    """Create sample transaction data for testing."""
    return pd.DataFrame({
        'Country': ['CO', 'CO', 'CO', 'CO', 'CO'],
        'Order Id': ['1', '2', '3', '4', '5'],
        'Creation date': [
            '2020-08-31 12:41:45',
            '2020-08-31 13:00:00',
            '2020-08-31 14:30:00',
            '2020-08-31 15:00:00',
            '2020-08-31 16:00:00'
        ],
        'Fecha': ['8/31/20', '8/31/20', '8/31/20', '8/31/20', '8/31/20'],
        'mes': [8, 8, 8, 8, 8],
        'Merchant Id': [234543, 234543, 234543, 234543, 234543],
        'Account Id': [833883, 833883, 833883, 833883, 833883],
        'Transaction type': ['AUTHORIZATION_AND_CAPTURE'] * 5,
        'Status': ['APPROVED', 'DECLINED', 'APPROVED', 'APPROVED', 'DECLINED'],
        'Response code': ['APPROVED', 'INSUFFICIENT_FUNDS', 'APPROVED', 'ANTIFRAUD_REJECTED', 'DECLINED'],
        'Payment method': ['CRED_MASTERCARD'] * 5,
        'Card type': ['CREDIT', 'CREDIT', 'DEBIT', 'CREDIT', 'DEBIT'],
        'Transaction currency': ['COP'] * 5,
        'Valor': [34450, 45850, 50876, 100000, 25000],
        'Processing currency': ['COP'] * 5,
        'Processing value': [34450.0, 45850.0, 50876.0, 100000.0, 25000.0],
        'Franchise': ['MASTERCARD', 'MASTERCARD', 'VISA', 'MASTERCARD', 'VISA']
    })


@pytest.fixture
def sample_labels():
    """Create sample fraud labels."""
    return pd.Series([0, 0, 0, 1, 0], name='is_fraud')
