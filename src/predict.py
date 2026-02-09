"""
Fraud Detection Prediction Module

This module provides functionality for making predictions on new transactions
using the trained fraud detection model.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, List, Union, Tuple
import logging
from datetime import datetime
import sys

# Add src to path for unpickling if needed
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FraudPredictor:
    """
    Fraud detection predictor that loads trained model and preprocessor
    to make predictions on new transactions.
    """
    
    def __init__(self, model_path: str = 'models/fraud_model_random_forest.pkl',
                 preprocessor_path: str = 'models/preprocessor.pkl'):
        """
        Initialize the fraud predictor.
        
        Args:
            model_path (str): Path to the trained model file.
            preprocessor_path (str): Path to the preprocessor file.
        """
        # Add workaround for pickled objects with 'src' module references
        import types
        if 'src' not in sys.modules:
            src_module = types.ModuleType('src')
            src_module.__path__ = [str(Path(__file__).parent)]
            sys.modules['src'] = src_module
        
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        self.load_model()
        
    def load_model(self):
        """Load the trained model and preprocessor."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            self.model = joblib.load(self.model_path)
            
            logger.info(f"Loading preprocessor from {self.preprocessor_path}")
            self.preprocessor = joblib.load(self.preprocessor_path)
            
            self.feature_names = self.preprocessor.feature_names_
            logger.info(f"Model loaded successfully with {len(self.feature_names)} features")
            
        except FileNotFoundError as e:
            logger.error(f"Model or preprocessor file not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def validate_input(self, data: pd.DataFrame) -> Tuple[bool, str]:
        """
        Validate input data format and required fields.
        
        Args:
            data (pd.DataFrame): Input transaction data.
            
        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        required_columns = [
            'Order Id', 'Transaction type', 'Card type', 'Valor',
            'Processing value', 'mes', 'Merchant Id', 'Account Id',
            'Days to deposit'
        ]
        
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            return False, f"Missing required columns: {missing_columns}"
        
        # Check for null values in critical columns
        critical_nulls = data[required_columns].isnull().sum()
        if critical_nulls.any():
            null_cols = critical_nulls[critical_nulls > 0].to_dict()
            logger.warning(f"Null values found in columns: {null_cols}")
        
        return True, ""
    
    def predict_single(self, transaction: Dict) -> Dict:
        """
        Predict fraud probability for a single transaction.
        
        Args:
            transaction (Dict): Transaction data as dictionary.
            
        Returns:
            Dict: Prediction result with score and metadata.
        """
        df = pd.DataFrame([transaction])
        results = self.predict_batch(df)
        return results[0]
    
    def predict_batch(self, data: pd.DataFrame) -> List[Dict]:
        """
        Predict fraud probability for a batch of transactions.
        
        Args:
            data (pd.DataFrame): Batch of transactions.
            
        Returns:
            List[Dict]: List of prediction results.
        """
        start_time = datetime.now()
        
        # Validate input
        is_valid, error_msg = self.validate_input(data)
        if not is_valid:
            logger.error(f"Input validation failed: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            # Handle missing values before preprocessing
            data = data.copy()
            
            # Impute numerical columns with median
            numerical_cols = ['Valor', 'Processing value', 'Days to deposit']
            for col in numerical_cols:
                if col in data.columns and data[col].isnull().any():
                    median_val = data[col].median()
                    if pd.isna(median_val):  # If all are NaN, use 0
                        median_val = 0
                    data[col].fillna(median_val, inplace=True)
                    logger.debug(f"Imputed {col} with median: {median_val}")
            
            # Impute categorical columns with mode
            categorical_cols = ['Transaction type', 'Card type']
            for col in categorical_cols:
                if col in data.columns and data[col].isnull().any():
                    mode_val = data[col].mode()
                    if len(mode_val) > 0:
                        data[col].fillna(mode_val[0], inplace=True)
                    else:
                        data[col].fillna('UNKNOWN', inplace=True)
                    logger.debug(f"Imputed {col} with mode/UNKNOWN")
            
            # Preprocess data
            logger.info(f"Preprocessing {len(data)} transactions")
            X_processed = self.preprocessor.transform(data)
            
            # Make predictions
            logger.info("Making predictions")
            fraud_probabilities = self.model.predict_proba(X_processed)[:, 1]
            
            # Get feature importance for explainability
            feature_importance = None
            if hasattr(self.model, 'feature_importances_'):
                feature_importance = dict(zip(
                    self.feature_names,
                    self.model.feature_importances_
                ))
            
            # Prepare results
            results = []
            for idx, prob in enumerate(fraud_probabilities):
                result = {
                    'transaction_id': data.iloc[idx].get('Order Id', f'txn_{idx}'),
                    'fraud_probability': float(prob),
                    'timestamp': datetime.now().isoformat(),
                    'model_version': 'random_forest_v1',
                    'features_used': len(self.feature_names)
                }
                
                # Add top contributing features if available
                if feature_importance:
                    top_features = sorted(
                        feature_importance.items(),
                        key=lambda x: x[1],
                        reverse=True
                    )[:5]
                    result['top_features'] = {k: float(v) for k, v in top_features}
                
                results.append(result)
            
            # Calculate latency
            latency_ms = (datetime.now() - start_time).total_seconds() * 1000
            logger.info(f"Predictions completed in {latency_ms:.2f}ms "
                       f"({latency_ms/len(data):.2f}ms per transaction)")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise
    
    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """
        Get fraud probability scores for transactions.
        
        Args:
            data (pd.DataFrame): Input transactions.
            
        Returns:
            np.ndarray: Array of fraud probabilities.
        """
        is_valid, error_msg = self.validate_input(data)
        if not is_valid:
            raise ValueError(error_msg)
        
        X_processed = self.preprocessor.transform(data)
        return self.model.predict_proba(X_processed)[:, 1]
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dict: Model metadata and configuration.
        """
        info = {
            'model_type': type(self.model).__name__,
            'model_path': str(self.model_path),
            'preprocessor_path': str(self.preprocessor_path),
            'n_features': len(self.feature_names),
            'features': self.feature_names
        }
        
        if hasattr(self.model, 'n_estimators'):
            info['n_estimators'] = self.model.n_estimators
        if hasattr(self.model, 'max_depth'):
            info['max_depth'] = self.model.max_depth
        
        return info


def load_predictor(model_name: str = 'random_forest') -> FraudPredictor:
    """
    Factory function to load a specific model predictor.
    
    Args:
        model_name (str): Name of the model to load 
                         ('random_forest', 'xgboost', 'lightgbm', 'logistic_regression')
    
    Returns:
        FraudPredictor: Initialized predictor with the specified model.
    """
    model_path = f'models/fraud_model_{model_name}.pkl'
    return FraudPredictor(model_path=model_path)


if __name__ == '__main__':
    # Example usage
    print("=" * 80)
    print("FRAUD DETECTION PREDICTOR - TEST")
    print("=" * 80)
    
    # Load predictor
    predictor = FraudPredictor()
    
    # Print model info
    info = predictor.get_model_info()
    print(f"\nModel: {info['model_type']}")
    print(f"Features: {info['n_features']}")
    
    # Create sample transaction
    sample_transaction = {
        'Order Id': 'TEST_001',
        'Transaction type': 'AUTHORIZATION_AND_CAPTURE',
        'Card type': 'DEBIT',
        'Valor': 150000,
        'Processing value': 150000,
        'mes': 6,
        'Merchant Id': 12345,
        'Account Id': 67890,
        'Days to deposit': 2
    }
    
    # Make prediction
    print("\nSample Transaction:")
    for key, value in sample_transaction.items():
        print(f"  {key}: {value}")
    
    result = predictor.predict_single(sample_transaction)
    
    print(f"\nPrediction Result:")
    print(f"  Transaction ID: {result['transaction_id']}")
    print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
    print(f"  Model Version: {result['model_version']}")
    
    if 'top_features' in result:
        print(f"\n  Top Contributing Features:")
        for feature, importance in result['top_features'].items():
            print(f"    {feature}: {importance:.4f}")
    
    print("\n" + "=" * 80)
    print("Test completed successfully!")
