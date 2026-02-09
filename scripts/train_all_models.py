"""
Train all model architectures for comparison.

This script trains XGBoost, LightGBM, Random Forest, and Logistic Regression
on the same dataset splits to enable fair comparison.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import pandas as pd
import numpy as np
import logging
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Any

from src.preprocessing import FraudPreprocessor
from src.training.model import ModelTrainer, ModelEvaluator
from src.utils import setup_logger, Config

# Setup
logger = setup_logger('train_all_models', level='INFO', json_format=False)

# Load config
config = Config('config/config.yaml')

# Create output directory
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def create_target_variable(df: pd.DataFrame) -> pd.Series:
    """Create target variable for fraud detection."""
    fraud_labels = pd.Series(0, index=df.index, name='is_fraud')
    if 'Response code' in df.columns:
        fraud_labels = (df['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
    return fraud_labels

def set_nested_config(config_dict: dict, key: str, value: Any) -> None:
    """
    Set a nested configuration value using dot notation.
    
    Args:
        config_dict: The configuration dictionary to update
        key: Key in dot notation (e.g., 'model.params.max_depth')
        value: Value to set
    """
    keys = key.split('.')
    current = config_dict
    
    # Navigate to the parent of the target key
    for k in keys[:-1]:
        if k not in current:
            current[k] = {}
        current = current[k]
    
    # Set the final value
    current[keys[-1]] = value

def main():
    logger.info("="*80)
    logger.info("Training All Model Architectures for Comparison")
    logger.info("="*80)
    
    # Load data
    logger.info("Loading data...")
    df = pd.read_csv('data/base_datos_fraude.csv', low_memory=False)
    logger.info(f"Dataset shape: {df.shape}")
    
    # Create target
    logger.info("Creating target variable...")
    y = create_target_variable(df)
    
    # Split data
    logger.info("Splitting data (60/20/20)...")
    X_temp, X_test, y_temp, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )
    
    logger.info(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # Preprocess data
    logger.info("Preprocessing data...")
    preprocessor = FraudPreprocessor(config=config)
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Processed feature shape: {X_train_processed.shape}")
    
    # Save preprocessor
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")
    logger.info("Preprocessor saved")
    
    # Save test data for later use
    joblib.dump({
        'X_test': X_test_processed,
        'y_test': y_test.values,
        'feature_names': preprocessor.feature_names_
    }, MODEL_DIR / "test_data.pkl")
    logger.info("Test data saved")
    
    # Models to train with their specific parameters
    models = {
        'xgboost': {
            'name': 'xgboost',
            'params': {
                'n_estimators': 300,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
        },
        'lightgbm': {
            'name': 'lightgbm',
            'params': {
                'n_estimators': 300,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'objective': 'binary',
                'metric': 'auc',
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
        },
        'random_forest': {
            'name': 'random_forest',
            'params': {
                'n_estimators': 200,
                'max_depth': 15,
                'random_state': 42,
                'n_jobs': -1,
                'class_weight': 'balanced'
            }
        },
        'logistic_regression': {
            'name': 'logistic_regression',
            'params': {
                'max_iter': 1000,
                'random_state': 42,
                'class_weight': 'balanced',
                'solver': 'lbfgs'
            }
        }
    }
    
    results_summary = []
    
    for model_name, model_info in models.items():
        logger.info("="*80)
        logger.info(f"Training {model_name.upper()}")
        logger.info("="*80)
        
        # Create temp config by updating nested config properly
        temp_config = Config('config/config.yaml')
        set_nested_config(temp_config.config, 'model.name', model_info['name'])
        
        # Replace params completely to avoid conflicts
        temp_config.config['model']['params'] = model_info['params']
        
        # Debug: verify the model name was set correctly
        logger.info(f"Config model.name = {temp_config.get('model.name')}")
        logger.info(f"Config model.params = {temp_config.get('model.params')}")
        
        # Train model
        trainer = ModelTrainer(config=temp_config)
        
        logger.info(f"Training {model_name}...")
        model = trainer.train(
            X_train_processed, y_train.values,
            X_val_processed, y_val.values
        )
        
        # Evaluate
        evaluator = ModelEvaluator(config=temp_config)
        logger.info(f"Evaluating {model_name} on test set...")
        test_metrics = evaluator.evaluate(
            model,
            X_test_processed,
            y_test.values
        )
        
        # Save model
        model_path = MODEL_DIR / f"fraud_model_{model_name}.pkl"
        joblib.dump(model, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # Collect results
        results_summary.append({
            'model': model_name,
            'roc_auc': test_metrics.get('roc_auc', 0),
            'precision': test_metrics.get('precision', 0),
            'recall': test_metrics.get('recall', 0),
            'f1': test_metrics.get('f1', 0),
            'pr_auc': test_metrics.get('average_precision', 0)
        })
        
        logger.info(f"{model_name} - ROC-AUC: {test_metrics.get('roc_auc', 0):.4f}, "
                   f"F1: {test_metrics.get('f1', 0):.4f}")
    
    # Save summary
    results_df = pd.DataFrame(results_summary)
    results_df.to_csv(MODEL_DIR / "models_comparison.csv", index=False)
    logger.info("\n" + "="*80)
    logger.info("TRAINING SUMMARY - ALL MODELS")
    logger.info("="*80)
    logger.info("\n" + results_df.to_string(index=False))
    logger.info("="*80)
    logger.info(f"Results saved to: {MODEL_DIR / 'models_comparison.csv'}")

if __name__ == '__main__':
    main()
