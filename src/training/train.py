"""
Main training script for fraud detection model.

Orchestrates the complete training pipeline including data loading,
preprocessing, model training, evaluation, and artifact saving.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any

import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils import (
    Config, setup_logger, save_model, save_metrics,
    Timer, calculate_fraud_stats
)
from src.preprocessing import FraudDataLoader, FraudPreprocessor
from src.training.model import ModelTrainer, ModelEvaluator, HyperparameterTuner


def create_target_variable(df: pd.DataFrame) -> pd.Series:
    """
    Create target variable for fraud detection.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        
    Returns:
        pd.Series: Binary fraud labels (1 = fraud, 0 = legitimate).
    """
    # Create fraud label based on response code
    fraud_labels = pd.Series(0, index=df.index, name='is_fraud')
    
    if 'Response code' in df.columns:
        # Fraud: ANTIFRAUD_REJECTED
        fraud_labels = (df['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
    
    return fraud_labels


def split_data(
    df: pd.DataFrame,
    target: pd.Series,
    config: Config
) -> tuple:
    """
    Split data into train, validation, and test sets.
    
    Args:
        df (pd.DataFrame): Feature dataframe.
        target (pd.Series): Target variable.
        config (Config): Configuration object.
        
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    test_size = config.get('training.test_size', 0.2)
    val_size = config.get('training.validation_size', 0.2)
    random_state = config.get('training.random_state', 42)
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        df, target,
        test_size=test_size,
        random_state=random_state,
        stratify=target
    )
    
    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        random_state=random_state,
        stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def main(args):
    """
    Main training pipeline.
    
    Args:
        args: Command line arguments.
    """
    # Setup
    config = Config(args.config)
    logger = setup_logger(
        'fraud_detection.training',
        log_file=config.get('logging.file', 'logs/training.log'),
        level=config.get('logging.level', 'INFO')
    )
    
    logger.info("=" * 80)
    logger.info("Starting Fraud Detection Model Training Pipeline")
    logger.info("=" * 80)
    
    with Timer() as total_timer:
        # 1. Load data
        logger.info("Step 1: Loading data")
        with Timer() as timer:
            data_loader = FraudDataLoader(args.data_path)
            df = data_loader.load()
            
            # Get basic info
            data_info = data_loader.get_basic_info()
            logger.info(f"Dataset shape: {df.shape}")
            logger.info(f"Memory usage: {data_info['memory_usage_mb']:.2f} MB")
        logger.info(f"Data loading completed in {timer.elapsed:.2f}s")
        
        # 2. Create target variable
        logger.info("Step 2: Creating target variable")
        target = create_target_variable(df)
        
        # Log fraud statistics
        fraud_stats = calculate_fraud_stats(target)
        logger.info(f"Fraud statistics: {fraud_stats}")
        
        # 3. Split data
        logger.info("Step 3: Splitting data")
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            df, target, config
        )
        
        logger.info(f"Train set: {X_train.shape}, Fraud rate: {y_train.mean():.4f}")
        logger.info(f"Val set: {X_val.shape}, Fraud rate: {y_val.mean():.4f}")
        logger.info(f"Test set: {X_test.shape}, Fraud rate: {y_test.mean():.4f}")
        
        # 4. Preprocessing
        logger.info("Step 4: Preprocessing data")
        with Timer() as timer:
            preprocessor = FraudPreprocessor(config['preprocessing'])
            
            X_train_processed = preprocessor.fit_transform(X_train, y_train)
            X_val_processed = preprocessor.transform(X_val)
            X_test_processed = preprocessor.transform(X_test)
            
            logger.info(f"Processed feature shape: {X_train_processed.shape}")
            logger.info(f"Feature names: {preprocessor.feature_names_[:10]}...")
        logger.info(f"Preprocessing completed in {timer.elapsed:.2f}s")
        
        # Save preprocessor
        preprocessor_path = Path(config.get('paths.models', 'models')) / 'preprocessor.pkl'
        save_model(preprocessor, str(preprocessor_path))
        
        # 5. Hyperparameter tuning (optional)
        if config.get('model.tuning.enabled', False) and not args.skip_tuning:
            logger.info("Step 5: Hyperparameter tuning")
            with Timer() as timer:
                tuner = HyperparameterTuner(config)
                best_params = tuner.tune(
                    X_train_processed, y_train,
                    X_val_processed, y_val,
                    n_trials=config.get('model.tuning.n_trials', 50)
                )
                
                # Update config with best params
                config.config['model']['params'].update(best_params)
            logger.info(f"Hyperparameter tuning completed in {timer.elapsed:.2f}s")
        else:
            logger.info("Step 5: Skipping hyperparameter tuning")
        
        # 6. Train model
        logger.info("Step 6: Training final model")
        with Timer() as timer:
            trainer = ModelTrainer(config)
            model = trainer.train(
                X_train_processed, y_train,
                X_val_processed, y_val
            )
        logger.info(f"Model training completed in {timer.elapsed:.2f}s")
        
        # 7. Optimize threshold
        logger.info("Step 7: Optimizing classification threshold")
        optimal_threshold = trainer.optimize_threshold(X_val_processed, y_val)
        
        # 8. Evaluate model
        logger.info("Step 8: Evaluating model")
        evaluator = ModelEvaluator(config)
        
        # Evaluation on validation set
        val_metrics = evaluator.evaluate(
            model, X_val_processed, y_val, optimal_threshold
        )
        logger.info(f"Validation ROC-AUC: {val_metrics['roc_auc']:.4f}")
        logger.info(f"Validation F1: {val_metrics['f1']:.4f}")
        
        # Evaluation on test set
        test_metrics = evaluator.evaluate(
            model, X_test_processed, y_test, optimal_threshold
        )
        logger.info(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
        logger.info(f"Test F1: {test_metrics['f1']:.4f}")
        
        # Cross-validation (optional)
        if config.get('training.cross_validation.enabled', False):
            logger.info("Performing cross-validation")
            cv_results = evaluator.cross_validate_model(
                model, X_train_processed, y_train,
                cv_folds=config.get('training.cross_validation.n_splits', 5)
            )
            logger.info(f"CV ROC-AUC: {cv_results['roc_auc_mean']:.4f} ± {cv_results['roc_auc_std']:.4f}")
        
        # 9. Save artifacts
        logger.info("Step 9: Saving artifacts")
        models_dir = Path(config.get('paths.models', 'models'))
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = models_dir / 'fraud_model.pkl'
        save_model(model, str(model_path))
        
        # Save metrics
        all_metrics = {
            'validation': val_metrics,
            'test': test_metrics,
            'optimal_threshold': optimal_threshold,
            'fraud_stats': fraud_stats,
            'data_info': {
                'train_size': len(X_train),
                'val_size': len(X_val),
                'test_size': len(X_test),
                'n_features': X_train_processed.shape[1]
            }
        }
        
        if config.get('training.cross_validation.enabled', False):
            all_metrics['cross_validation'] = cv_results
        
        metrics_path = models_dir / 'metrics.json'
        save_metrics(all_metrics, str(metrics_path))
        
        # Save feature importance
        if trainer.feature_importance is not None:
            importance_path = models_dir / 'feature_importance.csv'
            trainer.feature_importance.to_csv(importance_path, index=False)
            logger.info(f"Feature importance saved to {importance_path}")
    
    logger.info("=" * 80)
    logger.info(f"Training pipeline completed successfully in {total_timer.elapsed:.2f}s")
    logger.info("=" * 80)
    
    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Model: {config.get('model.name')}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train_processed.shape[1]}")
    print(f"\nTest Set Performance:")
    print(f"  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1-Score: {test_metrics['f1']:.4f}")
    print(f"\nBusiness Metrics:")
    print(f"  Frauds Caught: {test_metrics['business_metrics']['frauds_caught']}")
    print(f"  Frauds Missed: {test_metrics['business_metrics']['frauds_missed']}")
    print(f"  Legitimate Blocked: {test_metrics['business_metrics']['legitimate_transactions_blocked']}")
    print(f"  Detection Rate: {test_metrics['business_metrics']['fraud_detection_rate']:.2%}")
    print(f"\nModel saved to: {model_path}")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train fraud detection model')
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/base_datos_fraude.csv',
        help='Path to training data'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--skip-tuning',
        action='store_true',
        help='Skip hyperparameter tuning'
    )
    
    args = parser.parse_args()
    main(args)
