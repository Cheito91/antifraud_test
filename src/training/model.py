"""
Model training module for fraud detection.

Handles model training, hyperparameter tuning, evaluation, and model selection.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import logging

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
import optuna

from src.utils import Config, setup_logger, save_model, save_metrics, Timer
from src.preprocessing import FraudDataLoader, FraudPreprocessor

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trainer class for fraud detection models.
    
    Handles model training, validation, and hyperparameter optimization.
    """
    
    def __init__(self, config: Config):
        """
        Initialize model trainer.
        
        Args:
            config (Config): Configuration object.
        """
        self.config = config
        self.model = None
        self.best_threshold = 0.5
        self.feature_importance = None
        self.logger = logging.getLogger(__name__)
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> Any:
        """
        Train fraud detection model.
        
        Args:
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training labels.
            X_val (Optional[pd.DataFrame]): Validation features.
            y_val (Optional[pd.Series]): Validation labels.
            
        Returns:
            Any: Trained model.
        """
        self.logger.info("Starting model training")
        
        # Get model configuration
        model_name = self.config.get('model.name', 'xgboost')
        model_params = self.config.get('model.params', {})
        
        # Handle class imbalance
        X_train, y_train = self._handle_imbalance(X_train, y_train)
        
        # Initialize model
        self.model = self._create_model(model_name, model_params)
        
        # Train model
        if model_name in ['xgboost', 'lightgbm'] and X_val is not None:
            # Use validation set for early stopping
            self.model = self._train_with_validation(
                X_train, y_train, X_val, y_val
            )
        else:
            self.logger.info(f"Training {model_name} model")
            self.model.fit(X_train, y_train)
        
        # Extract feature importance
        self._extract_feature_importance(X_train.columns)
        
        self.logger.info("Model training completed")
        
        return self.model
    
    def _create_model(self, model_name: str, params: Dict[str, Any]) -> Any:
        """
        Create model instance based on configuration.
        
        Args:
            model_name (str): Model name.
            params (Dict[str, Any]): Model parameters.
            
        Returns:
            Any: Model instance.
        """
        if model_name == 'xgboost':
            return xgb.XGBClassifier(**params)
        elif model_name == 'lightgbm':
            return lgb.LGBMClassifier(**params)
        elif model_name == 'random_forest':
            return RandomForestClassifier(**params)
        elif model_name == 'logistic_regression':
            return LogisticRegression(**params)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    def _handle_imbalance(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle class imbalance in training data.
        
        Args:
            X (pd.DataFrame): Training features.
            y (pd.Series): Training labels.
            
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Balanced features and labels.
        """
        strategy = self.config.get('training.imbalance.strategy', 'smote')
        
        if strategy == 'none':
            return X, y
        
        self.logger.info(f"Applying {strategy} for class imbalance")
        
        original_size = len(X)
        
        if strategy == 'smote':
            sampler = SMOTE(random_state=42)
        elif strategy == 'adasyn':
            sampler = ADASYN(random_state=42)
        elif strategy == 'undersampling':
            sampler = RandomUnderSampler(random_state=42)
        else:
            return X, y
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        self.logger.info(
            f"Resampled from {original_size} to {len(X_resampled)} samples. "
            f"Fraud ratio: {y_resampled.mean():.3f}"
        )
        
        return X_resampled, y_resampled
    
    def _train_with_validation(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> Any:
        """
        Train model with validation set for early stopping.
        
        Args:
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training labels.
            X_val (pd.DataFrame): Validation features.
            y_val (pd.Series): Validation labels.
            
        Returns:
            Any: Trained model.
        """
        model_name = self.config.get('model.name', 'xgboost')
        early_stopping_rounds = self.config.get('training.early_stopping.rounds', 20)
        
        self.logger.info(f"Training {model_name} with early stopping")
        
        if model_name == 'xgboost':
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )
        elif model_name == 'lightgbm':
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)]
            )
        
        return self.model
    
    def _extract_feature_importance(self, feature_names: List[str]) -> None:
        """
        Extract and store feature importance.
        
        Args:
            feature_names (List[str]): List of feature names.
        """
        try:
            if hasattr(self.model, 'feature_importances_'):
                importance = self.model.feature_importances_
                self.feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                self.logger.info(
                    f"Top 5 features: {self.feature_importance.head()['feature'].tolist()}"
                )
        except Exception as e:
            self.logger.warning(f"Could not extract feature importance: {e}")
    
    def optimize_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> float:
        """
        Optimize classification threshold based on validation set.
        
        Args:
            X_val (pd.DataFrame): Validation features.
            y_val (pd.Series): Validation labels.
            
        Returns:
            float: Optimal threshold.
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Get prediction probabilities
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics for different thresholds
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_score = -np.inf
        best_threshold = 0.5
        
        cost_matrix = self.config.get('evaluation.cost_matrix', {})
        fp_cost = cost_matrix.get('false_positive_cost', 1)
        fn_cost = cost_matrix.get('false_negative_cost', 10)
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # Calculate cost-based score
            tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
            cost = fp * fp_cost + fn * fn_cost
            score = -cost  # Minimize cost
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        self.best_threshold = best_threshold
        self.logger.info(f"Optimal threshold: {best_threshold:.3f}")
        
        return best_threshold


class ModelEvaluator:
    """
    Evaluator class for model performance assessment.
    
    Calculates comprehensive metrics and generates evaluation reports.
    """
    
    def __init__(self, config: Config):
        """
        Initialize model evaluator.
        
        Args:
            config (Config): Configuration object.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def evaluate(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Evaluate model performance on test set.
        
        Args:
            model (Any): Trained model.
            X_test (pd.DataFrame): Test features.
            y_test (pd.Series): Test labels.
            threshold (float): Classification threshold.
            
        Returns:
            Dict[str, Any]: Evaluation metrics.
        """
        self.logger.info("Evaluating model performance")
        
        # Predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
            'average_precision': float(average_precision_score(y_test, y_pred_proba)),
            'threshold': float(threshold)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = {
            'tn': int(cm[0, 0]),
            'fp': int(cm[0, 1]),
            'fn': int(cm[1, 0]),
            'tp': int(cm[1, 1])
        }
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        metrics['classification_report'] = report
        
        # Business metrics
        metrics['business_metrics'] = self._calculate_business_metrics(
            y_test, y_pred, y_pred_proba
        )
        
        self.logger.info(f"Evaluation complete. ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def _calculate_business_metrics(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        y_pred_proba: np.ndarray
    ) -> Dict[str, Any]:
        """
        Calculate business-specific metrics.
        
        Args:
            y_true (pd.Series): True labels.
            y_pred (pd.Series): Predicted labels.
            y_pred_proba (np.ndarray): Prediction probabilities.
            
        Returns:
            Dict[str, Any]: Business metrics.
        """
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Cost calculation
        cost_matrix = self.config.get('evaluation.cost_matrix', {})
        fp_cost = cost_matrix.get('false_positive_cost', 1)
        fn_cost = cost_matrix.get('false_negative_cost', 10)
        
        total_cost = fp * fp_cost + fn * fn_cost
        
        # Detection rate
        fraud_detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # False alarm rate
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        return {
            'total_cost': float(total_cost),
            'fraud_detection_rate': float(fraud_detection_rate),
            'false_alarm_rate': float(false_alarm_rate),
            'legitimate_transactions_blocked': int(fp),
            'frauds_caught': int(tp),
            'frauds_missed': int(fn)
        }
    
    def cross_validate_model(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Perform cross-validation.
        
        Args:
            model (Any): Model to evaluate.
            X (pd.DataFrame): Features.
            y (pd.Series): Labels.
            cv_folds (int): Number of CV folds.
            
        Returns:
            Dict[str, Any]: Cross-validation results.
        """
        self.logger.info(f"Performing {cv_folds}-fold cross-validation")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        cv_results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        
        # Aggregate results
        results = {}
        for metric in scoring:
            test_key = f'test_{metric}'
            train_key = f'train_{metric}'
            
            results[f'{metric}_mean'] = float(cv_results[test_key].mean())
            results[f'{metric}_std'] = float(cv_results[test_key].std())
            results[f'{metric}_train_mean'] = float(cv_results[train_key].mean())
        
        self.logger.info(f"CV ROC-AUC: {results['roc_auc_mean']:.4f} ± {results['roc_auc_std']:.4f}")
        
        return results


class HyperparameterTuner:
    """
    Hyperparameter optimization using Optuna.
    
    Finds optimal model parameters through Bayesian optimization.
    """
    
    def __init__(self, config: Config):
        """
        Initialize hyperparameter tuner.
        
        Args:
            config (Config): Configuration object.
        """
        self.config = config
        self.best_params = None
        self.study = None
        self.logger = logging.getLogger(__name__)
    
    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_trials: int = 50
    ) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning.
        
        Args:
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training labels.
            X_val (pd.DataFrame): Validation features.
            y_val (pd.Series): Validation labels.
            n_trials (int): Number of optimization trials.
            
        Returns:
            Dict[str, Any]: Best parameters found.
        """
        self.logger.info(f"Starting hyperparameter tuning with {n_trials} trials")
        
        model_name = self.config.get('model.name', 'xgboost')
        
        # Create objective function
        def objective(trial):
            params = self._suggest_params(trial, model_name)
            
            # Create and train model
            model = self._create_model(model_name, params)
            model.fit(X_train, y_train)
            
            # Evaluate on validation set
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            score = roc_auc_score(y_val, y_pred_proba)
            
            return score
        
        # Run optimization
        self.study = optuna.create_study(direction='maximize')
        self.study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params = self.study.best_params
        
        self.logger.info(
            f"Best ROC-AUC: {self.study.best_value:.4f} with params: {self.best_params}"
        )
        
        return self.best_params
    
    def _suggest_params(self, trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
        """
        Suggest hyperparameters for trial.
        
        Args:
            trial (optuna.Trial): Optuna trial object.
            model_name (str): Model name.
            
        Returns:
            Dict[str, Any]: Suggested parameters.
        """
        if model_name == 'xgboost':
            return {
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0, 1),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'random_state': 42,
                'eval_metric': 'auc'
            }
        elif model_name == 'lightgbm':
            return {
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'random_state': 42
            }
        else:
            return {}
    
    def _create_model(self, model_name: str, params: Dict[str, Any]) -> Any:
        """
        Create model with given parameters.
        
        Args:
            model_name (str): Model name.
            params (Dict[str, Any]): Model parameters.
            
        Returns:
            Any: Model instance.
        """
        if model_name == 'xgboost':
            return xgb.XGBClassifier(**params)
        elif model_name == 'lightgbm':
            return lgb.LGBMClassifier(**params)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
