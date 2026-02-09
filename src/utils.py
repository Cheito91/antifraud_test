"""
Utility functions and helper classes for the fraud detection system.
"""

import os
import yaml
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime

import joblib
import pandas as pd
from pythonjsonlogger import jsonlogger


class Config:
    """
    Configuration manager for loading and accessing system configuration.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary loaded from YAML file.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path (Optional[str]): Path to configuration file. 
                If None, uses CONFIG_PATH environment variable.
        """
        if config_path is None:
            config_path = os.getenv("CONFIG_PATH", "config/config.yaml")
        
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dict[str, Any]: Configuration dictionary.
            
        Raises:
            FileNotFoundError: If configuration file doesn't exist.
        """
        config_file = Path(self.config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key using dot notation.
        
        Args:
            key (str): Configuration key in dot notation (e.g., 'model.params.max_depth').
            default (Any): Default value if key not found.
            
        Returns:
            Any: Configuration value.
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default
        
        return value
    
    def __getitem__(self, key: str) -> Any:
        """
        Get configuration section.
        
        Args:
            key (str): Configuration section key.
            
        Returns:
            Any: Configuration section.
        """
        return self.config[key]


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: str = "INFO",
    json_format: bool = True
) -> logging.Logger:
    """
    Set up a logger with JSON formatting and file output.
    
    Args:
        name (str): Logger name.
        log_file (Optional[str]): Path to log file. If None, logs to console only.
        level (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        json_format (bool): Whether to use JSON formatting.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatters
    if json_format:
        formatter = jsonlogger.JsonFormatter(
            '%(timestamp)s %(name)s %(levelname)s %(message)s',
            timestamp=True
        )
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_model(model: Any, filepath: str) -> None:
    """
    Save a model to disk using joblib.
    
    Args:
        model (Any): Model object to save.
        filepath (str): Path where model will be saved.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, filepath)
    logger = logging.getLogger(__name__)
    logger.info(f"Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load a model from disk using joblib.
    
    Args:
        filepath (str): Path to saved model.
        
    Returns:
        Any: Loaded model object.
        
    Raises:
        FileNotFoundError: If model file doesn't exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model = joblib.load(filepath)
    logger = logging.getLogger(__name__)
    logger.info(f"Model loaded from {filepath}")
    
    return model


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """
    Save metrics to a JSON file.
    
    Args:
        metrics (Dict[str, Any]): Metrics dictionary.
        filepath (str): Path where metrics will be saved.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to native Python types
    metrics = convert_numpy_types(metrics)
    
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> Dict[str, Any]:
    """
    Load metrics from a JSON file.
    
    Args:
        filepath (str): Path to metrics file.
        
    Returns:
        Dict[str, Any]: Metrics dictionary.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Metrics file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def convert_numpy_types(obj: Any) -> Any:
    """
    Recursively convert numpy types to native Python types for JSON serialization.
    
    Args:
        obj (Any): Object to convert.
        
    Returns:
        Any: Converted object with native Python types.
    """
    import numpy as np
    
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def ensure_directory(path: str) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path (str): Directory path.
        
    Returns:
        Path: Path object for the directory.
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_timestamp() -> str:
    """
    Get current timestamp in ISO format.
    
    Returns:
        str: Current timestamp.
    """
    return datetime.now().isoformat()


class Timer:
    """
    Context manager for timing code execution.
    
    Example:
        >>> with Timer() as timer:
        ...     # some code
        ...     pass
        >>> print(f"Elapsed time: {timer.elapsed:.2f}s")
    """
    
    def __init__(self):
        """Initialize timer."""
        self.start_time = None
        self.end_time = None
        self.elapsed = None
    
    def __enter__(self):
        """Start timer."""
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, *args):
        """Stop timer and calculate elapsed time."""
        self.end_time = datetime.now()
        self.elapsed = (self.end_time - self.start_time).total_seconds()


def calculate_fraud_stats(y_true: pd.Series) -> Dict[str, Any]:
    """
    Calculate fraud statistics from labels.
    
    Args:
        y_true (pd.Series): True labels.
        
    Returns:
        Dict[str, Any]: Fraud statistics including counts and percentages.
    """
    total = len(y_true)
    fraud_count = y_true.sum()
    legitimate_count = total - fraud_count
    
    return {
        "total_transactions": int(total),
        "fraud_count": int(fraud_count),
        "legitimate_count": int(legitimate_count),
        "fraud_rate": float(fraud_count / total) if total > 0 else 0.0,
        "imbalance_ratio": float(legitimate_count / fraud_count) if fraud_count > 0 else 0.0
    }
