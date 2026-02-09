"""
Complete Inference Pipeline for Fraud Detection

This module provides an end-to-end pipeline for fraud detection that includes:
- Input validation
- Preprocessing
- Prediction
- Decision making
- Logging and monitoring
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
from datetime import datetime
from pathlib import Path
import logging
import json
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from predict import FraudPredictor
from decision_engine import DecisionEngine, DecisionThresholds

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    End-to-end inference pipeline for fraud detection.
    
    This pipeline handles the complete flow from raw transaction data
    to final decision with monitoring and logging.
    """
    
    def __init__(self,
                 model_name: str = 'random_forest',
                 thresholds: Optional[DecisionThresholds] = None,
                 enable_monitoring: bool = True,
                 log_dir: str = 'logs'):
        """
        Initialize the inference pipeline.
        
        Args:
            model_name (str): Name of the model to use.
            thresholds (DecisionThresholds, optional): Custom decision thresholds.
            enable_monitoring (bool): Enable monitoring and logging.
            log_dir (str): Directory for log files.
        """
        self.model_name = model_name
        self.enable_monitoring = enable_monitoring
        self.log_dir = Path(log_dir)
        
        # Create log directory
        if self.enable_monitoring:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.predictions_log = self.log_dir / 'predictions.jsonl'
            self.metrics_log = self.log_dir / 'metrics.jsonl'
        
        # Initialize components
        logger.info(f"Initializing Inference Pipeline with model: {model_name}")
        self.predictor = self._load_predictor(model_name)
        self.decision_engine = DecisionEngine(thresholds)
        
        # Performance tracking
        self.total_predictions = 0
        self.total_latency_ms = 0
        
        logger.info("Inference Pipeline initialized successfully")
    
    def _load_predictor(self, model_name: str) -> FraudPredictor:
        """Load the fraud predictor."""
        model_path = f'models/fraud_model_{model_name}.pkl'
        preprocessor_path = 'models/preprocessor.pkl'
        
        return FraudPredictor(
            model_path=model_path,
            preprocessor_path=preprocessor_path
        )
    
    def process_transaction(self, transaction: Dict) -> Dict:
        """
        Process a single transaction through the complete pipeline.
        
        Args:
            transaction (Dict): Raw transaction data.
            
        Returns:
            Dict: Complete result with prediction and decision.
        """
        start_time = datetime.now()
        
        try:
            # Step 1: Validate input
            validation_result = self._validate_transaction(transaction)
            if not validation_result['is_valid']:
                return {
                    'status': 'error',
                    'error': validation_result['error'],
                    'transaction_id': transaction.get('Order Id', 'unknown')
                }
            
            # Step 2: Make prediction
            prediction = self.predictor.predict_single(transaction)
            
            # Step 3: Make decision
            transaction_data = {
                'Valor': transaction.get('Valor'),
                'additional_rules': transaction.get('additional_rules', {})
            }
            decision_result = self.decision_engine.make_decision_with_explanation(
                prediction['fraud_probability'],
                transaction_data
            )
            
            # Combine results
            result = {
                'status': 'success',
                'transaction_id': prediction['transaction_id'],
                'timestamp': prediction['timestamp'],
                'prediction': {
                    'fraud_probability': prediction['fraud_probability'],
                    'model_version': prediction['model_version']
                },
                'decision': {
                    'action': decision_result['decision'],
                    'risk_level': decision_result['risk_level'],
                    'confidence': decision_result['confidence'],
                    'explanation': decision_result['explanation'],
                    'recommended_action': decision_result['recommended_action']
                }
            }
            
            # Add top features if available
            if 'top_features' in prediction:
                result['prediction']['top_features'] = prediction['top_features']
            
            # Calculate latency
            latency_ms = (datetime.now() - start_time).total_seconds() * 1000
            result['latency_ms'] = latency_ms
            
            # Log and monitor
            if self.enable_monitoring:
                self._log_prediction(result)
                self._update_metrics(latency_ms)
            
            self.total_predictions += 1
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing transaction: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'transaction_id': transaction.get('Order Id', 'unknown'),
                'timestamp': datetime.now().isoformat()
            }
    
    def process_batch(self, transactions: Union[pd.DataFrame, List[Dict]]) -> List[Dict]:
        """
        Process a batch of transactions.
        
        Args:
            transactions (Union[pd.DataFrame, List[Dict]]): Batch of transactions.
            
        Returns:
            List[Dict]: List of results for each transaction.
        """
        start_time = datetime.now()
        
        # Convert to DataFrame if needed
        if isinstance(transactions, list):
            df = pd.DataFrame(transactions)
        else:
            df = transactions
        
        logger.info(f"Processing batch of {len(df)} transactions")
        
        # Make predictions
        predictions = self.predictor.predict_batch(df)
        
        # Make decisions
        results = []
        for i, pred in enumerate(predictions):
            transaction_data = {
                'Valor': df.iloc[i].get('Valor'),
                'additional_rules': df.iloc[i].get('additional_rules', {}) if isinstance(df.iloc[i].get('additional_rules'), dict) else {}
            }
            
            decision_result = self.decision_engine.make_decision_with_explanation(
                pred['fraud_probability'],
                transaction_data
            )
            
            result = {
                'status': 'success',
                'transaction_id': pred['transaction_id'],
                'timestamp': pred['timestamp'],
                'prediction': {
                    'fraud_probability': pred['fraud_probability'],
                    'model_version': pred['model_version']
                },
                'decision': {
                    'action': decision_result['decision'],
                    'risk_level': decision_result['risk_level'],
                    'confidence': decision_result['confidence'],
                    'explanation': decision_result['explanation']
                }
            }
            
            results.append(result)
        
        # Calculate batch latency
        batch_latency_ms = (datetime.now() - start_time).total_seconds() * 1000
        avg_latency = batch_latency_ms / len(results)
        
        logger.info(f"Batch processed in {batch_latency_ms:.2f}ms "
                   f"({avg_latency:.2f}ms per transaction)")
        
        # Log batch metrics
        if self.enable_monitoring:
            self._log_batch_metrics(results, batch_latency_ms)
        
        self.total_predictions += len(results)
        
        return results
    
    def _validate_transaction(self, transaction: Dict) -> Dict:
        """
        Validate transaction data.
        
        Args:
            transaction (Dict): Transaction to validate.
            
        Returns:
            Dict: Validation result.
        """
        required_fields = [
            'Order Id', 'Transaction type', 'Card type', 'Valor',
            'Processing value', 'mes', 'Merchant Id', 'Account Id'
        ]
        
        missing_fields = [field for field in required_fields if field not in transaction]
        
        if missing_fields:
            return {
                'is_valid': False,
                'error': f"Missing required fields: {missing_fields}"
            }
        
        # Validate data types
        try:
            if not isinstance(transaction['Valor'], (int, float)) or transaction['Valor'] < 0:
                return {
                    'is_valid': False,
                    'error': "Valor must be a positive number"
                }
            
            if not isinstance(transaction['mes'], int) or not (1 <= transaction['mes'] <= 12):
                return {
                    'is_valid': False,
                    'error': "mes must be an integer between 1 and 12"
                }
        except (TypeError, ValueError) as e:
            return {
                'is_valid': False,
                'error': f"Data type validation failed: {str(e)}"
            }
        
        return {'is_valid': True}
    
    def _log_prediction(self, result: Dict):
        """Log prediction to file."""
        try:
            with open(self.predictions_log, 'a') as f:
                f.write(json.dumps(result) + '\n')
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
    
    def _update_metrics(self, latency_ms: float):
        """Update performance metrics."""
        self.total_latency_ms += latency_ms
    
    def _log_batch_metrics(self, results: List[Dict], batch_latency_ms: float):
        """Log batch processing metrics."""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'batch_size': len(results),
            'batch_latency_ms': batch_latency_ms,
            'avg_latency_ms': batch_latency_ms / len(results),
            'decisions': {
                'approve': sum(1 for r in results if r['decision']['action'] == 'APPROVE'),
                'review': sum(1 for r in results if r['decision']['action'] == 'REVIEW'),
                'reject': sum(1 for r in results if r['decision']['action'] == 'REJECT')
            }
        }
        
        try:
            with open(self.metrics_log, 'a') as f:
                f.write(json.dumps(metrics) + '\n')
        except Exception as e:
            logger.error(f"Error logging metrics: {e}")
    
    def get_stats(self) -> Dict:
        """
        Get pipeline statistics.
        
        Returns:
            Dict: Performance and usage statistics.
        """
        stats = {
            'model_name': self.model_name,
            'total_predictions': self.total_predictions,
            'monitoring_enabled': self.enable_monitoring
        }
        
        if self.total_predictions > 0:
            stats['avg_latency_ms'] = self.total_latency_ms / self.total_predictions
        
        return stats


if __name__ == '__main__':
    # Example usage
    print("=" * 80)
    print("INFERENCE PIPELINE - TEST")
    print("=" * 80)
    
    # Initialize pipeline
    pipeline = InferencePipeline(model_name='random_forest', enable_monitoring=True)
    
    # Test single transaction
    print("\n1. Single Transaction Test")
    print("-" * 80)
    
    sample_transaction = {
        'Order Id': 'TEST_001',
        'Transaction type': 'AUTHORIZATION_AND_CAPTURE',
        'Card type': 'DEBIT',
        'Valor': 250000,
        'Processing value': 250000,
        'mes': 6,
        'Merchant Id': 12345,
        'Account Id': 67890,
        'Days to deposit': 2
    }
    
    result = pipeline.process_transaction(sample_transaction)
    
    print(f"Transaction ID: {result['transaction_id']}")
    print(f"Status: {result['status']}")
    print(f"Fraud Probability: {result['prediction']['fraud_probability']:.4f}")
    print(f"Decision: {result['decision']['action']}")
    print(f"Risk Level: {result['decision']['risk_level']}")
    print(f"Confidence: {result['decision']['confidence']:.2%}")
    print(f"Latency: {result['latency_ms']:.2f}ms")
    print(f"Explanation: {result['decision']['explanation']}")
    
    # Test batch
    print("\n2. Batch Processing Test")
    print("-" * 80)
    
    batch_transactions = [
        {**sample_transaction, 'Order Id': f'TEST_{i:03d}', 'Valor': 100000 + i * 50000}
        for i in range(5)
    ]
    
    batch_results = pipeline.process_batch(batch_transactions)
    
    print(f"Batch size: {len(batch_results)}")
    for res in batch_results:
        print(f"  {res['transaction_id']}: {res['decision']['action']} "
              f"(prob={res['prediction']['fraud_probability']:.3f})")
    
    # Statistics
    print("\n3. Pipeline Statistics")
    print("-" * 80)
    
    stats = pipeline.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print(f"Logs saved to: {pipeline.log_dir}")
