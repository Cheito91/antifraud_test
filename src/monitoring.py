"""
Monitoring System for Fraud Detection

This module provides monitoring capabilities including:
- Performance metrics tracking
- Data drift detection
- Model health monitoring
- Alert generation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from pathlib import Path
import json
import logging
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """Monitor system performance metrics."""
    
    def __init__(self, window_size: int = 1000):
        """
        Initialize performance monitor.
        
        Args:
            window_size (int): Size of the rolling window for metrics.
        """
        self.window_size = window_size
        self.latencies = deque(maxlen=window_size)
        self.predictions_count = 0
        self.errors_count = 0
        self.start_time = datetime.now()
    
    def record_prediction(self, latency_ms: float, had_error: bool = False):
        """Record a prediction event."""
        self.latencies.append(latency_ms)
        self.predictions_count += 1
        if had_error:
            self.errors_count += 1
    
    def get_metrics(self) -> Dict:
        """Get current performance metrics."""
        if not self.latencies:
            return {}
        
        latencies = list(self.latencies)
        uptime = (datetime.now() - self.start_time).total_seconds()
        
        return {
            'predictions_count': self.predictions_count,
            'errors_count': self.errors_count,
            'error_rate': self.errors_count / self.predictions_count if self.predictions_count > 0 else 0,
            'uptime_seconds': uptime,
            'throughput_per_second': self.predictions_count / uptime if uptime > 0 else 0,
            'latency': {
                'mean_ms': np.mean(latencies),
                'median_ms': np.median(latencies),
                'p95_ms': np.percentile(latencies, 95),
                'p99_ms': np.percentile(latencies, 99),
                'min_ms': np.min(latencies),
                'max_ms': np.max(latencies)
            }
        }


class DataDriftMonitor:
    """Monitor for data drift detection."""
    
    def __init__(self, baseline_stats: Optional[Dict] = None):
        """
        Initialize drift monitor.
        
        Args:
            baseline_stats (Dict, optional): Baseline statistics for comparison.
        """
        self.baseline_stats = baseline_stats or {}
        self.recent_distributions = {}
    
    def set_baseline(self, data: pd.DataFrame):
        """
        Set baseline statistics from training data.
        
        Args:
            data (pd.DataFrame): Baseline data.
        """
        self.baseline_stats = {
            'numerical': {},
            'categorical': {}
        }
        
        # Numerical features
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            self.baseline_stats['numerical'][col] = {
                'mean': float(data[col].mean()),
                'std': float(data[col].std()),
                'min': float(data[col].min()),
                'max': float(data[col].max()),
                'q25': float(data[col].quantile(0.25)),
                'q50': float(data[col].quantile(0.50)),
                'q75': float(data[col].quantile(0.75))
            }
        
        # Categorical features
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            self.baseline_stats['categorical'][col] = data[col].value_counts(normalize=True).to_dict()
        
        logger.info(f"Baseline set with {len(numerical_cols)} numerical and "
                   f"{len(categorical_cols)} categorical features")
    
    def detect_drift(self, data: pd.DataFrame, threshold: float = 0.1) -> Dict:
        """
        Detect data drift in new data.
        
        Args:
            data (pd.DataFrame): New data to check.
            threshold (float): Drift threshold (relative change).
            
        Returns:
            Dict: Drift detection results.
        """
        if not self.baseline_stats:
            logger.warning("No baseline set. Call set_baseline() first.")
            return {'drift_detected': False, 'reason': 'No baseline available'}
        
        drift_results = {
            'drift_detected': False,
            'drifted_features': [],
            'details': {}
        }
        
        # Check numerical features
        for col, baseline in self.baseline_stats['numerical'].items():
            if col not in data.columns:
                continue
            
            current_mean = data[col].mean()
            current_std = data[col].std()
            
            # Calculate relative change
            mean_change = abs(current_mean - baseline['mean']) / (baseline['mean'] + 1e-10)
            std_change = abs(current_std - baseline['std']) / (baseline['std'] + 1e-10)
            
            if mean_change > threshold or std_change > threshold:
                drift_results['drift_detected'] = True
                drift_results['drifted_features'].append(col)
                drift_results['details'][col] = {
                    'type': 'numerical',
                    'baseline_mean': baseline['mean'],
                    'current_mean': float(current_mean),
                    'mean_change_pct': float(mean_change * 100),
                    'baseline_std': baseline['std'],
                    'current_std': float(current_std),
                    'std_change_pct': float(std_change * 100)
                }
        
        # Check categorical features
        for col, baseline_dist in self.baseline_stats['categorical'].items():
            if col not in data.columns:
                continue
            
            current_dist = data[col].value_counts(normalize=True).to_dict()
            
            # Calculate distribution change (Jensen-Shannon divergence approximation)
            all_categories = set(baseline_dist.keys()) | set(current_dist.keys())
            
            divergence = 0
            for cat in all_categories:
                p = baseline_dist.get(cat, 0)
                q = current_dist.get(cat, 0)
                if p > 0 or q > 0:
                    m = (p + q) / 2
                    if p > 0:
                        divergence += p * np.log2(p / m) / 2 if m > 0 else 0
                    if q > 0:
                        divergence += q * np.log2(q / m) / 2 if m > 0 else 0
            
            if divergence > threshold:
                drift_results['drift_detected'] = True
                drift_results['drifted_features'].append(col)
                drift_results['details'][col] = {
                    'type': 'categorical',
                    'divergence': float(divergence),
                    'new_categories': list(set(current_dist.keys()) - set(baseline_dist.keys())),
                    'missing_categories': list(set(baseline_dist.keys()) - set(current_dist.keys()))
                }
        
        return drift_results


class ModelHealthMonitor:
    """Monitor model health and prediction patterns."""
    
    def __init__(self, window_size: int = 1000):
        """
        Initialize model health monitor.
        
        Args:
            window_size (int): Size of rolling window.
        """
        self.window_size = window_size
        self.predictions = deque(maxlen=window_size)
        self.decisions = deque(maxlen=window_size)
    
    def record_prediction(self, fraud_probability: float, decision: str):
        """Record a prediction and decision."""
        self.predictions.append(fraud_probability)
        self.decisions.append(decision)
    
    def get_health_metrics(self) -> Dict:
        """Get model health metrics."""
        if not self.predictions:
            return {}
        
        predictions = list(self.predictions)
        decisions = list(self.decisions)
        
        return {
            'prediction_distribution': {
                'mean': float(np.mean(predictions)),
                'median': float(np.median(predictions)),
                'std': float(np.std(predictions)),
                'min': float(np.min(predictions)),
                'max': float(np.max(predictions))
            },
            'decision_distribution': {
                'approve': decisions.count('APPROVE'),
                'review': decisions.count('REVIEW'),
                'reject': decisions.count('REJECT'),
                'approve_rate': decisions.count('APPROVE') / len(decisions),
                'review_rate': decisions.count('REVIEW') / len(decisions),
                'reject_rate': decisions.count('REJECT') / len(decisions)
            },
            'total_samples': len(predictions)
        }
    
    def check_anomalies(self) -> List[str]:
        """Check for anomalous patterns."""
        anomalies = []
        
        if not self.predictions or len(self.predictions) < 100:
            return anomalies
        
        predictions = list(self.predictions)
        decisions = list(self.decisions)
        
        # Check if too many high-risk predictions
        high_risk_rate = sum(1 for p in predictions if p > 0.7) / len(predictions)
        if high_risk_rate > 0.3:
            anomalies.append(f"HIGH: {high_risk_rate:.1%} of predictions are high-risk (>70%)")
        
        # Check if rejection rate is too high
        reject_rate = decisions.count('REJECT') / len(decisions)
        if reject_rate > 0.2:
            anomalies.append(f"WARNING: {reject_rate:.1%} rejection rate (threshold: 20%)")
        
        # Check if predictions are too concentrated
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)
        if std_pred < 0.1:
            anomalies.append(f"WARNING: Low prediction variance (std={std_pred:.3f})")
        
        return anomalies


class FraudMonitoringSystem:
    """Complete monitoring system for fraud detection."""
    
    def __init__(self, log_dir: str = 'logs', baseline_data: Optional[pd.DataFrame] = None):
        """
        Initialize monitoring system.
        
        Args:
            log_dir (str): Directory for logs.
            baseline_data (pd.DataFrame, optional): Baseline data for drift detection.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.performance = PerformanceMonitor()
        self.drift = DataDriftMonitor()
        self.health = ModelHealthMonitor()
        
        if baseline_data is not None:
            self.drift.set_baseline(baseline_data)
        
        logger.info("Monitoring system initialized")
    
    def record_prediction(self, result: Dict):
        """
        Record a prediction result.
        
        Args:
            result (Dict): Prediction result from inference pipeline.
        """
        # Performance metrics
        latency = result.get('latency_ms', 0)
        had_error = result.get('status') == 'error'
        self.performance.record_prediction(latency, had_error)
        
        # Model health metrics
        if not had_error:
            fraud_prob = result['prediction']['fraud_probability']
            decision = result['decision']['action']
            self.health.record_prediction(fraud_prob, decision)
    
    def check_drift(self, recent_data: pd.DataFrame) -> Dict:
        """
        Check for data drift.
        
        Args:
            recent_data (pd.DataFrame): Recent transaction data.
            
        Returns:
            Dict: Drift detection results.
        """
        return self.drift.detect_drift(recent_data)
    
    def generate_report(self) -> Dict:
        """
        Generate comprehensive monitoring report.
        
        Returns:
            Dict: Complete monitoring report.
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'performance': self.performance.get_metrics(),
            'model_health': self.health.get_health_metrics(),
            'anomalies': self.health.check_anomalies()
        }
        
        # Save report
        report_file = self.log_dir / f'monitoring_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Monitoring report saved to {report_file}")
        
        return report
    
    def print_dashboard(self):
        """Print monitoring dashboard to console."""
        perf = self.performance.get_metrics()
        health = self.health.get_health_metrics()
        anomalies = self.health.check_anomalies()
        
        print("\n" + "=" * 80)
        print("FRAUD DETECTION MONITORING DASHBOARD")
        print("=" * 80)
        
        print("\n📊 PERFORMANCE METRICS")
        print("-" * 80)
        if perf:
            print(f"Total Predictions: {perf['predictions_count']}")
            print(f"Error Rate: {perf['error_rate']:.2%}")
            print(f"Throughput: {perf['throughput_per_second']:.2f} predictions/sec")
            print(f"Uptime: {perf['uptime_seconds']:.0f} seconds")
            print(f"\nLatency:")
            print(f"  Mean: {perf['latency']['mean_ms']:.2f}ms")
            print(f"  Median: {perf['latency']['median_ms']:.2f}ms")
            print(f"  P95: {perf['latency']['p95_ms']:.2f}ms")
            print(f"  P99: {perf['latency']['p99_ms']:.2f}ms")
        
        print("\n🏥 MODEL HEALTH")
        print("-" * 80)
        if health:
            print(f"Sample Size: {health['total_samples']}")
            print(f"\nPrediction Distribution:")
            print(f"  Mean: {health['prediction_distribution']['mean']:.4f}")
            print(f"  Median: {health['prediction_distribution']['median']:.4f}")
            print(f"  Std Dev: {health['prediction_distribution']['std']:.4f}")
            print(f"\nDecision Distribution:")
            print(f"  APPROVE: {health['decision_distribution']['approve']} ({health['decision_distribution']['approve_rate']:.1%})")
            print(f"  REVIEW:  {health['decision_distribution']['review']} ({health['decision_distribution']['review_rate']:.1%})")
            print(f"  REJECT:  {health['decision_distribution']['reject']} ({health['decision_distribution']['reject_rate']:.1%})")
        
        print("\n⚠️  ANOMALIES")
        print("-" * 80)
        if anomalies:
            for anomaly in anomalies:
                print(f"  • {anomaly}")
        else:
            print("  ✅ No anomalies detected")
        
        print("\n" + "=" * 80)


if __name__ == '__main__':
    # Example usage
    print("=" * 80)
    print("MONITORING SYSTEM - TEST")
    print("=" * 80)
    
    # Initialize monitoring
    monitor = FraudMonitoringSystem()
    
    # Simulate predictions
    print("\nSimulating 100 predictions...")
    for i in range(100):
        # Simulate result
        fraud_prob = np.random.beta(2, 5)  # Skewed towards low values
        
        if fraud_prob < 0.3:
            decision = 'APPROVE'
        elif fraud_prob < 0.7:
            decision = 'REVIEW'
        else:
            decision = 'REJECT'
        
        result = {
            'status': 'success' if np.random.random() > 0.01 else 'error',
            'latency_ms': np.random.lognormal(2, 0.5),
            'prediction': {
                'fraud_probability': fraud_prob
            },
            'decision': {
                'action': decision
            }
        }
        
        monitor.record_prediction(result)
    
    # Display dashboard
    monitor.print_dashboard()
    
    # Generate report
    print("\nGenerating monitoring report...")
    report = monitor.generate_report()
    print(f"Report saved to: logs/")
    
    print("\n" + "=" * 80)
    print("Test completed successfully!")
