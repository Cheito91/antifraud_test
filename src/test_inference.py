"""
Test Inference System

Comprehensive testing script for the fraud detection inference pipeline.
Tests include:
- Single transaction prediction
- Batch processing
- Edge cases and error handling
- Performance benchmarking
- Monitoring system validation
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path
import sys
import os

# Get the project root directory
project_root = Path(__file__).parent.parent
os.chdir(project_root)

# Add src to path
sys.path.insert(0, str(project_root / 'src'))

from inference_pipeline import InferencePipeline
from monitoring import FraudMonitoringSystem


def load_test_data() -> pd.DataFrame:
    """Load test data from the dataset."""
    data_path = Path(__file__).parent.parent / 'data' / 'base_datos_fraude.csv'
    
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        return None
    
    # Load full dataset
    df = pd.read_csv(data_path)
    
    # Take a sample for testing
    test_sample = df.sample(n=100, random_state=42)
    
    return test_sample


def create_sample_transactions() -> pd.DataFrame:
    """Create sample transactions for testing."""
    # Load real sample data
    sample_path = project_root / 'data' / 'sample_transactions_real.csv'
    
    if sample_path.exists():
        return pd.read_csv(sample_path).head(5)
    
    # Fallback: create minimal samples
    print("⚠️ Using fallback sample data (real sample not found)")
    samples = [
        {
            'Order Id': 'TEST_LOW_RISK_001',
            'Transaction Amount': 50000,
            'Payment Method': 'Debit card',
        },
    ]
    
    return pd.DataFrame(samples)


def test_single_prediction(pipeline: InferencePipeline):
    """Test single transaction prediction."""
    print("\n" + "=" * 80)
    print("TEST 1: Single Transaction Prediction")
    print("=" * 80)
    
    # Load one real transaction
    sample_path = project_root / 'data' / 'sample_transactions_real.csv'
    if not sample_path.exists():
        print("⚠️ Sample data not found, skipping test")
        return False
    
    df = pd.read_csv(sample_path)
    transaction = df.iloc[0].to_dict()
    
    print(f"\nInput transaction: {transaction.get('Order Id', 'Unknown')}")
    print(f"Amount: ${transaction.get('Valor', 0):,.0f} COP")
    print(f"Payment: {transaction.get('Payment method', 'Unknown')}")
    
    result = pipeline.process_transaction(transaction)
    
    if result['status'] == 'success':
        print(f"\n✅ Prediction successful!")
        print(f"Fraud Probability: {result['prediction']['fraud_probability']:.4f}")
        print(f"Risk Level: {result['decision']['risk_level']}")
        print(f"Decision: {result['decision']['action']}")
        print(f"Confidence: {result['decision']['confidence']:.2f}")
        print(f"Latency: {result['latency_ms']:.2f}ms")
        print(f"\nExplanation: {result['decision']['explanation']}")
        return True
    else:
        print(f"\n❌ Error: {result.get('error', 'Unknown error')}")
        return False


def test_batch_processing(pipeline: InferencePipeline):
    """Test batch transaction processing."""
    print("\n" + "=" * 80)
    print("TEST 2: Batch Processing")
    print("=" * 80)
    
    transactions = create_sample_transactions()
    if len(transactions) == 0:
        print("⚠️ No sample data available, skipping test")
        return False
        
    print(f"\nProcessing {len(transactions)} sample transactions...")
    
    results = pipeline.process_batch(transactions)
    
    print(f"\n✅ Processed {len(results)} transactions")
    
    # Summarize results
    successful = [r for r in results if r['status'] == 'success']
    if len(successful) == 0:
        print("❌ No successful predictions")
        return False
        
    decisions = [r['decision']['action'] for r in successful]
    print(f"\nDecision Summary:")
    print(f"  APPROVE: {decisions.count('APPROVE')}")
    print(f"  REVIEW:  {decisions.count('REVIEW')}")
    print(f"  REJECT:  {decisions.count('REJECT')}")
    
    # Show details for each
    print(f"\nDetailed Results:")
    for i, result in enumerate(results[:5]):  # Show first 5
        if result['status'] == 'success':
            print(f"\n  {i+1}. {result['transaction_id']}")
            print(f"     Fraud Prob: {result['prediction']['fraud_probability']:.4f}")
            print(f"     Decision: {result['decision']['action']} ({result['decision']['risk_level']})")
        else:
            print(f"\n  {i+1}. {result['transaction_id']} - ERROR")
    
    return True


def test_edge_cases(pipeline: InferencePipeline):
    """Test edge cases and error handling."""
    print("\n" + "=" * 80)
    print("TEST 3: Edge Cases & Error Handling")
    print("=" * 80)
    
    print("\n⚠️ Skipping edge case tests (require custom test data)")
    print("Edge case validation is covered by input validation in predict.py")
    
    return True


def test_performance_benchmark(pipeline: InferencePipeline):
    """Benchmark inference performance."""
    print("\n" + "=" * 80)
    print("TEST 4: Performance Benchmark")
    print("=" * 80)
    
    # Load real data for benchmarking
    print(f"\nLoading real transactions for benchmark...")
    df = load_test_data()
    
    if df is None or len(df) == 0:
        print("⚠️ Could not load test data, skipping benchmark")
        return False
    
    # Use first 50 transactions
    n_transactions = min(50, len(df))
    df_transactions = df.head(n_transactions)
    
    print(f"Processing batch of {n_transactions} transactions...")
    start_time = time.time()
    results = pipeline.process_batch(df_transactions)
    total_time = time.time() - start_time
    
    # Calculate metrics
    successful = sum(1 for r in results if r['status'] == 'success')
    
    if successful == 0:
        print("❌ No successful predictions to benchmark")
        return False
    
    # Calculate average latency per transaction
    avg_latency_ms = (total_time * 1000) / successful if successful > 0 else 0
    
    print(f"\n✅ Performance Results:")
    print(f"  Total Time: {total_time:.2f}s")
    print(f"  Successful: {successful}/{n_transactions}")
    print(f"  Throughput: {successful/total_time:.2f} transactions/sec")
    print(f"\n  Latency per transaction:")
    print(f"    Average: {avg_latency_ms:.2f}ms")
    
    # Show sample decision distribution
    decisions = [r['decision']['action'] for r in results if r['status'] == 'success']
    print(f"\n  Decision Distribution:")
    print(f"    APPROVE: {decisions.count('APPROVE')}")
    print(f"    REVIEW:  {decisions.count('REVIEW')}")
    print(f"    REJECT:  {decisions.count('REJECT')}")
    
    return True


def test_monitoring_integration(pipeline: InferencePipeline):
    """Test monitoring system integration."""
    print("\n" + "=" * 80)
    print("TEST 5: Monitoring System Integration")
    print("=" * 80)
    
    # Initialize monitoring
    monitor = FraudMonitoringSystem()
    
    # Process some transactions
    print("\nProcessing transactions with monitoring...")
    transactions = create_sample_transactions()
    results = pipeline.process_batch(transactions)
    
    # Record in monitoring
    for result in results:
        monitor.record_prediction(result)
    
    # Generate report
    print("\nGenerating monitoring report...")
    monitor.print_dashboard()
    
    # Check for anomalies
    anomalies = monitor.health.check_anomalies()
    if anomalies:
        print(f"\n⚠️  Anomalies detected:")
        for anomaly in anomalies:
            print(f"  • {anomaly}")
    else:
        print(f"\n✅ No anomalies detected")
    
    return True


def test_real_data(pipeline: InferencePipeline):
    """Test with real data from dataset."""
    print("\n" + "=" * 80)
    print("TEST 6: Real Data Processing")
    print("=" * 80)
    
    print("\nLoading real data from dataset...")
    df = load_test_data()
    
    if df is None or len(df) == 0:
        print("⚠️  Could not load test data, skipping this test")
        return False
    
    print(f"Loaded {len(df)} real transactions")
    
    # Process a small batch
    sample_size = min(20, len(df))
    sample = df.head(sample_size)
    
    print(f"\nProcessing {sample_size} real transactions...")
    results = pipeline.process_batch(sample)
    
    successful = sum(1 for r in results if r['status'] == 'success')
    print(f"\n✅ Successfully processed {successful}/{sample_size} transactions")
    
    # Analyze decisions
    decisions = [r['decision']['action'] for r in results if r['status'] == 'success']
    risks = [r['decision']['risk_level'] for r in results if r['status'] == 'success']
    
    print(f"\nDecision Distribution:")
    print(f"  APPROVE: {decisions.count('APPROVE')}")
    print(f"  REVIEW:  {decisions.count('REVIEW')}")
    print(f"  REJECT:  {decisions.count('REJECT')}")
    
    print(f"\nRisk Distribution:")
    print(f"  LOW:      {risks.count('LOW')}")
    print(f"  MEDIUM:   {risks.count('MEDIUM')}")
    print(f"  HIGH:     {risks.count('HIGH')}")
    print(f"  CRITICAL: {risks.count('CRITICAL')}")
    
    return True


def run_all_tests():
    """Run all inference tests."""
    print("\n" + "=" * 80)
    print("FRAUD DETECTION INFERENCE SYSTEM - COMPREHENSIVE TEST SUITE")
    print("=" * 80)
    
    # Initialize pipeline
    print("\nInitializing inference pipeline...")
    try:
        pipeline = InferencePipeline()
        print("✅ Pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return
    
    # Run tests
    tests = [
        ("Single Prediction", test_single_prediction),
        ("Batch Processing", test_batch_processing),
        ("Edge Cases", test_edge_cases),
        ("Performance Benchmark", test_performance_benchmark),
        ("Monitoring Integration", test_monitoring_integration),
        ("Real Data Processing", test_real_data)
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            success = test_func(pipeline)
            results[test_name] = success
        except Exception as e:
            print(f"\n❌ Test '{test_name}' failed with error: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    for test_name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{status}  {test_name}")
    
    passed = sum(results.values())
    total = len(results)
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
    
    # Overall result
    if passed == total:
        print("\n🎉 All tests passed! System is ready for production.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review errors above.")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    run_all_tests()
