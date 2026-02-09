"""
Generate comprehensive comparison plots for all trained models.

This script creates individual figures for:
- ROC curves (individual + combined)
- Precision-Recall curves (individual + combined)
- Calibration curves (individual)
- Confusion matrices (individual)
- Metrics comparison bar charts
- Feature importance comparison
- Probability distribution plots
- Threshold analysis curves
"""

import os
import sys
sys.path.insert(0, os.path.abspath('.'))

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, brier_score_loss
)
from sklearn.calibration import calibration_curve

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

# Paths
MODEL_DIR = Path("models")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Model names
MODEL_NAMES = ['xgboost', 'lightgbm', 'random_forest', 'logistic_regression']
MODEL_DISPLAY_NAMES = {
    'xgboost': 'XGBoost',
    'lightgbm': 'LightGBM',
    'random_forest': 'Random Forest',
    'logistic_regression': 'Logistic Regression'
}

# Colors for models
COLORS = {
    'xgboost': '#1f77b4',
    'lightgbm': '#ff7f0e',
    'random_forest': '#2ca02c',
    'logistic_regression': '#d62728'
}

def load_test_data():
    """Load test data and preprocessor."""
    test_data_path = MODEL_DIR / "test_data.pkl"
    if not test_data_path.exists():
        raise FileNotFoundError(f"Test data not found at {test_data_path}")
    
    test_data = joblib.load(test_data_path)
    return test_data['X_test'], test_data['y_test'], test_data.get('feature_names', [])

def load_model(model_name):
    """Load a trained model."""
    model_path = MODEL_DIR / f"fraud_model_{model_name}.pkl"
    if not model_path.exists():
        print(f"Warning: Model not found: {model_path}")
        return None
    return joblib.load(model_path)

def get_predictions(model, X):
    """Get predictions and probabilities from model."""
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_scores = model.decision_function(X)
        y_proba = (y_scores - y_scores.min()) / (y_scores.max() - y_scores.min())
    else:
        y_proba = model.predict(X).astype(float)
    
    return y_proba

def plot_combined_roc(results, y_test):
    """Plot combined ROC curves for all models."""
    plt.figure(figsize=(10, 8))
    
    for model_name, data in results.items():
        fpr, tpr, _ = roc_curve(y_test, data['y_proba'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, 
                label=f"{MODEL_DISPLAY_NAMES[model_name]} (AUC = {roc_auc:.4f})",
                color=COLORS[model_name])
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curves_combined.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / 'roc_curves_combined.png'}")

def plot_individual_roc(model_name, y_test, y_proba):
    """Plot individual ROC curve for a model."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, color=COLORS[model_name],
            label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {MODEL_DISPLAY_NAMES[model_name]}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"roc_curve_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / f'roc_curve_{model_name}.png'}")

def plot_combined_pr(results, y_test):
    """Plot combined Precision-Recall curves."""
    plt.figure(figsize=(10, 8))
    
    baseline = y_test.sum() / len(y_test)
    
    for model_name, data in results.items():
        precision, recall, _ = precision_recall_curve(y_test, data['y_proba'])
        pr_auc = average_precision_score(y_test, data['y_proba'])
        plt.plot(recall, precision, linewidth=2,
                label=f"{MODEL_DISPLAY_NAMES[model_name]} (AP = {pr_auc:.4f})",
                color=COLORS[model_name])
    
    plt.axhline(y=baseline, color='k', linestyle='--', linewidth=1, alpha=0.5,
               label=f'Baseline (Fraud Rate = {baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall (Sensitivity)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="best", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pr_curves_combined.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / 'pr_curves_combined.png'}")

def plot_individual_pr(model_name, y_test, y_proba):
    """Plot individual Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    baseline = y_test.sum() / len(y_test)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, color=COLORS[model_name],
            label=f'PR Curve (AP = {pr_auc:.4f})')
    plt.axhline(y=baseline, color='k', linestyle='--', linewidth=1, alpha=0.5,
               label=f'Baseline = {baseline:.3f}')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - {MODEL_DISPLAY_NAMES[model_name]}', 
             fontsize=14, fontweight='bold')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"pr_curve_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / f'pr_curve_{model_name}.png'}")

def plot_calibration_curve(model_name, y_test, y_proba):
    """Plot calibration curve for a model."""
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy='uniform')
    brier = brier_score_loss(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(prob_pred, prob_true, marker='o', linewidth=2, markersize=8,
            color=COLORS[model_name], label=f'{MODEL_DISPLAY_NAMES[model_name]}')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Perfect Calibration')
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Fraction of Positives', fontsize=12)
    plt.title(f'Calibration Curve - {MODEL_DISPLAY_NAMES[model_name]}\n(Brier Score = {brier:.4f})',
             fontsize=14, fontweight='bold')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"calibration_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / f'calibration_{model_name}.png'}")

def plot_confusion_matrix(model_name, y_test, y_proba, threshold=0.5):
    """Plot confusion matrix for a model."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
               xticklabels=['Legitimate', 'Fraud'],
               yticklabels=['Legitimate', 'Fraud'])
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {MODEL_DISPLAY_NAMES[model_name]}\n(Threshold = {threshold:.2f})',
             fontsize=14, fontweight='bold')
    
    # Add percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    for i in range(2):
        for j in range(2):
            plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]*100:.1f}%)',
                    ha='center', va='center', fontsize=10, color='gray')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"confusion_matrix_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / f'confusion_matrix_{model_name}.png'}")

def plot_metrics_comparison(results, y_test):
    """Plot bar chart comparing all metrics across models."""
    metrics_data = []
    
    for model_name, data in results.items():
        y_proba = data['y_proba']
        
        # Calculate metrics at optimal threshold (F1)
        thresholds = np.linspace(0, 1, 100)
        f1_scores = []
        for t in thresholds:
            y_pred = (y_proba >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1_scores.append(f1)
        
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        y_pred = (y_proba >= best_threshold).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_scores[best_idx]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        pr_auc = average_precision_score(y_test, y_proba)
        
        metrics_data.append({
            'Model': MODEL_DISPLAY_NAMES[model_name],
            'ROC-AUC': roc_auc,
            'PR-AUC': pr_auc,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Specificity': specificity
        })
    
    df = pd.DataFrame(metrics_data)
    
    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    metrics = ['ROC-AUC', 'PR-AUC', 'Precision', 'Recall', 'F1-Score', 'Specificity']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        bars = ax.bar(df['Model'], df[metric], 
                     color=[COLORS[name] for name in results.keys()])
        ax.set_ylabel(metric, fontsize=11, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_xticklabels(df['Model'], rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Model Performance Comparison - All Metrics', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "metrics_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / 'metrics_comparison.png'}")
    
    # Save metrics table
    df.to_csv(FIG_DIR.parent / "model_metrics_comparison.csv", index=False)
    print(f"Saved: {FIG_DIR.parent / 'model_metrics_comparison.csv'}")
    
    return df

def plot_probability_distributions(results, y_test):
    """Plot predicted probability distributions by class."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (model_name, data) in enumerate(results.items()):
        ax = axes[idx]
        y_proba = data['y_proba']
        
        # Separate by class
        fraud_probs = y_proba[y_test == 1]
        legit_probs = y_proba[y_test == 0]
        
        ax.hist(legit_probs, bins=50, alpha=0.6, label='Legitimate', color='blue', density=True)
        ax.hist(fraud_probs, bins=50, alpha=0.6, label='Fraud', color='red', density=True)
        ax.set_xlabel('Predicted Probability', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'{MODEL_DISPLAY_NAMES[model_name]}', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Predicted Probability Distributions by Class', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "probability_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / 'probability_distributions.png'}")

def plot_threshold_analysis(model_name, y_test, y_proba):
    """Plot precision, recall, and F1 vs threshold."""
    thresholds = np.linspace(0, 1, 100)
    precisions = []
    recalls = []
    f1_scores = []
    
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    
    # Find optimal threshold
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions, linewidth=2, label='Precision', color='blue')
    plt.plot(thresholds, recalls, linewidth=2, label='Recall', color='green')
    plt.plot(thresholds, f1_scores, linewidth=2, label='F1-Score', color='red')
    plt.axvline(x=best_threshold, color='k', linestyle='--', linewidth=1, alpha=0.5,
               label=f'Optimal Threshold = {best_threshold:.3f}')
    plt.xlabel('Classification Threshold', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title(f'Threshold Analysis - {MODEL_DISPLAY_NAMES[model_name]}', 
             fontsize=14, fontweight='bold')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"threshold_analysis_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / f'threshold_analysis_{model_name}.png'}")

def plot_feature_importance_comparison(model_names, feature_names):
    """Plot feature importance comparison for tree-based models."""
    importances = {}
    
    for model_name in model_names:
        if model_name == 'logistic_regression':
            continue
            
        model = load_model(model_name)
        if model is None:
            continue
            
        if hasattr(model, 'feature_importances_'):
            importances[model_name] = model.feature_importances_
    
    if not importances:
        print("No tree-based models with feature importance found")
        return
    
    # Get top N features
    top_n = 15
    
    # Create comparison plot
    n_models = len(importances)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8), sharey=True)
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, importance) in enumerate(importances.items()):
        # Get top features
        if len(feature_names) == len(importance):
            feat_imp_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            })
        else:
            feat_imp_df = pd.DataFrame({
                'feature': [f'Feature {i}' for i in range(len(importance))],
                'importance': importance
            })
        
        feat_imp_df = feat_imp_df.sort_values('importance', ascending=False).head(top_n)
        
        ax = axes[idx]
        ax.barh(feat_imp_df['feature'], feat_imp_df['importance'], color=COLORS[model_name])
        ax.set_xlabel('Importance', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Feature', fontsize=11)
        ax.set_title(f'{MODEL_DISPLAY_NAMES[model_name]}', fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle(f'Top {top_n} Feature Importance Comparison', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG_DIR / 'feature_importance_comparison.png'}")

def main():
    print("="*80)
    print("GENERATING MODEL COMPARISON VISUALIZATIONS")
    print("="*80)
    
    # Load test data
    print("\nLoading test data...")
    X_test, y_test, feature_names = load_test_data()
    print(f"Test set size: {len(y_test)}")
    print(f"Fraud rate: {y_test.mean():.2%}")
    
    # Load models and get predictions
    print("\nLoading models and generating predictions...")
    results = {}
    
    for model_name in MODEL_NAMES:
        model = load_model(model_name)
        if model is None:
            continue
        
        print(f"  - {MODEL_DISPLAY_NAMES[model_name]}")
        y_proba = get_predictions(model, X_test)
        results[model_name] = {
            'model': model,
            'y_proba': y_proba
        }
    
    if not results:
        print("ERROR: No models found! Train models first with train_all_models.py")
        return
    
    print(f"\nLoaded {len(results)} models")
    
    # Generate plots
    print("\nGenerating comparison plots...")
    print("-" * 80)
    
    # Combined plots
    print("\n[1/10] Combined ROC curves")
    plot_combined_roc(results, y_test)
    
    print("\n[2/10] Combined PR curves")
    plot_combined_pr(results, y_test)
    
    print("\n[3/10] Metrics comparison")
    metrics_df = plot_metrics_comparison(results, y_test)
    
    print("\n[4/10] Probability distributions")
    plot_probability_distributions(results, y_test)
    
    print("\n[5/10] Feature importance comparison")
    plot_feature_importance_comparison(list(results.keys()), feature_names)
    
    # Individual model plots
    print("\n[6/10] Individual ROC curves")
    for model_name in results.keys():
        plot_individual_roc(model_name, y_test, results[model_name]['y_proba'])
    
    print("\n[7/10] Individual PR curves")
    for model_name in results.keys():
        plot_individual_pr(model_name, y_test, results[model_name]['y_proba'])
    
    print("\n[8/10] Calibration curves")
    for model_name in results.keys():
        plot_calibration_curve(model_name, y_test, results[model_name]['y_proba'])
    
    print("\n[9/10] Confusion matrices")
    for model_name in results.keys():
        plot_confusion_matrix(model_name, y_test, results[model_name]['y_proba'])
    
    print("\n[10/10] Threshold analysis")
    for model_name in results.keys():
        plot_threshold_analysis(model_name, y_test, results[model_name]['y_proba'])
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nGenerated {len(list(FIG_DIR.glob('*.png')))} figures in: {FIG_DIR}")
    print("\nModel Performance Summary:")
    print(metrics_df.to_string(index=False))
    print("\n" + "="*80)
    print("COMPLETE - All visualizations saved successfully")
    print("="*80)

if __name__ == '__main__':
    main()
