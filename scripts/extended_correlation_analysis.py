"""
Extended Correlation Analysis for Fraud Detection Features

This script generates comprehensive correlation analysis including:
- Feature-to-feature correlation matrix
- Feature-to-target correlation
- Multicollinearity detection
- Feature interaction analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
import logging
import sys

# Add src to path for loading preprocessor
sys.path.insert(0, '.')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_processed_data():
    """Load preprocessed test data with features and target."""
    logger.info("Loading raw data and preprocessing...")
    
    # Load raw data directly
    data = pd.read_csv('data/base_datos_fraude.csv', low_memory=False)
    logger.info(f"Loaded raw data: {data.shape}")
    
    # Create target
    data['is_fraud'] = (data['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
    
    # Split data (use same split as training)
    from sklearn.model_selection import train_test_split
    
    X = data.drop(columns=['is_fraud'])
    y = data['is_fraud']
    
    # 60/20/20 split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    logger.info(f"Test split: {len(X_test)} samples")
    
    # Load preprocessor and transform
    preprocessor = joblib.load('models/preprocessor.pkl')
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Processed {len(X_test_processed)} samples with {len(X_test_processed.columns)} features")
    return X_test_processed, y_test

def calculate_correlation_matrix(X, y):
    """Calculate full correlation matrix including target."""
    logger.info("Calculating correlation matrix...")
    
    # Combine features and target
    df = X.copy()
    df['TARGET_is_fraud'] = y
    
    # Calculate correlation
    corr_matrix = df.corr()
    
    return corr_matrix

def plot_full_correlation_matrix(corr_matrix, output_path):
    """Plot complete correlation matrix with all features."""
    logger.info("Plotting full correlation matrix...")
    
    fig, ax = plt.subplots(figsize=(16, 14))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    # Plot heatmap
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
        ax=ax
    )
    
    plt.title('Extended Correlation Matrix - All Features + Target', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Features', fontsize=12, fontweight='bold')
    plt.ylabel('Features', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_path}")
    plt.close()

def plot_target_correlation(corr_matrix, output_path):
    """Plot correlation of all features with target variable."""
    logger.info("Plotting feature-target correlations...")
    
    # Extract target correlations
    target_corr = corr_matrix['TARGET_is_fraud'].drop('TARGET_is_fraud').sort_values(ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create color map based on correlation strength
    colors = ['darkred' if x > 0 else 'darkblue' for x in target_corr]
    
    # Plot horizontal bar chart
    bars = ax.barh(range(len(target_corr)), target_corr.values, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, target_corr.values)):
        ax.text(val + 0.01 if val > 0 else val - 0.01, i, f'{val:.3f}', 
                va='center', ha='left' if val > 0 else 'right', fontsize=9, fontweight='bold')
    
    ax.set_yticks(range(len(target_corr)))
    ax.set_yticklabels(target_corr.index, fontsize=10)
    ax.set_xlabel('Correlation with Fraud (TARGET)', fontsize=12, fontweight='bold')
    ax.set_title('Feature Correlation with Fraud Target', fontsize=14, fontweight='bold', pad=15)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.grid(axis='x', alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='darkred', alpha=0.7, label='Positive (↑ Feature → ↑ Fraud)'),
        Patch(facecolor='darkblue', alpha=0.7, label='Negative (↑ Feature → ↓ Fraud)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_path}")
    plt.close()
    
    return target_corr

def detect_multicollinearity(corr_matrix, threshold=0.8):
    """Detect highly correlated feature pairs (multicollinearity)."""
    logger.info(f"Detecting multicollinearity (threshold: {threshold})...")
    
    # Remove target from analysis
    feature_corr = corr_matrix.drop('TARGET_is_fraud', axis=0).drop('TARGET_is_fraud', axis=1)
    
    # Find high correlations
    high_corr_pairs = []
    for i in range(len(feature_corr.columns)):
        for j in range(i+1, len(feature_corr.columns)):
            corr_value = feature_corr.iloc[i, j]
            if abs(corr_value) >= threshold:
                high_corr_pairs.append({
                    'Feature 1': feature_corr.columns[i],
                    'Feature 2': feature_corr.columns[j],
                    'Correlation': corr_value,
                    'Abs_Correlation': abs(corr_value)
                })
    
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values('Abs_Correlation', ascending=False)
    
    return high_corr_df

def plot_multicollinearity(high_corr_df, output_path):
    """Plot multicollinearity detection results."""
    if len(high_corr_df) == 0:
        logger.info("No multicollinearity detected!")
        return
    
    logger.info(f"Plotting {len(high_corr_df)} high correlation pairs...")
    
    fig, ax = plt.subplots(figsize=(14, max(6, len(high_corr_df) * 0.4)))
    
    # Create labels
    labels = [f"{row['Feature 1']}\n↔\n{row['Feature 2']}" 
              for _, row in high_corr_df.iterrows()]
    
    colors = ['darkred' if x > 0 else 'darkblue' for x in high_corr_df['Correlation']]
    
    bars = ax.barh(range(len(high_corr_df)), high_corr_df['Correlation'].values, 
                   color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, high_corr_df['Correlation'].values)):
        ax.text(val + 0.02 if val > 0 else val - 0.02, i, f'{val:.3f}', 
                va='center', ha='left' if val > 0 else 'right', 
                fontsize=10, fontweight='bold')
    
    ax.set_yticks(range(len(high_corr_df)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
    ax.set_title('Multicollinearity Detection - Highly Correlated Feature Pairs', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.axvline(x=0.8, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Threshold (±0.8)')
    ax.axvline(x=-0.8, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.grid(axis='x', alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_path}")
    plt.close()

def plot_correlation_clusters(corr_matrix, output_path):
    """Plot correlation matrix with hierarchical clustering."""
    logger.info("Plotting clustered correlation matrix...")
    
    # Remove target for clustering
    feature_corr = corr_matrix.drop('TARGET_is_fraud', axis=0).drop('TARGET_is_fraud', axis=1)
    
    # Fill any NaN values with 0 (can happen with constant columns)
    feature_corr = feature_corr.fillna(0)
    
    # Check for infinite values
    if not np.isfinite(feature_corr.values).all():
        logger.warning("Found infinite values in correlation matrix, replacing with 0")
        feature_corr = feature_corr.replace([np.inf, -np.inf], 0)
    
    try:
        # Create clustermap
        g = sns.clustermap(
            feature_corr,
            method='ward',
            metric='euclidean',
            cmap='RdBu_r',
            center=0,
            vmin=-1,
            vmax=1,
            annot=True,
            fmt='.2f',
            figsize=(14, 12),
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
            dendrogram_ratio=0.15,
            annot_kws={"size": 8}
        )
        
        g.fig.suptitle('Hierarchical Clustering of Feature Correlations', 
                       fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {output_path}")
        plt.close()
    except Exception as e:
        logger.error(f"Could not create clustermap: {e}")
        logger.info("Skipping clustered correlation matrix...")

def analyze_feature_groups(corr_matrix):
    """Analyze correlation patterns within feature groups."""
    logger.info("Analyzing feature group correlations...")
    
    # Define feature groups
    groups = {
        'Identification': ['Order Id', 'Merchant Id', 'Account Id'],
        'Temporal': ['mes'],
        'Amount_Original': ['Valor', 'Processing value'],
        'Amount_Transformed': ['transaction_amount_log', 'transaction_amount_sqrt'],
        'Amount_Derived': ['value_difference', 'value_ratio'],
        'Transaction_Type': ['is_refund', 'is_auth_capture'],
        'Card_Type': ['is_credit', 'is_debit'],
        'Processing': ['Days to deposit']
    }
    
    results = []
    
    for group_name, features in groups.items():
        available_features = [f for f in features if f in corr_matrix.columns]
        
        if len(available_features) < 2:
            continue
        
        # Get correlations within group
        group_corr = corr_matrix.loc[available_features, available_features]
        
        # Calculate average correlation within group (excluding diagonal)
        mask = np.triu(np.ones_like(group_corr, dtype=bool), k=1)
        group_values = group_corr.where(mask).values.flatten()
        group_values = group_values[~np.isnan(group_values)]
        
        if len(group_values) > 0:
            results.append({
                'Group': group_name,
                'N_Features': len(available_features),
                'Avg_Correlation': np.mean(np.abs(group_values)),
                'Max_Correlation': np.max(np.abs(group_values)),
                'Features': ', '.join(available_features)
            })
    
    group_df = pd.DataFrame(results).sort_values('Avg_Correlation', ascending=False)
    
    return group_df

def plot_group_correlations(group_df, output_path):
    """Plot average correlations within feature groups."""
    logger.info("Plotting feature group correlations...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Average correlation
    bars1 = ax1.barh(range(len(group_df)), group_df['Avg_Correlation'].values,
                     color='steelblue', alpha=0.7, edgecolor='black')
    
    for i, (bar, val) in enumerate(zip(bars1, group_df['Avg_Correlation'].values)):
        ax1.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10, fontweight='bold')
    
    ax1.set_yticks(range(len(group_df)))
    ax1.set_yticklabels(group_df['Group'], fontsize=11)
    ax1.set_xlabel('Average Absolute Correlation', fontsize=12, fontweight='bold')
    ax1.set_title('Within-Group Feature Correlations (Average)', fontsize=13, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Plot 2: Max correlation
    bars2 = ax2.barh(range(len(group_df)), group_df['Max_Correlation'].values,
                     color='darkorange', alpha=0.7, edgecolor='black')
    
    for i, (bar, val) in enumerate(zip(bars2, group_df['Max_Correlation'].values)):
        ax2.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10, fontweight='bold')
    
    ax2.set_yticks(range(len(group_df)))
    ax2.set_yticklabels(group_df['Group'], fontsize=11)
    ax2.set_xlabel('Maximum Absolute Correlation', fontsize=12, fontweight='bold')
    ax2.set_title('Within-Group Feature Correlations (Maximum)', fontsize=13, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_path}")
    plt.close()

def generate_correlation_summary(corr_matrix, target_corr, high_corr_df, group_df):
    """Generate text summary of correlation analysis."""
    logger.info("Generating correlation summary...")
    
    summary = []
    summary.append("=" * 80)
    summary.append("EXTENDED CORRELATION ANALYSIS SUMMARY")
    summary.append("=" * 80)
    summary.append("")
    
    # Target correlations
    summary.append("1. FEATURE-TARGET CORRELATIONS")
    summary.append("-" * 80)
    summary.append("\nTop 5 Positive Correlations (↑ Feature → ↑ Fraud):")
    for i, (feat, val) in enumerate(target_corr.head(5).items(), 1):
        summary.append(f"  {i}. {feat:30s} : {val:+.4f}")
    
    summary.append("\nTop 5 Negative Correlations (↑ Feature → ↓ Fraud):")
    for i, (feat, val) in enumerate(target_corr.tail(5).items(), 1):
        summary.append(f"  {i}. {feat:30s} : {val:+.4f}")
    
    summary.append("")
    summary.append("2. MULTICOLLINEARITY DETECTION")
    summary.append("-" * 80)
    if len(high_corr_df) > 0:
        summary.append(f"\nFound {len(high_corr_df)} highly correlated feature pairs (|r| ≥ 0.8):")
        for i, row in high_corr_df.head(10).iterrows():
            summary.append(f"  • {row['Feature 1']} ↔ {row['Feature 2']}: {row['Correlation']:+.4f}")
        summary.append("\n⚠️  Consider removing one feature from each pair to reduce multicollinearity")
    else:
        summary.append("\n✅ No multicollinearity detected (all |r| < 0.8)")
    
    summary.append("")
    summary.append("3. FEATURE GROUP ANALYSIS")
    summary.append("-" * 80)
    for _, row in group_df.iterrows():
        summary.append(f"\n{row['Group']}:")
        summary.append(f"  Features: {row['Features']}")
        summary.append(f"  Avg correlation: {row['Avg_Correlation']:.4f}")
        summary.append(f"  Max correlation: {row['Max_Correlation']:.4f}")
    
    summary.append("")
    summary.append("4. CORRELATION STATISTICS")
    summary.append("-" * 80)
    feature_corr = corr_matrix.drop('TARGET_is_fraud', axis=0).drop('TARGET_is_fraud', axis=1)
    upper_triangle = feature_corr.where(np.triu(np.ones_like(feature_corr, dtype=bool), k=1))
    correlations = upper_triangle.values.flatten()
    correlations = correlations[~np.isnan(correlations)]
    
    summary.append(f"  Total feature pairs: {len(correlations)}")
    summary.append(f"  Mean |correlation|: {np.mean(np.abs(correlations)):.4f}")
    summary.append(f"  Median |correlation|: {np.median(np.abs(correlations)):.4f}")
    summary.append(f"  Max |correlation|: {np.max(np.abs(correlations)):.4f}")
    summary.append(f"  Pairs with |r| > 0.5: {np.sum(np.abs(correlations) > 0.5)}")
    summary.append(f"  Pairs with |r| > 0.8: {np.sum(np.abs(correlations) > 0.8)}")
    
    summary.append("")
    summary.append("=" * 80)
    
    return "\n".join(summary)

def main():
    """Main execution function."""
    print("=" * 80)
    print("EXTENDED CORRELATION ANALYSIS")
    print("=" * 80)
    print()
    
    # Create output directory
    output_dir = Path('reports/figures/correlation')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    X_test, y_test = load_processed_data()
    
    # Calculate correlation matrix
    corr_matrix = calculate_correlation_matrix(X_test, y_test)
    
    # Save correlation matrix
    corr_matrix.to_csv('reports/correlation_matrix.csv')
    logger.info("Saved: reports/correlation_matrix.csv")
    
    # Generate plots
    print("\nGenerating visualizations...")
    print("-" * 80)
    
    # 1. Full correlation matrix
    plot_full_correlation_matrix(
        corr_matrix,
        output_dir / 'correlation_matrix_full.png'
    )
    
    # 2. Target correlations
    target_corr = plot_target_correlation(
        corr_matrix,
        output_dir / 'correlation_target.png'
    )
    
    # 3. Multicollinearity detection
    high_corr_df = detect_multicollinearity(corr_matrix, threshold=0.8)
    if len(high_corr_df) > 0:
        high_corr_df.to_csv('reports/multicollinearity_pairs.csv', index=False)
        logger.info("Saved: reports/multicollinearity_pairs.csv")
        plot_multicollinearity(
            high_corr_df,
            output_dir / 'correlation_multicollinearity.png'
        )
    
    # 4. Clustered correlation matrix
    plot_correlation_clusters(
        corr_matrix,
        output_dir / 'correlation_clustered.png'
    )
    
    # 5. Feature group analysis
    group_df = analyze_feature_groups(corr_matrix)
    group_df.to_csv('reports/feature_group_correlations.csv', index=False)
    logger.info("Saved: reports/feature_group_correlations.csv")
    plot_group_correlations(
        group_df,
        output_dir / 'correlation_groups.png'
    )
    
    # Generate summary
    summary = generate_correlation_summary(corr_matrix, target_corr, high_corr_df, group_df)
    
    # Save summary
    with open('reports/correlation_analysis_summary.txt', 'w') as f:
        f.write(summary)
    logger.info("Saved: reports/correlation_analysis_summary.txt")
    
    # Print summary
    print()
    print(summary)
    
    print()
    print("=" * 80)
    print("COMPLETE - All correlation analyses saved")
    print("=" * 80)
    print()
    print("Generated files:")
    print(f"  • {output_dir / 'correlation_matrix_full.png'}")
    print(f"  • {output_dir / 'correlation_target.png'}")
    if len(high_corr_df) > 0:
        print(f"  • {output_dir / 'correlation_multicollinearity.png'}")
    print(f"  • {output_dir / 'correlation_clustered.png'}")
    print(f"  • {output_dir / 'correlation_groups.png'}")
    print(f"  • reports/correlation_matrix.csv")
    print(f"  • reports/correlation_analysis_summary.txt")
    print(f"  • reports/feature_group_correlations.csv")
    if len(high_corr_df) > 0:
        print(f"  • reports/multicollinearity_pairs.csv")
    print()

if __name__ == '__main__':
    main()
