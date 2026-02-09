"""
Generate Exploratory Data Analysis (EDA) visualizations for fraud detection.

This script creates visualizations for:
- Fraud distribution
- Amount distribution by fraud status
- Fraud rate by card type
- Fraud rate by transaction type
- Missing values analysis
- Statistical summary dashboard
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 9
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

# Paths
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    """Load and prepare data."""
    print("Loading data...")
    data = pd.read_csv('data/base_datos_fraude.csv', low_memory=False)
    
    # Create fraud label
    data['fraud'] = (data['Response code'] == 'ANTIFRAUD_REJECTED').astype(int)
    
    print(f"Dataset loaded: {len(data):,} transactions")
    print(f"Fraud rate: {data['fraud'].mean()*100:.2f}%")
    
    return data

def plot_fraud_distribution(data):
    """Plot fraud vs legitimate distribution - PIE CHART ONLY."""
    print("\n1. Generating fraud distribution plot (pie chart only)...")
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Count and percentages
    fraud_counts = data['fraud'].value_counts()
    colors = ['#2ca02c', '#d62728']
    
    # Pie chart only
    wedges, texts, autotexts = ax.pie([fraud_counts[0], fraud_counts[1]], 
            labels=['Legitimate', 'Fraud'],
            colors=colors,
            autopct='%1.2f%%',
            startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'},
            explode=(0, 0.05))
    
    # Add counts to labels
    for i, (label, count) in enumerate(zip(['Legitimate', 'Fraud'], [fraud_counts[0], fraud_counts[1]])):
        texts[i].set_text(f'{label}\n({count:,} txn)')
        texts[i].set_fontsize(11)
    
    ax.set_title('Fraud Distribution', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_fraud_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '01_fraud_distribution.png'}")

def plot_amount_distribution(data):
    """Plot amount distribution - 99TH PERCENTILE HISTOGRAM ONLY."""
    print("\n2. Generating amount distribution plot (99th percentile only)...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    fraud_data = data[data['fraud'] == 1]['Valor']
    legit_data = data[data['fraud'] == 0]['Valor']
    
    # Remove extreme outliers for better visualization (99th percentile)
    fraud_data_clean = fraud_data[fraud_data < fraud_data.quantile(0.99)]
    legit_data_clean = legit_data[legit_data < legit_data.quantile(0.99)]
    
    # Histogram only
    ax.hist(legit_data_clean, bins=50, alpha=0.6, label='Legitimate', color='#2ca02c', edgecolor='black')
    ax.hist(fraud_data_clean, bins=50, alpha=0.6, label='Fraud', color='#d62728', edgecolor='black')
    ax.set_xlabel('Transaction Amount (COP)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax.set_title('Amount Distribution (99th percentile)', fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    
    # Add summary statistics as text box
    stats_text = f'Fraud Mean: ${fraud_data.mean():,.0f}\nLegit Mean: ${legit_data.mean():,.0f}'
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_amount_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '06_amount_distribution.png'}")

def plot_fraud_by_card_type(data):
    """Plot fraud by card type - VOLUME STACKED BAR ONLY."""
    print("\n3. Generating fraud by card type plot (volume only)...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate fraud stats
    card_stats = data.groupby('Card type')['fraud'].agg(['sum', 'count', 'mean'])
    card_stats = card_stats.sort_values('count', ascending=False)
    
    # Stacked bar - Count only
    legit_counts = card_stats['count'] - card_stats['sum']
    fraud_counts = card_stats['sum']
    
    x = np.arange(len(card_stats.index))
    ax.bar(x, legit_counts, label='Legitimate', color='#2ca02c', alpha=0.7, edgecolor='black')
    ax.bar(x, fraud_counts, bottom=legit_counts, label='Fraud', color='#d62728', alpha=0.7, edgecolor='black')
    ax.set_ylabel('Number of Transactions', fontsize=11, fontweight='bold')
    ax.set_xlabel('Card Type', fontsize=11, fontweight='bold')
    ax.set_title('Transaction Volume by Card Type', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(card_stats.index, fontsize=10)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add fraud rate as text on bars
    for i, (card_type, row) in enumerate(card_stats.iterrows()):
        total = row['count']
        fraud_rate = row['mean'] * 100
        ax.text(i, total + 5000, f'{fraud_rate:.1f}% fraud\n({int(row["sum"]):,}/{int(total):,})',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "12_fraud_by_card_type.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '12_fraud_by_card_type.png'}")

def plot_fraud_by_transaction_type(data):
    """Plot fraud rate by transaction type."""
    print("\n4. Generating fraud by transaction type plot...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Calculate fraud rates
    type_stats = data.groupby('Transaction type')['fraud'].agg(['sum', 'count', 'mean'])
    type_stats = type_stats.sort_values('mean', ascending=False)
    
    # Bar plot - Fraud rate
    colors = ['#d62728' if rate > 0 else '#2ca02c' for rate in type_stats['mean']]
    bars = ax1.bar(range(len(type_stats)), type_stats['mean'] * 100, 
                   color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Fraud Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Transaction Type', fontsize=12, fontweight='bold')
    ax1.set_title('Fraud Rate by Transaction Type', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(type_stats)))
    ax1.set_xticklabels(['AUTH_CAPTURE', 'REFUND', 'VOID'], rotation=15, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add percentages on bars
    for i, (bar, (txn_type, row)) in enumerate(zip(bars, type_stats.iterrows())):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%\n({int(row["count"]):,} txn)',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Pie chart for volume
    ax2.pie(type_stats['count'], 
            labels=['AUTH_CAPTURE', 'REFUND', 'VOID'],
            autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100*type_stats["count"].sum()):,})',
            startangle=90,
            colors=['#1f77b4', '#ff7f0e', '#2ca02c'],
            textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax2.set_title('Transaction Volume Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_fraud_by_transaction_type.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '10_fraud_by_transaction_type.png'}")

def plot_missing_values(data):
    """Plot missing values analysis."""
    print("\n5. Generating missing values plot...")
    
    # Calculate missing percentages
    missing = data.isnull().sum()
    missing_pct = (missing / len(data) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar plot
    colors = ['#d62728' if pct > 50 else '#ff7f0e' if pct > 10 else '#2ca02c' 
              for pct in missing_pct.values]
    bars = ax1.barh(range(len(missing_pct)), missing_pct.values, 
                    color=colors, alpha=0.7, edgecolor='black')
    ax1.set_yticks(range(len(missing_pct)))
    ax1.set_yticklabels(missing_pct.index, fontsize=10)
    ax1.set_xlabel('Missing Values (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Missing Values by Feature', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    ax1.axvline(x=10, color='red', linestyle='--', linewidth=2, alpha=0.5, label='10% threshold')
    ax1.legend()
    
    # Add percentages
    for i, (bar, (col, pct)) in enumerate(zip(bars, missing_pct.items())):
        width = bar.get_width()
        ax1.text(width + 1, bar.get_y() + bar.get_height()/2.,
                f'{pct:.1f}% ({int(missing[col]):,})',
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    # Summary stats
    ax2.axis('off')
    
    high_missing = missing_pct[missing_pct > 10]
    summary_text = f"""
    MISSING VALUES SUMMARY
    
    Total Features: {data.shape[1]}
    Features with Missing: {len(missing_pct)}
    Features with >10% Missing: {len(high_missing)}
    
    Critical Features (>10% missing):
    """
    
    for col, pct in high_missing.items():
        summary_text += f"\n    • {col[:40]}: {pct:.1f}%"
    
    summary_text += f"""
    
    
    Strategy:
    • >50% missing: Special imputation
    • 10-50% missing: Median/mode imputation
    • <10% missing: Forward fill / mean
    • Add binary feature 'has_missing'
    """
    
    ax2.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
            verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "15_missing_values.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '15_missing_values.png'}")

def plot_statistical_summary(data):
    """Create statistical summary as elegant TABLE - SIMPLIFIED VERSION."""
    print("\n6. Generating statistical summary table...")
    
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')
    
    # Calculate all statistics
    fraud_data = data[data['fraud'] == 1]
    legit_data = data[data['fraud'] == 0]
    
    fraud_amounts = fraud_data['Valor']
    legit_amounts = legit_data['Valor']
    
    # Card type stats
    card_stats = data.groupby('Card type')['fraud'].agg(['sum', 'count', 'mean'])
    debit_stats = card_stats.loc['DEBIT'] if 'DEBIT' in card_stats.index else None
    credit_stats = card_stats.loc['CREDIT'] if 'CREDIT' in card_stats.index else None
    
    # Main title at the top
    fig.text(0.5, 0.95, 'FRAUD DETECTION - STATISTICAL SUMMARY', 
             fontsize=20, fontweight='bold', ha='center', va='top',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#D9E1F2', 
                      edgecolor='#4472C4', linewidth=3))
    
    # Table 1: Dataset Overview
    overview_data = [
        ['Total Transactions', f'{len(data):,}'],
        ['Fraudulent', f'{len(fraud_data):,} ({data["fraud"].mean()*100:.2f}%)'],
        ['Legitimate', f'{len(legit_data):,} ({(1-data["fraud"].mean())*100:.2f}%)'],
        ['Balance Ratio', f'1:{len(legit_data)/len(fraud_data):.2f} (Fraud:Legitimate)']
    ]
    
    table1 = ax.table(cellText=overview_data,
                      colLabels=['Metric', 'Value'],
                      cellLoc='left',
                      loc='upper left',
                      bbox=[0.05, 0.60, 0.42, 0.25],
                      colWidths=[0.5, 0.5])
    table1.auto_set_font_size(False)
    table1.set_fontsize(11)
    table1.scale(1, 2.5)
    
    # Style header
    for i in range(2):
        table1[(0, i)].set_facecolor('#4472C4')
        table1[(0, i)].set_text_props(weight='bold', color='white', fontsize=12)
    
    # Alternate row colors
    for i in range(1, len(overview_data) + 1):
        for j in range(2):
            if i % 2 == 0:
                table1[(i, j)].set_facecolor('#E7E6E6')
            else:
                table1[(i, j)].set_facecolor('#F2F2F2')
            table1[(i, j)].set_text_props(fontsize=11)
    
    # Title for Dataset Overview
    fig.text(0.26, 0.87, 'DATASET OVERVIEW', fontsize=14, fontweight='bold', 
            ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#DEEBF7', 
                     edgecolor='#4472C4', linewidth=2))
    
    # Table 2: Transaction Amounts
    amounts_data = [
        ['Mean', f'${legit_amounts.mean():,.0f}', f'${fraud_amounts.mean():,.0f}', 
         f'{((fraud_amounts.mean()-legit_amounts.mean())/legit_amounts.mean()*100):+.1f}%'],
        ['Median', f'${legit_amounts.median():,.0f}', f'${fraud_amounts.median():,.0f}', 
         f'{((fraud_amounts.median()-legit_amounts.median())/legit_amounts.median()*100):+.1f}%'],
        ['Std Dev', f'${legit_amounts.std():,.0f}', f'${fraud_amounts.std():,.0f}', 
         f'{((fraud_amounts.std()-legit_amounts.std())/legit_amounts.std()*100):+.1f}%']
    ]
    
    table2 = ax.table(cellText=amounts_data,
                      colLabels=['Statistic', 'Legitimate', 'Fraudulent', 'Diff %'],
                      cellLoc='right',
                      loc='upper right',
                      bbox=[0.53, 0.60, 0.42, 0.25],
                      colWidths=[0.25, 0.3, 0.3, 0.15])
    table2.auto_set_font_size(False)
    table2.set_fontsize(11)
    table2.scale(1, 2.5)
    
    # Style header
    for i in range(4):
        table2[(0, i)].set_facecolor('#70AD47')
        table2[(0, i)].set_text_props(weight='bold', color='white', fontsize=12)
    
    # Alternate row colors
    for i in range(1, len(amounts_data) + 1):
        for j in range(4):
            if i % 2 == 0:
                table2[(i, j)].set_facecolor('#E7E6E6')
            else:
                table2[(i, j)].set_facecolor('#F2F2F2')
            table2[(i, j)].set_text_props(fontsize=11)
    
    # Title for Transaction Amounts
    fig.text(0.74, 0.87, 'TRANSACTION AMOUNTS (COP)', fontsize=14, fontweight='bold', 
            ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#E2EFDA', 
                     edgecolor='#70AD47', linewidth=2))
    
    # Key Insights Box (centered at bottom, larger)
    if debit_stats is not None and credit_stats is not None:
        risk_ratio = debit_stats['mean'] / credit_stats['mean']
        amount_diff_pct = ((fraud_amounts.mean()-legit_amounts.mean())/legit_amounts.mean()*100)
        
        insights_text = f"""KEY INSIGHTS

• Class Balance: Dataset is relatively balanced ({data['fraud'].mean()*100:.2f}% fraud, ratio 1:{len(legit_data)/len(fraud_data):.2f})
  
• Card Type Risk: 
    DEBIT: {debit_stats['mean']*100:.2f}% fraud rate  |  CREDIT: {credit_stats['mean']*100:.2f}% fraud rate
    → DEBIT is {risk_ratio:.2f}x more risky than CREDIT
  
• Transaction Amounts:
    Fraudulent transactions have {amount_diff_pct:+.1f}% higher mean amount
    → Fraud Mean: ${fraud_amounts.mean():,.0f} COP
    → Legit Mean: ${legit_amounts.mean():,.0f} COP"""
        
        fig.text(0.5, 0.42, insights_text, fontsize=12, ha='center', va='top', 
                family='sans-serif',
                bbox=dict(boxstyle='round,pad=1.2', facecolor='#FFF9E6', alpha=0.95, 
                         edgecolor='#FFC000', linewidth=3))
        
        # Title for Key Insights
        fig.text(0.5, 0.52, 'KEY INSIGHTS', fontsize=14, fontweight='bold', 
                ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF2CC', 
                         edgecolor='#FFC000', linewidth=2))
    
    plt.savefig(FIG_DIR / "00_statistical_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {FIG_DIR / '00_statistical_summary.png'}")

def main():
    print("="*80)
    print("GENERATING EDA VISUALIZATIONS FOR FRAUD DETECTION")
    print("="*80)
    
    # Load data
    data = load_data()
    
    # Generate all visualizations
    plot_statistical_summary(data)
    plot_fraud_distribution(data)
    plot_amount_distribution(data)
    plot_fraud_by_card_type(data)
    plot_fraud_by_transaction_type(data)
    plot_missing_values(data)
    
    print("\n" + "="*80)
    print("ALL EDA VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("="*80)
    print(f"\nGenerated files in {FIG_DIR}:")
    print("  • 00_statistical_summary.png - Comprehensive dashboard")
    print("  • 01_fraud_distribution.png - Fraud vs legitimate")
    print("  • 06_amount_distribution.png - Amount analysis")
    print("  • 12_fraud_by_card_type.png - Card type analysis")
    print("  • 10_fraud_by_transaction_type.png - Transaction type analysis")
    print("  • 15_missing_values.png - Missing data analysis")
    print("="*80)

if __name__ == "__main__":
    main()
