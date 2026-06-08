"""
Utility functions for the fraud detection pipeline.
Provides ingestion, plotting layouts, and inferential statistical testing frameworks.
"""

from typing import Tuple, List
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from scripts.models import RandomForestModel

# Define localized file system directories
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


# =========================================================================
# I. DATA INGESTION & STRUCTURAL PROPERTIES
# =========================================================================

def load_data(filename: str = "banking_transactions.csv", type:str = 'raw') -> pd.DataFrame:
    """Load raw data from csv file."""
    if type == 'raw':
        file_path = DATA_RAW / filename
    else:
        file_path = DATA_PROCESSED / filename
    return pd.read_csv(file_path)


def save_processed_data(df: pd.DataFrame, filename: str = "processed_data.csv") -> Path:
    """Save processed data to csv file."""
    file_path = DATA_PROCESSED / filename
    df.to_csv(file_path, index=False)
    print(f"Data saved to {file_path}")
    return file_path


def get_numeric_features(df: pd.DataFrame) -> List[str]:
    """Get list of numeric features (excluding target)."""
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'fraud_flag' in numeric_features:
        numeric_features.remove('fraud_flag')
    return numeric_features


def get_categorical_features(df: pd.DataFrame) -> List[str]:
    """Get list of categorical features (excluding target)."""
    cat_features = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if 'fraud_flag' in cat_features:
        cat_features.remove('fraud_flag')
    return cat_features


def print_section(title: str):
    """Print clean terminal logging headers."""
    print("\n" + "="*80)
    print(f" {title.upper()} ")
    print("="*80)


# =========================================================================
# II. MISSING INFERENTIAL STATISTICAL TESTING TESTS
# =========================================================================

def run_anova_fraud_analysis(df: pd.DataFrame, target_col: str = 'fraud_flag') -> pd.DataFrame:
    """
    Performs a One-Way ANOVA across all continuous features split by the fraud target.
    
    Helps determine whether variations in metric values (e.g., transaction amount) 
    are significantly different between valid and fraudulent cases.
    """
    numeric_cols = get_numeric_features(df)
    anova_records = []
    
    # Isolate classes
    valid_mask = df[df[target_col] == 0]
    fraud_mask = df[df[target_col] == 1]
    
    for col in numeric_cols:
        # Drop NaNs dynamically to ensure calculation robustness
        group_valid = valid_mask[col].dropna()
        group_fraud = fraud_mask[col].dropna()
        
        if len(group_valid) > 1 and len(group_fraud) > 1:
            f_stat, p_val = stats.f_oneway(group_valid, group_fraud)
            anova_records.append({
                "Feature": col,
                "F-Statistic": round(f_stat, 4),
                "p-value": float(p_val),
                "Statistically Significant": p_val < 0.05
            })
            
    summary_df = pd.DataFrame(anova_records)
    return summary_df.sort_values(by="F-Statistic", ascending=False).reset_index(drop=True)


def run_categorical_chisquare_analysis(df: pd.DataFrame, target_col: str = 'fraud_flag') -> pd.DataFrame:
    """
    Performs a Chi-Square ($X^2$) Test of Independence for categorical attributes against fraud.
    
    Determines if categorical attributes (e.g., payment channel) share a statistically
    significant association with fraudulent behavior.
    """
    cat_cols = get_categorical_features(df)
    chi_records = []
    
    for col in cat_cols:
        # Construct a raw frequency contingency table
        contingency_table = pd.crosstab(df[col], df[target_col])
        
        if contingency_table.size > 0:
            chi2, p_val, _, _ = stats.chi2_contingency(contingency_table)
            chi_records.append({
                "Feature": col,
                "Chi2-Statistic": round(chi2, 4),
                "p-value": float(p_val),
                "Statistically Significant": p_val < 0.05
            })
            
    summary_df = pd.DataFrame(chi_records)
    return summary_df.sort_values(by="Chi2-Statistic", ascending=False).reset_index(drop=True)


# =========================================================================
# III. DATA VISUALIZATION WRAPPERS
# =========================================================================

def save_plot(fig: plt.Figure, filename: str):
    """
    Extracts the title from a Figure object to use as a filename 
    and saves it cleanly to RESULTS_DIR.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)  
    fig.savefig(RESULTS_DIR / filename, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved successfully as: {filename}")


def create_correlation_heatmap(df: pd.DataFrame, figsize: Tuple[int, int] = (12, 10)) -> plt.Figure:
    """Generate professional multi-collinearity Pearson correlation mapping matrix."""
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute correlation only on numeric elements
    corr_matrix = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        square=True, linewidths=.5, cbar_kws={"shrink": .5}, ax=ax
    )
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, "Feature Correlation Matrix.png")
    return fig


def plot_class_distribution(y: pd.Series, figsize: Tuple[int, int] = (8, 5)) -> plt.Figure:
    """Plot target variable imbalance distribution."""
    fig, ax = plt.subplots(figsize=figsize)
    
    labels = ['Non-Fraud', 'Fraud']
    counts = [sum(y == 0), sum(y == 1)]
    percentages = [count / len(y) * 100 for count in counts]
    
    colors = ['#2ecc71', '#e74c3c']
    bars = ax.bar(labels, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    for bar, count, pct in zip(bars, counts, percentages):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Target Variable Distribution', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    save_plot(fig, "Target Variable Distribution.png")
    return fig

def analyze_and_plot_outliers(df, col):
    # 1. Math extraction using describe()
    s = df[col].describe()
    iqr = s['75%'] - s['25%']
    lbl, ubl = s['25%'] - 1.5 * iqr, s['75%'] + 1.5 * iqr
    lbz, ubz = s['mean'] - 3 * s['std'], s['mean'] + 3 * s['std']
    
    # 2. Vectorized Outlier Counting
    oi, oz = df[~df[col].between(lbl, ubl)], df[~df[col].between(lbz, ubz)]
    
    print(f"=== Outlier Audit Matrix: {col} ===\n"
          f"IQR Bounds: [{lbl:.2f} to {ubl:.2f}] -> Detected: {len(oi)} ({len(oi)/len(df)*100:.2f}%)\n"
          f"Z-Score Bounds: [{lbz:.2f} to {ubz:.2f}] -> Detected: {len(oz)} ({len(oz)/len(df)*100:.2f}%)\n")
    
    # 3. Streamlined Plotting
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df, x=col, ax=axes[0], color="#1f77b4")
    sns.histplot(data=df, x=col, kde=True, ax=axes[1], color="#2ca02c")
    
    for ax, t in zip(axes, [f'Box Plot: {col}', f'Distribution: {col}']): ax.set_title(t)
    for sign in [-3, 3]: axes[1].axvline(s['mean'] + sign * s['std'], color='red', linestyle='--')
    save_plot(fig, f"Outlier Analysis-{col}.png")
    plt.tight_layout(); plt.show()
    return fig

def plot_model_leaderboard(evaluation_suite, y_test):
    """
    Evaluates multiple models, renders a horizontal bar chart comparing 
    their F1-Scores, and returns a sorted comparative leaderboard DataFrame.
    """
    leaderboard_data = []

    # 1. Process data metrics across all runs
    for run in evaluation_suite:
        preds = run["wrapper"].predict(run["X_eval"])
        probs = run["wrapper"].predict_proba(run["X_eval"])[:, 1]
        
        pr_auc = average_precision_score(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        f1 = f1_score(y_test, preds, pos_label=1)
        
        leaderboard_data.append({
            "Model Name": run["name"],
            "PR-AUC (Avg Precision)": round(pr_auc, 4),
            "ROC-AUC": round(roc_auc, 4),
            "F1-Score (Fraud)": round(f1, 4),
            "color": run["color"] # Cached internally to match bar colors dynamically
        })

    # Convert to DataFrame and sort by the operational priority metric (F1-Score)
    leaderboard_df = pd.DataFrame(leaderboard_data)
    leaderboard_df = leaderboard_df.sort_values(by="F1-Score (Fraud)", ascending=True).reset_index(drop=True)

    # 2. Render Comparative F1-Score Bar Chart
    fig, ax = plt.subplots(figsize=(9, 5))

    # Generate horizontal bars using the pre-assigned model colors
    bars = ax.barh(leaderboard_df["Model Name"], leaderboard_df["F1-Score (Fraud)"], 
                  color=leaderboard_df["color"], height=0.55, edgecolor='black', alpha=0.85)

    # Append dynamic numeric labels at the edge of each model's bar
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                va='center', ha='left', fontsize=11, fontweight='bold')

    # Render Visual Plot Adjustments
    ax.set_title('Cross-Model Performance: Operational F1-Scores (Fraud Class)', fontsize=14, pad=15)
    ax.set_xlabel('F1-Score (Harmonic Mean of Precision & Recall)', fontsize=12)
    ax.set_xlim([0, 1.1]) # Extended past 1.0 to comfortably fit text labels
    ax.grid(axis='x', linestyle='--', alpha=0.5)

    # Remove spines for a modern minimalist look
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    save_plot(fig, "Model Leaderboard - F1 Scores.png")
    plt.tight_layout()
    plt.show()

    # Render Final Comparative Leaderboard Table (Sorted best-to-worst descending)
    leaderboard_df = leaderboard_df.sort_values(by="F1-Score (Fraud)", ascending=False).drop(columns=['color']).reset_index(drop=True)
    
    return leaderboard_df


def diagnose_leakage(X_train, X_test, y_train, y_test, suspect_col):
    """
    Trains 3 variations of RandomForestModel using standard X/y splits 
    to diagnose data leakage and plots comparative evaluation metrics.
    """
    # Identify feature baseline lists from the DataFrame columns
    all_features = list(X_train.columns)
    features_except_suspect = [c for c in all_features if c != suspect_col]
    
    # Define our 3 baseline conditions
    experiments = {
        "Suspect Only": ([suspect_col], [suspect_col]),
        "Without Suspect": (features_except_suspect, features_except_suspect),
        "All Features": (all_features, all_features)
    }
    
    results = []
    
    for name, (train_cols, test_cols) in experiments.items():
        # Setup specific slices
        X_tr = X_train[train_cols]
        X_te = X_test[test_cols]
        
        # Train user-defined model architecture
        rf = RandomForestModel()
        rf.train(X_tr, y_train)
        
        # Generate predictions and raw probabilities
        preds = rf.predict(X_te)
        probs = rf.predict_proba(X_te)[:, 1]
        
        # Calculate metrics
        f1 = f1_score(y_test, preds, pos_label=1)
        pr_auc = average_precision_score(y_test, probs)
        
        results.append({"Experiment": name, "F1-Score": f1, "PR-AUC": pr_auc})
        
    df_res = pd.DataFrame(results)
    
    # --- Plotting Code ---
    x = np.arange(len(df_res["Experiment"]))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, df_res["F1-Score"], width, label='F1-Score', color='#1f77b4', alpha=0.85, edgecolor='black')
    rects2 = ax.bar(x + width/2, df_res["PR-AUC"], width, label='PR-AUC', color='#ff7f0e', alpha=0.85, edgecolor='black')
    
    # Formatting details
    ax.set_title(f"Leakage Diagnosis Blueprint: Target Checking '{suspect_col}'", fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(df_res["Experiment"], fontsize=11)
    ax.set_ylabel("Metric Evaluation Scores", fontsize=11)
    ax.set_ylim([0, 1.15])
    ax.legend(loc="upper left")
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Append labels on top of the bars
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=9)
                    
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
        
    save_plot(fig, f"Leakage Diagnosis - {suspect_col}.png")
    plt.tight_layout()
    plt.show()
    
    return df_res