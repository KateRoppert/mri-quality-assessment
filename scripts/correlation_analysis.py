"""
Correlation analysis between MRI quality metrics and segmentation quality.

This script:
1. Loads segmentation metrics and MRI quality metrics
2. Merges them into a single dataset
3. Computes correlations between quality metrics and Dice scores
4. Identifies most important features
5. Creates visualizations
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_data(segmentation_file: Path, quality_file: Path):
    """
    Load segmentation and quality metrics data.
    
    Args:
        segmentation_file: Path to segmentation metrics CSV
        quality_file: Path to quality metrics CSV
        
    Returns:
        Tuple of (segmentation_df, quality_df)
    """
    logger.info("Loading data...")
    
    seg_df = pd.read_csv(segmentation_file)
    quality_df = pd.read_csv(quality_file)
    
    logger.info(f"Loaded segmentation metrics: {len(seg_df)} patients")
    logger.info(f"Loaded quality metrics: {len(quality_df)} assessments")
    
    return seg_df, quality_df


def preprocess_quality_data(quality_df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess quality metrics data.
    
    Transforms from long format (multiple rows per patient, one per modality)
    to wide format (one row per patient, separate columns for each modality).
    
    Args:
        quality_df: Quality metrics DataFrame
        
    Returns:
        Preprocessed DataFrame
    """
    logger.info("Preprocessing quality data...")
    
    # Extract patient_id from metadata
    if 'meta_patient_id' in quality_df.columns:
        quality_df['patient_id'] = quality_df['meta_patient_id']
    elif 'patient_id' not in quality_df.columns:
        raise ValueError("Could not find patient_id in quality data")
    
    # Filter only successful assessments
    if 'status' in quality_df.columns:
        quality_df = quality_df[quality_df['status'] == 'success'].copy()
        logger.info(f"Filtered to {len(quality_df)} successful assessments")
    
    # Get metric columns (those starting with 'metric_')
    metric_cols = [col for col in quality_df.columns if col.startswith('metric_')]
    logger.info(f"Found {len(metric_cols)} metric columns")
    
    # Pivot to wide format: one row per patient, columns for each modality-metric combo
    pivot_data = []
    
    for patient_id in quality_df['patient_id'].unique():
        patient_data = quality_df[quality_df['patient_id'] == patient_id]
        
        row = {'patient_id': patient_id}
        
        for _, assessment in patient_data.iterrows():
            modality = assessment['modality'].lower()
            
            for metric_col in metric_cols:
                # Remove 'metric_' prefix
                metric_name = metric_col.replace('metric_', '')
                
                # Create column name: modality_metricname
                col_name = f"{modality}_{metric_name}"
                row[col_name] = assessment[metric_col]
        
        pivot_data.append(row)
    
    pivoted_df = pd.DataFrame(pivot_data)
    logger.info(f"Pivoted to {len(pivoted_df)} patients with {len(pivoted_df.columns)-1} quality features")
    
    return pivoted_df


def merge_datasets(seg_df: pd.DataFrame, quality_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge segmentation and quality metrics.
    
    Args:
        seg_df: Segmentation metrics DataFrame
        quality_df: Quality metrics DataFrame (already pivoted)
        
    Returns:
        Merged DataFrame
    """
    logger.info("Merging datasets...")
    
    # Merge on patient_id
    merged_df = seg_df.merge(quality_df, on='patient_id', how='inner')
    
    logger.info(f"Merged dataset: {len(merged_df)} patients")
    logger.info(f"Total columns: {len(merged_df.columns)}")
    
    # Check for missing values
    missing_counts = merged_df.isnull().sum()
    cols_with_missing = missing_counts[missing_counts > 0]
    
    if len(cols_with_missing) > 0:
        logger.warning(f"Columns with missing values: {len(cols_with_missing)}")
        logger.warning(f"Top missing columns:\n{cols_with_missing.head(10)}")
    
    return merged_df


def compute_correlations(merged_df: pd.DataFrame, target_metrics: list = None) -> pd.DataFrame:
    """
    Compute correlations between quality metrics and segmentation metrics.
    
    Args:
        merged_df: Merged DataFrame
        target_metrics: List of target metrics to correlate with (default: Dice scores)
        
    Returns:
        DataFrame with correlation results
    """
    logger.info("Computing correlations...")
    
    # Default target metrics: Dice scores
    if target_metrics is None:
        target_metrics = ['dice_wt', 'dice_tc', 'dice_et', 'dice_mean']
    
    # Get quality metric columns (those with modality prefixes)
    quality_cols = [col for col in merged_df.columns 
                   if any(col.startswith(mod) for mod in ['t1_', 't1ce_', 't2_', 'flair_'])]
    
    logger.info(f"Computing correlations for {len(quality_cols)} quality metrics")
    logger.info(f"Target metrics: {target_metrics}")
    
    # Compute correlations
    correlation_results = []
    
    for quality_col in quality_cols:
        # Skip if too many missing values
        if merged_df[quality_col].isnull().sum() > len(merged_df) * 0.5:
            logger.debug(f"Skipping {quality_col}: too many missing values")
            continue
        
        for target_col in target_metrics:
            # Get valid pairs (no NaN)
            valid_mask = merged_df[[quality_col, target_col]].notna().all(axis=1)
            
            if valid_mask.sum() < 10:  # Need at least 10 samples
                continue
            
            x = merged_df.loc[valid_mask, quality_col]
            y = merged_df.loc[valid_mask, target_col]
            
            # Pearson correlation
            pearson_r, pearson_p = pearsonr(x, y)
            
            # Spearman correlation (rank-based, more robust)
            spearman_r, spearman_p = spearmanr(x, y)
            
            correlation_results.append({
                'quality_metric': quality_col,
                'target_metric': target_col,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'abs_pearson_r': abs(pearson_r),
                'abs_spearman_r': abs(spearman_r),
                'n_samples': valid_mask.sum()
            })
    
    corr_df = pd.DataFrame(correlation_results)
    
    # Sort by absolute correlation (strongest first)
    corr_df = corr_df.sort_values('abs_pearson_r', ascending=False)
    
    logger.info(f"Computed {len(corr_df)} correlations")
    
    return corr_df


def plot_correlation_heatmap(merged_df: pd.DataFrame, output_dir: Path, top_n: int = 30):
    """
    Create correlation heatmap for top features.
    
    Args:
        merged_df: Merged DataFrame
        output_dir: Directory to save plot
        top_n: Number of top features to show
    """
    logger.info(f"Creating correlation heatmap (top {top_n} features)...")
    
    # Get quality and target columns
    quality_cols = [col for col in merged_df.columns 
                   if any(col.startswith(mod) for mod in ['t1_', 't1ce_', 't2_', 'flair_'])]
    target_cols = ['dice_wt', 'dice_tc', 'dice_et', 'dice_mean']
    
    # Compute correlation matrix
    corr_matrix = merged_df[quality_cols + target_cols].corr()
    
    # Extract correlations with target metrics
    target_corrs = corr_matrix.loc[quality_cols, target_cols]
    
    # Get top N features by max absolute correlation with any target
    max_corr = target_corrs.abs().max(axis=1)
    top_features = max_corr.nlargest(top_n).index.tolist()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, top_n * 0.3 + 2))
    
    sns.heatmap(
        target_corrs.loc[top_features],
        annot=True,
        fmt='.3f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        cbar_kws={'label': 'Pearson Correlation'},
        ax=ax
    )
    
    ax.set_title(f'Top {top_n} Quality Metrics vs Segmentation Quality', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Segmentation Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Quality Metrics', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    output_file = output_dir / 'correlation_heatmap.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved heatmap to {output_file}")
    
    plt.close()


def plot_top_correlations_scatter(merged_df: pd.DataFrame, corr_df: pd.DataFrame, 
                                  output_dir: Path, n_plots: int = 6):
    """
    Create scatter plots for top correlations.
    
    Args:
        merged_df: Merged DataFrame
        corr_df: Correlation results DataFrame
        output_dir: Directory to save plots
        n_plots: Number of scatter plots to create
    """
    logger.info(f"Creating scatter plots for top {n_plots} correlations...")
    
    # Get top correlations (by absolute Pearson r)
    top_corrs = corr_df.nlargest(n_plots, 'abs_pearson_r')
    
    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(top_corrs.iterrows()):
        if idx >= n_plots:
            break
        
        quality_col = row['quality_metric']
        target_col = row['target_metric']
        pearson_r = row['pearson_r']
        pearson_p = row['pearson_p']
        
        ax = axes[idx]
        
        # Get valid data
        valid_mask = merged_df[[quality_col, target_col]].notna().all(axis=1)
        x = merged_df.loc[valid_mask, quality_col]
        y = merged_df.loc[valid_mask, target_col]
        
        # Scatter plot
        ax.scatter(x, y, alpha=0.5, s=20)
        
        # Regression line
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
        
        # Labels
        ax.set_xlabel(quality_col, fontsize=10)
        ax.set_ylabel(target_col, fontsize=10)
        ax.set_title(f'r={pearson_r:.3f}, p={pearson_p:.2e}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Top Correlations: Quality Metrics vs Dice Score', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_file = output_dir / 'top_correlations_scatter.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved scatter plots to {output_file}")
    
    plt.close()


def create_summary_report(merged_df: pd.DataFrame, corr_df: pd.DataFrame, 
                         output_dir: Path):
    """
    Create text summary report.
    
    Args:
        merged_df: Merged DataFrame
        corr_df: Correlation results DataFrame
        output_dir: Directory to save report
    """
    logger.info("Creating summary report...")
    
    report_lines = [
        "=" * 80,
        "CORRELATION ANALYSIS SUMMARY REPORT",
        "=" * 80,
        "",
        f"Dataset Statistics:",
        f"  Total patients: {len(merged_df)}",
        f"  Quality metrics: {len([c for c in merged_df.columns if any(c.startswith(m) for m in ['t1_', 't1ce_', 't2_', 'flair_'])])}",
        f"  Target metrics: dice_wt, dice_tc, dice_et, dice_mean",
        "",
        "=" * 80,
        "TOP 20 CORRELATIONS WITH MEAN DICE SCORE",
        "=" * 80,
        ""
    ]
    
    # Filter for dice_mean target
    dice_mean_corrs = corr_df[corr_df['target_metric'] == 'dice_mean'].head(20)
    
    report_lines.append(f"{'Rank':<6} {'Quality Metric':<40} {'Pearson r':<12} {'p-value':<12} {'N':<8}")
    report_lines.append("-" * 80)
    
    for idx, (_, row) in enumerate(dice_mean_corrs.iterrows(), 1):
        report_lines.append(
            f"{idx:<6} {row['quality_metric']:<40} "
            f"{row['pearson_r']:>11.4f} {row['pearson_p']:>11.2e} {row['n_samples']:>7}"
        )
    
    report_lines.extend([
        "",
        "=" * 80,
        "TOP 10 BY ABSOLUTE CORRELATION (ANY TARGET)",
        "=" * 80,
        ""
    ])
    
    top_10 = corr_df.head(10)
    
    report_lines.append(f"{'Rank':<6} {'Quality Metric':<30} {'Target':<12} {'Pearson r':<12} {'p-value':<12}")
    report_lines.append("-" * 80)
    
    for idx, (_, row) in enumerate(top_10.iterrows(), 1):
        report_lines.append(
            f"{idx:<6} {row['quality_metric']:<30} {row['target_metric']:<12} "
            f"{row['pearson_r']:>11.4f} {row['pearson_p']:>11.2e}"
        )
    
    report_lines.extend([
        "",
        "=" * 80,
        "INSIGHTS",
        "=" * 80,
        ""
    ])
    
    # Calculate some insights
    strong_corrs = corr_df[(corr_df['abs_pearson_r'] > 0.5) & (corr_df['pearson_p'] < 0.05)]
    moderate_corrs = corr_df[(corr_df['abs_pearson_r'] > 0.3) & (corr_df['abs_pearson_r'] <= 0.5) & (corr_df['pearson_p'] < 0.05)]
    
    report_lines.extend([
        f"Strong correlations (|r| > 0.5, p < 0.05): {len(strong_corrs)}",
        f"Moderate correlations (0.3 < |r| ≤ 0.5, p < 0.05): {len(moderate_corrs)}",
        "",
        "Most important modality-metric combinations:",
    ])
    
    # Count by modality
    for modality in ['t1', 't1ce', 't2', 'flair']:
        mod_corrs = corr_df[corr_df['quality_metric'].str.startswith(modality + '_')]
        if len(mod_corrs) > 0:
            top_3 = mod_corrs.head(3)
            report_lines.append(f"\n  {modality.upper()}:")
            for _, row in top_3.iterrows():
                metric_name = row['quality_metric'].replace(modality + '_', '')
                report_lines.append(
                    f"    - {metric_name}: r={row['pearson_r']:.3f} with {row['target_metric']}"
                )
    
    report_lines.extend([
        "",
        "=" * 80,
        "RECOMMENDATIONS FOR FEATURE SELECTION",
        "=" * 80,
        "",
        "Based on correlation analysis, consider using these metrics for ML model:",
        ""
    ])
    
    # Top features for each target
    for target in ['dice_mean', 'dice_wt', 'dice_tc', 'dice_et']:
        target_top = corr_df[corr_df['target_metric'] == target].head(5)
        report_lines.append(f"\nFor predicting {target}:")
        for idx, (_, row) in enumerate(target_top.iterrows(), 1):
            report_lines.append(f"  {idx}. {row['quality_metric']} (r={row['pearson_r']:.3f})")
    
    report_lines.extend([
        "",
        "=" * 80,
        "END OF REPORT",
        "=" * 80
    ])
    
    # Save report
    report_file = output_dir / 'correlation_analysis_report.txt'
    with open(report_file, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Saved report to {report_file}")
    
    # Also print to console
    print('\n' + '\n'.join(report_lines))


def main():
    """Main analysis pipeline."""
    
    # Configuration
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    
    SEGMENTATION_FILE = PROJECT_ROOT / "data/processed/segmentation_metrics/metrics_summary.csv"
    QUALITY_FILE = PROJECT_ROOT / "data/processed/quality_metrics/mri_quality_metrics.csv"
    OUTPUT_DIR = PROJECT_ROOT / "data/processed/correlation_analysis"
    
    logger.info("=" * 80)
    logger.info("CORRELATION ANALYSIS: MRI QUALITY vs SEGMENTATION QUALITY")
    logger.info("=" * 80)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    seg_df, quality_df = load_data(SEGMENTATION_FILE, QUALITY_FILE)
    
    # Preprocess quality data (pivot to wide format)
    quality_wide = preprocess_quality_data(quality_df)
    
    # Merge datasets
    merged_df = merge_datasets(seg_df, quality_wide)
    
    # Save merged dataset
    merged_file = OUTPUT_DIR / 'merged_metrics.csv'
    merged_df.to_csv(merged_file, index=False)
    logger.info(f"Saved merged dataset to {merged_file}")
    
    # Compute correlations
    corr_df = compute_correlations(merged_df)
    
    # Save correlation results
    corr_file = OUTPUT_DIR / 'correlations.csv'
    corr_df.to_csv(corr_file, index=False)
    logger.info(f"Saved correlations to {corr_file}")
    
    # Create visualizations
    plot_correlation_heatmap(merged_df, OUTPUT_DIR, top_n=30)
    plot_top_correlations_scatter(merged_df, corr_df, OUTPUT_DIR, n_plots=6)
    
    # Create summary report
    create_summary_report(merged_df, corr_df, OUTPUT_DIR)
    
    logger.info("\n" + "=" * 80)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nResults saved to: {OUTPUT_DIR}")
    logger.info("  - merged_metrics.csv")
    logger.info("  - correlations.csv")
    logger.info("  - correlation_heatmap.png")
    logger.info("  - top_correlations_scatter.png")
    logger.info("  - correlation_analysis_report.txt")


if __name__ == "__main__":
    main()