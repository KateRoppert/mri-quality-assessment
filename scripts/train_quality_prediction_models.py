"""
Train and compare ML models for predicting segmentation quality from MRI quality metrics.

This script trains multiple models:
- CatBoost
- LightGBM
- XGBoost
- Random Forest
- Ridge Regression

And selects the best one for production.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pickle
import json
from datetime import datetime

# ML libraries
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_and_prepare_data(data_file: Path):
    """
    Load merged dataset and prepare for training.
    
    Args:
        data_file: Path to merged metrics CSV
        
    Returns:
        Tuple of (X, y, feature_names)
    """
    logger.info("Loading data...")
    df = pd.read_csv(data_file)
    
    logger.info(f"Loaded {len(df)} patients with {len(df.columns)} columns")
    
    # Select target variable: dice_mean
    target = 'dice_mean'
    
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data")
    
    # Select features: all quality metrics (those starting with modality names)
    feature_cols = [col for col in df.columns 
                   if any(col.startswith(mod) for mod in ['t1_', 't1ce_', 't2_', 'flair_'])]
    
    logger.info(f"Selected {len(feature_cols)} quality metric features")
    logger.info(f"Target: {target}")
    
    # Remove rows with missing target
    df_clean = df.dropna(subset=[target])
    logger.info(f"After removing missing targets: {len(df_clean)} patients")
    
    # Handle missing features (impute with median)
    X = df_clean[feature_cols].copy()
    y = df_clean[target].copy()
    
    # Check for missing values in features
    missing_counts = X.isnull().sum()
    cols_with_missing = missing_counts[missing_counts > 0]
    
    if len(cols_with_missing) > 0:
        logger.warning(f"Features with missing values: {len(cols_with_missing)}")
        logger.info("Imputing missing values with median...")
        
        for col in cols_with_missing.index:
            median_value = X[col].median()
            X[col].fillna(median_value, inplace=True)
    
    logger.info(f"Final dataset: {len(X)} patients × {len(feature_cols)} features")
    logger.info(f"Target statistics: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")
    
    return X, y, feature_cols


def split_data(X, y, test_size=0.2, val_size=0.15, random_state=42):
    """
    Split data into train/validation/test sets.
    
    Args:
        X: Features
        y: Target
        test_size: Proportion for test set
        val_size: Proportion for validation set (from remaining data)
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    logger.info("Splitting data...")
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)  # Adjust for remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
    )
    
    logger.info(f"Train set: {len(X_train)} patients")
    logger.info(f"Validation set: {len(X_val)} patients")
    logger.info(f"Test set: {len(X_test)} patients")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_catboost(X_train, y_train, X_val, y_val):
    """Train CatBoost model."""
    logger.info("\n" + "="*70)
    logger.info("Training CatBoost...")
    logger.info("="*70)
    
    model = cb.CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        loss_function='RMSE',
        eval_metric='MAE',
        random_seed=42,
        verbose=False,
        early_stopping_rounds=50
    )
    
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        verbose=100
    )
    
    logger.info(f"Best iteration: {model.best_iteration_}")
    logger.info(f"Best validation MAE: {model.best_score_['validation']['MAE']:.4f}")
    
    return model


def train_lightgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM model."""
    logger.info("\n" + "="*70)
    logger.info("Training LightGBM...")
    logger.info("="*70)
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    params = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )
    
    logger.info(f"Best iteration: {model.best_iteration}")
    logger.info(f"Best validation MAE: {model.best_score['valid']['l1']:.4f}")
    
    return model


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost model."""
    logger.info("\n" + "="*70)
    logger.info("Training XGBoost...")
    logger.info("="*70)
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'mae',
        'max_depth': 6,
        'eta': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    }
    
    evals = [(dtrain, 'train'), (dval, 'valid')]
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=evals,
        early_stopping_rounds=50,
        verbose_eval=100
    )
    
    logger.info(f"Best iteration: {model.best_iteration}")
    
    return model


def train_random_forest(X_train, y_train, X_val, y_val):
    """Train Random Forest model."""
    logger.info("\n" + "="*70)
    logger.info("Training Random Forest...")
    logger.info("="*70)
    
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate on validation
    val_pred = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_pred)
    
    logger.info(f"Validation MAE: {val_mae:.4f}")
    
    return model


def train_ridge(X_train, y_train, X_val, y_val):
    """Train Ridge Regression model."""
    logger.info("\n" + "="*70)
    logger.info("Training Ridge Regression...")
    logger.info("="*70)
    
    # Standardize features for Ridge
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on validation
    val_pred = model.predict(X_val_scaled)
    val_mae = mean_absolute_error(y_val, val_pred)
    
    logger.info(f"Validation MAE: {val_mae:.4f}")
    
    # Store scaler with model
    model.scaler = scaler
    
    return model


def evaluate_model(model, X, y, model_name, scaler=None):
    """
    Evaluate model performance.
    
    Args:
        model: Trained model
        X: Features
        y: True targets
        model_name: Name for logging
        scaler: Optional scaler for Ridge
        
    Returns:
        Dictionary with metrics
    """
    # Make predictions
    if model_name == 'Ridge':
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
    elif model_name == 'XGBoost':
        dmatrix = xgb.DMatrix(X)
        y_pred = model.predict(dmatrix)
    else:
        y_pred = model.predict(X)
    
    # Compute metrics
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    
    # Mean absolute percentage error
    mape = np.mean(np.abs((y - y_pred) / y)) * 100
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'predictions': y_pred
    }


def get_feature_importance(model, feature_names, model_name):
    """
    Extract feature importance from model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        model_name: Model name
        
    Returns:
        DataFrame with feature importance
    """
    if model_name == 'CatBoost':
        importance = model.get_feature_importance()
    elif model_name == 'LightGBM':
        importance = model.feature_importance(importance_type='gain')
    elif model_name == 'XGBoost':
        importance = model.get_score(importance_type='gain')
        # Convert to array in same order as features
        importance = np.array([importance.get(f'f{i}', 0) for i in range(len(feature_names))])
    elif model_name == 'Random Forest':
        importance = model.feature_importances_
    elif model_name == 'Ridge':
        # Use absolute coefficients as importance
        importance = np.abs(model.coef_)
    else:
        return None
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    })
    
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    return importance_df


def plot_predictions(models_results, output_dir):
    """
    Plot predicted vs actual for all models.
    
    Args:
        models_results: Dictionary with results for each model
        output_dir: Directory to save plot
    """
    logger.info("Creating prediction plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (model_name, results) in enumerate(models_results.items()):
        ax = axes[idx]
        
        y_true = results['y_test']
        y_pred = results['test_metrics']['predictions']
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=30)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
        
        # Metrics text
        mae = results['test_metrics']['mae']
        rmse = results['test_metrics']['rmse']
        r2 = results['test_metrics']['r2']
        
        ax.text(0.05, 0.95, 
                f"MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}",
                transform=ax.transAxes, 
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=10)
        
        ax.set_xlabel('True Dice Score', fontsize=11)
        ax.set_ylabel('Predicted Dice Score', fontsize=11)
        ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
    
    # Hide last subplot if odd number of models
    if len(models_results) < 6:
        axes[-1].axis('off')
    
    plt.suptitle('Predicted vs Actual Dice Score (Test Set)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_file = output_dir / 'predictions_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved predictions plot to {output_file}")
    
    plt.close()


def plot_feature_importance(models_results, feature_names, output_dir, top_n=20):
    """
    Plot feature importance for all models.
    
    Args:
        models_results: Dictionary with results for each model
        feature_names: List of feature names
        output_dir: Directory to save plots
        top_n: Number of top features to show
    """
    logger.info("Creating feature importance plots...")
    
    n_models = len([m for m in models_results.keys() if m != 'Ridge'])  # Skip Ridge for now
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    plot_idx = 0
    for model_name in ['CatBoost', 'LightGBM', 'XGBoost', 'Random Forest']:
        if model_name not in models_results:
            continue
            
        importance_df = models_results[model_name]['feature_importance']
        
        if importance_df is None or len(importance_df) == 0:
            continue
        
        ax = axes[plot_idx]
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        # Horizontal bar plot
        ax.barh(range(len(top_features)), top_features['importance'])
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Importance', fontsize=11)
        ax.set_title(f'{model_name} - Top {top_n} Features', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        plot_idx += 1
    
    plt.tight_layout()
    
    output_file = output_dir / 'feature_importance_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved feature importance plot to {output_file}")
    
    plt.close()


def create_comparison_report(models_results, output_dir):
    """
    Create comprehensive comparison report.
    
    Args:
        models_results: Dictionary with results for each model
        output_dir: Directory to save report
    """
    logger.info("Creating comparison report...")
    
    report_lines = [
        "=" * 80,
        "MODEL COMPARISON REPORT",
        "=" * 80,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "=" * 80,
        "TEST SET PERFORMANCE",
        "=" * 80,
        "",
        f"{'Model':<20} {'MAE':<12} {'RMSE':<12} {'R²':<12} {'MAPE (%)':<12}",
        "-" * 80
    ]
    
    # Sort by test MAE
    sorted_models = sorted(models_results.items(), 
                          key=lambda x: x[1]['test_metrics']['mae'])
    
    for model_name, results in sorted_models:
        test_metrics = results['test_metrics']
        report_lines.append(
            f"{model_name:<20} "
            f"{test_metrics['mae']:<12.4f} "
            f"{test_metrics['rmse']:<12.4f} "
            f"{test_metrics['r2']:<12.4f} "
            f"{test_metrics['mape']:<12.2f}"
        )
    
    # Best model
    best_model_name = sorted_models[0][0]
    best_metrics = sorted_models[0][1]['test_metrics']
    
    report_lines.extend([
        "",
        "=" * 80,
        f"🏆 BEST MODEL: {best_model_name}",
        "=" * 80,
        f"  MAE:  {best_metrics['mae']:.4f}",
        f"  RMSE: {best_metrics['rmse']:.4f}",
        f"  R²:   {best_metrics['r2']:.4f}",
        f"  MAPE: {best_metrics['mape']:.2f}%",
        ""
    ])
    
    # Validation metrics
    report_lines.extend([
        "=" * 80,
        "VALIDATION SET PERFORMANCE",
        "=" * 80,
        "",
        f"{'Model':<20} {'MAE':<12} {'RMSE':<12} {'R²':<12}",
        "-" * 80
    ])
    
    for model_name, results in sorted_models:
        val_metrics = results['val_metrics']
        report_lines.append(
            f"{model_name:<20} "
            f"{val_metrics['mae']:<12.4f} "
            f"{val_metrics['rmse']:<12.4f} "
            f"{val_metrics['r2']:<12.4f}"
        )
    
    # Top features for best model
    report_lines.extend([
        "",
        "=" * 80,
        f"TOP 15 MOST IMPORTANT FEATURES ({best_model_name})",
        "=" * 80,
        ""
    ])
    
    best_importance = sorted_models[0][1]['feature_importance']
    if best_importance is not None:
        report_lines.append(f"{'Rank':<6} {'Feature':<40} {'Importance':<15}")
        report_lines.append("-" * 80)
        
        for idx, (_, row) in enumerate(best_importance.head(15).iterrows(), 1):
            report_lines.append(
                f"{idx:<6} {row['feature']:<40} {row['importance']:<15.2f}"
            )
    
    report_lines.extend([
        "",
        "=" * 80,
        "INTERPRETATION",
        "=" * 80,
        "",
        f"The {best_model_name} model achieves the best performance with:",
        f"  - Mean Absolute Error of {best_metrics['mae']:.4f} (out of 1.0 Dice score)",
        f"  - This means on average, predictions are off by {best_metrics['mae']*100:.2f}%",
        f"  - R² of {best_metrics['r2']:.4f} indicates the model explains {best_metrics['r2']*100:.1f}% of variance",
        "",
        "Model can be used in production to predict segmentation quality from MRI metrics.",
        "",
        "=" * 80,
        "END OF REPORT",
        "=" * 80
    ])
    
    # Save report
    report_file = output_dir / 'model_comparison_report.txt'
    with open(report_file, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Saved report to {report_file}")
    
    # Also print to console
    print('\n' + '\n'.join(report_lines))


def save_best_model(models_results, output_dir):
    """
    Save the best performing model.
    
    Args:
        models_results: Dictionary with results for each model
        output_dir: Directory to save model
    """
    # Find best model by test MAE
    best_model_name = min(models_results.items(), 
                         key=lambda x: x[1]['test_metrics']['mae'])[0]
    
    best_model = models_results[best_model_name]['model']
    
    logger.info(f"\nSaving best model: {best_model_name}")
    
    # Save model
    model_file = output_dir / f'best_model_{best_model_name.lower().replace(" ", "_")}.pkl'
    
    with open(model_file, 'wb') as f:
        pickle.dump(best_model, f)
    
    logger.info(f"Model saved to {model_file}")
    
    # Save metadata
    metadata = {
        'model_name': best_model_name,
        'test_mae': models_results[best_model_name]['test_metrics']['mae'],
        'test_rmse': models_results[best_model_name]['test_metrics']['rmse'],
        'test_r2': models_results[best_model_name]['test_metrics']['r2'],
        'feature_names': models_results[best_model_name]['feature_names'],
        'trained_at': datetime.now().isoformat()
    }
    
    metadata_file = output_dir / 'best_model_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Metadata saved to {metadata_file}")


def main():
    """Main training pipeline."""
    
    # Configuration
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    DATA_FILE = PROJECT_ROOT / "data/processed/correlation_analysis/merged_metrics.csv"
    OUTPUT_DIR = PROJECT_ROOT / "data/processed/ml_models"
    
    logger.info("=" * 80)
    logger.info("ML MODEL TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load and prepare data
    X, y, feature_names = load_and_prepare_data(DATA_FILE)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    # Train all models
    models = {}
    
    # 1. CatBoost
    models['CatBoost'] = train_catboost(X_train, y_train, X_val, y_val)
    
    # 2. LightGBM
    models['LightGBM'] = train_lightgbm(X_train, y_train, X_val, y_val)
    
    # 3. XGBoost
    models['XGBoost'] = train_xgboost(X_train, y_train, X_val, y_val)
    
    # 4. Random Forest
    models['Random Forest'] = train_random_forest(X_train, y_train, X_val, y_val)
    
    # 5. Ridge
    models['Ridge'] = train_ridge(X_train, y_train, X_val, y_val)
    
    # Evaluate all models
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATING ALL MODELS")
    logger.info("=" * 80)
    
    models_results = {}
    
    for model_name, model in models.items():
        logger.info(f"\nEvaluating {model_name}...")
        
        # Get scaler for Ridge
        scaler = model.scaler if model_name == 'Ridge' else None
        
        # Validation metrics
        val_metrics = evaluate_model(model, X_val, y_val, model_name, scaler)
        
        # Test metrics
        test_metrics = evaluate_model(model, X_test, y_test, model_name, scaler)
        
        # Feature importance
        feature_importance = get_feature_importance(model, feature_names, model_name)
        
        models_results[model_name] = {
            'model': model,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics,
            'feature_importance': feature_importance,
            'feature_names': feature_names,
            'y_test': y_test
        }
        
        logger.info(f"  Validation MAE: {val_metrics['mae']:.4f}, R²: {val_metrics['r2']:.4f}")
        logger.info(f"  Test MAE: {test_metrics['mae']:.4f}, R²: {test_metrics['r2']:.4f}")
    
    # Create visualizations
    plot_predictions(models_results, OUTPUT_DIR)
    plot_feature_importance(models_results, feature_names, OUTPUT_DIR)
    
    # Create comparison report
    create_comparison_report(models_results, OUTPUT_DIR)
    
    # Save best model
    save_best_model(models_results, OUTPUT_DIR)
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()