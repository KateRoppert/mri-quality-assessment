"""
Batch script to compute segmentation metrics for entire BraTS dataset.

This script processes all predictions, applies remapping, computes metrics,
and saves results to CSV for further analysis.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
import logging
from typing import Dict, Optional
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation.segmentation_metrics import (
    compute_all_metrics,
    remap_prediction_to_brats
)
from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_segmentation_metrics.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def find_ground_truth(patient_id: str, brats_root: Path) -> Optional[Path]:
    """Find ground truth segmentation file for a patient."""
    patient_folder = brats_root / patient_id
    
    if not patient_folder.exists():
        return None
    
    seg_files = list(patient_folder.glob("*_seg.nii.gz"))
    
    if len(seg_files) == 0:
        return None
    
    return seg_files[0]


def process_single_patient(
    patient_id: str,
    predictions_dir: Path,
    brats_root: Path,
    loader: NiftiImageLoader,
    compute_hausdorff: bool = True
) -> Optional[Dict]:
    """
    Process a single patient: load data, apply remapping, compute metrics.
    
    Args:
        patient_id: Patient ID
        predictions_dir: Directory with predictions
        brats_root: Root directory of BraTS dataset
        loader: NiftiLoader instance
        compute_hausdorff: Whether to compute Hausdorff distance
        
    Returns:
        Dictionary with metrics or None if error
    """
    try:
        start_time = time.time()
        
        # Find files
        pred_file = predictions_dir / f"{patient_id}_segmentation.nii.gz"
        gt_file = find_ground_truth(patient_id, brats_root)
        
        if not pred_file.exists():
            logger.warning(f"Prediction not found: {patient_id}")
            return None
        
        if gt_file is None:
            logger.warning(f"Ground truth not found: {patient_id}")
            return None
        
        # Load data
        prediction = loader.load_image(pred_file)
        ground_truth = loader.load_image(gt_file)
        
        # Check shapes
        if prediction.shape != ground_truth.shape:
            logger.warning(f"Shape mismatch for {patient_id}: {prediction.shape} vs {ground_truth.shape}")
            return None
        
        # Apply remapping
        prediction_remapped = remap_prediction_to_brats(prediction)
        
        # Compute metrics
        metrics = compute_all_metrics(
            prediction=prediction_remapped,
            ground_truth=ground_truth,
            compute_hausdorff=compute_hausdorff
        )
        
        processing_time = time.time() - start_time
        
        # Prepare result dictionary
        result = {
            'patient_id': patient_id,
            'dice_wt': metrics['wt']['dice'],
            'dice_tc': metrics['tc']['dice'],
            'dice_et': metrics['et']['dice'],
            'dice_mean': metrics['mean']['dice'],
            'iou_wt': metrics['wt']['iou'],
            'iou_tc': metrics['tc']['iou'],
            'iou_et': metrics['et']['iou'],
            'iou_mean': metrics['mean']['iou'],
            'processing_time': processing_time,
            'status': 'success'
        }
        
        if compute_hausdorff:
            result.update({
                'hausdorff_wt': metrics['wt']['hausdorff'],
                'hausdorff_tc': metrics['tc']['hausdorff'],
                'hausdorff_et': metrics['et']['hausdorff'],
                'hausdorff_mean': metrics['mean']['hausdorff']
            })
        
        return result
        
    except Exception as e:
        logger.error(f"Error processing {patient_id}: {type(e).__name__}: {e}")
        return {
            'patient_id': patient_id,
            'status': 'error',
            'error_message': str(e)
        }


def load_existing_results(output_file: Path) -> pd.DataFrame:
    """Load existing results if file exists."""
    if output_file.exists():
        logger.info(f"Loading existing results from {output_file}")
        return pd.read_csv(output_file)
    return pd.DataFrame()


def save_results(results: pd.DataFrame, output_file: Path):
    """Save results to CSV."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_file, index=False)
    logger.info(f"Results saved to {output_file}")


def main():
    """Main function to process entire dataset."""
    
    # Configuration
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    PREDICTIONS_DIR = PROJECT_ROOT / "data/processed/segmentations"
    BRATS_ROOT = PROJECT_ROOT / "data/raw/BraTS2021"
    OUTPUT_DIR = PROJECT_ROOT / "data/processed/segmentation_metrics"
    OUTPUT_FILE = OUTPUT_DIR / "metrics_summary.csv"
    
    COMPUTE_HAUSDORFF = True  # Set to False for faster processing
    SAVE_INTERVAL = 50  # Save results every N patients
    
    logger.info("=" * 70)
    logger.info("BATCH SEGMENTATION METRICS COMPUTATION")
    logger.info("=" * 70)
    logger.info(f"Predictions: {PREDICTIONS_DIR}")
    logger.info(f"BraTS Data: {BRATS_ROOT}")
    logger.info(f"Output: {OUTPUT_FILE}")
    logger.info(f"Compute Hausdorff: {COMPUTE_HAUSDORFF}")
    
    # Get list of predictions
    pred_files = sorted(PREDICTIONS_DIR.glob("*_segmentation.nii.gz"))
    total_patients = len(pred_files)
    
    if total_patients == 0:
        logger.error(f"No prediction files found in {PREDICTIONS_DIR}")
        return
    
    logger.info(f"Found {total_patients} prediction files")
    
    # Load existing results
    existing_results = load_existing_results(OUTPUT_FILE)
    if not existing_results.empty:
        processed_ids = set(existing_results['patient_id'].values)
        logger.info(f"Found {len(processed_ids)} already processed patients")
    else:
        processed_ids = set()
    
    # Initialize loader
    loader = NiftiImageLoader()
    
    # Process patients
    results_list = []
    if not existing_results.empty:
        results_list = existing_results.to_dict('records')
    
    successful = 0
    failed = 0
    skipped = len(processed_ids)
    
    logger.info("\nStarting batch processing...")
    logger.info(f"Total: {total_patients} | Already processed: {skipped} | To process: {total_patients - skipped}")
    
    start_time = time.time()
    
    # Progress bar
    pbar = tqdm(pred_files, desc="Processing patients", unit="patient")
    
    for pred_file in pbar:
        # Extract patient ID
        patient_id = pred_file.stem.replace("_segmentation", "").replace(".nii", "")
        
        # Skip if already processed
        if patient_id in processed_ids:
            continue
        
        # Update progress bar
        pbar.set_postfix({
            'current': patient_id,
            'success': successful,
            'failed': failed
        })
        
        # Process patient
        result = process_single_patient(
            patient_id=patient_id,
            predictions_dir=PREDICTIONS_DIR,
            brats_root=BRATS_ROOT,
            loader=loader,
            compute_hausdorff=COMPUTE_HAUSDORFF
        )
        
        if result is not None:
            results_list.append(result)
            
            if result['status'] == 'success':
                successful += 1
            else:
                failed += 1
            
            # Save periodically
            if len(results_list) % SAVE_INTERVAL == 0:
                df = pd.DataFrame(results_list)
                save_results(df, OUTPUT_FILE)
                logger.info(f"Checkpoint: Saved {len(results_list)} results")
        else:
            failed += 1
    
    # Final save
    df = pd.DataFrame(results_list)
    save_results(df, OUTPUT_FILE)
    
    # Compute summary statistics
    elapsed_time = time.time() - start_time
    
    logger.info("\n" + "=" * 70)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total patients: {total_patients}")
    logger.info(f"Successfully processed: {successful}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Skipped (already done): {skipped}")
    logger.info(f"Total time: {elapsed_time/60:.2f} minutes")
    logger.info(f"Average time per patient: {elapsed_time/max(successful, 1):.2f} seconds")
    
    # Statistics on successful cases
    if successful > 0:
        success_df = df[df['status'] == 'success']
        
        logger.info("\n" + "=" * 70)
        logger.info("METRICS STATISTICS (Successful cases)")
        logger.info("=" * 70)
        
        metrics_to_show = ['dice_wt', 'dice_tc', 'dice_et', 'dice_mean']
        if COMPUTE_HAUSDORFF:
            metrics_to_show += ['hausdorff_wt', 'hausdorff_tc', 'hausdorff_et', 'hausdorff_mean']
        
        for metric in metrics_to_show:
            if metric in success_df.columns:
                values = success_df[metric].values
                # Filter out inf values for hausdorff
                if 'hausdorff' in metric:
                    values = values[np.isfinite(values)]
                
                if len(values) > 0:
                    logger.info(f"\n{metric.upper()}:")
                    logger.info(f"  Mean:   {np.mean(values):.4f}")
                    logger.info(f"  Median: {np.median(values):.4f}")
                    logger.info(f"  Std:    {np.std(values):.4f}")
                    logger.info(f"  Min:    {np.min(values):.4f}")
                    logger.info(f"  Max:    {np.max(values):.4f}")
        
        # Distribution of Dice scores
        logger.info("\n" + "=" * 70)
        logger.info("DICE SCORE DISTRIBUTION")
        logger.info("=" * 70)
        
        dice_mean = success_df['dice_mean'].values
        bins = [0, 0.5, 0.7, 0.8, 0.9, 1.0]
        labels = ['Poor (<0.5)', 'Fair (0.5-0.7)', 'Good (0.7-0.8)', 'Very Good (0.8-0.9)', 'Excellent (>0.9)']
        
        for i in range(len(bins)-1):
            count = np.sum((dice_mean >= bins[i]) & (dice_mean < bins[i+1]))
            percentage = (count / len(dice_mean)) * 100
            logger.info(f"  {labels[i]:20s}: {count:4d} patients ({percentage:5.1f}%)")
    
    logger.info("\n" + "=" * 70)
    logger.info(f"✅ Results saved to: {OUTPUT_FILE}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()