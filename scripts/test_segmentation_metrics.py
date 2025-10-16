"""
Test script for segmentation metrics computation.

This script tests the segmentation metrics module on a few sample patients
to verify everything works correctly before running on the full dataset.
"""

import sys
from pathlib import Path
import numpy as np
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation.segmentation_metrics import compute_all_metrics, format_metrics_for_display
from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


def find_ground_truth(patient_id: str, brats_root: Path) -> Path:
    """
    Find ground truth segmentation file for a patient.
    
    Args:
        patient_id: Patient ID (e.g., 'BraTS2021_00000')
        brats_root: Root directory of BraTS dataset
        
    Returns:
        Path to ground truth segmentation file
    """
    # Look for patient folder
    patient_folder = brats_root / patient_id
    
    if not patient_folder.exists():
        raise FileNotFoundError(f"Patient folder not found: {patient_folder}")
    
    # Look for segmentation file (usually ends with _seg.nii.gz)
    seg_files = list(patient_folder.glob("*_seg.nii.gz"))
    
    if len(seg_files) == 0:
        raise FileNotFoundError(f"No segmentation file found in {patient_folder}")
    
    if len(seg_files) > 1:
        print(f"Warning: Multiple segmentation files found, using first one")
    
    return seg_files[0]


def test_single_patient(
    patient_id: str,
    predictions_dir: Path,
    brats_root: Path,
    compute_hausdorff: bool = True
):
    """
    Test metrics computation on a single patient.
    
    Args:
        patient_id: Patient ID
        predictions_dir: Directory with predictions
        brats_root: Root directory of BraTS dataset
        compute_hausdorff: Whether to compute Hausdorff distance
    """
    print(f"\n{'=' * 70}")
    print(f"Testing Patient: {patient_id}")
    print(f"{'=' * 70}")
    
    try:
        # Find prediction file
        pred_file = predictions_dir / f"{patient_id}_segmentation.nii.gz"
        if not pred_file.exists():
            print(f"❌ Prediction file not found: {pred_file}")
            return None
        
        # Find ground truth file
        gt_file = find_ground_truth(patient_id, brats_root)
        
        print(f"\n📁 Files:")
        print(f"  Prediction: {pred_file}")
        print(f"  Ground Truth: {gt_file}")
        
        # Initialize loader
        loader = NiftiImageLoader()
        
        # Load data
        print(f"\n⏳ Loading data...")
        start_time = time.time()
        
        prediction = loader.load_image(pred_file)
        ground_truth = loader.load_image(gt_file)
        
        load_time = time.time() - start_time
        print(f"  ✓ Data loaded in {load_time:.2f}s")
        
        # Check shapes
        print(f"\n📊 Data shapes:")
        print(f"  Prediction: {prediction.shape}")
        print(f"  Ground Truth: {ground_truth.shape}")
        
        if prediction.shape != ground_truth.shape:
            print(f"  ⚠️  Warning: Shape mismatch!")
            print(f"  Attempting to continue anyway...")
        
        # Check unique values
        print(f"\n🏷️  Unique labels:")
        print(f"  Prediction: {np.unique(prediction)}")
        print(f"  Ground Truth: {np.unique(ground_truth)}")
        
        # Compute metrics
        print(f"\n🧮 Computing metrics...")
        start_time = time.time()
        
        metrics = compute_all_metrics(
            prediction=prediction,
            ground_truth=ground_truth,
            compute_hausdorff=compute_hausdorff
        )
        
        compute_time = time.time() - start_time
        print(f"  ✓ Metrics computed in {compute_time:.2f}s")
        
        # Display results
        print(f"\n{format_metrics_for_display(metrics)}")
        
        # Return metrics for further analysis
        return metrics
        
    except Exception as e:
        print(f"\n❌ Error processing patient {patient_id}:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main function to test metrics on sample patients."""
    
    # Configure paths
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    PREDICTIONS_DIR = PROJECT_ROOT / "data/processed/segmentations"
    BRATS_ROOT = PROJECT_ROOT / "data/raw/BraTS2021"
    
    print("=" * 70)
    print("SEGMENTATION METRICS TEST")
    print("=" * 70)
    print(f"\n📂 Configuration:")
    print(f"  Predictions: {PREDICTIONS_DIR}")
    print(f"  BraTS Data: {BRATS_ROOT}")
    
    # Check if directories exist
    if not PREDICTIONS_DIR.exists():
        print(f"\n❌ Error: Predictions directory not found!")
        print(f"  Expected: {PREDICTIONS_DIR}")
        sys.exit(1)
    
    if not BRATS_ROOT.exists():
        print(f"\n❌ Error: BraTS data directory not found!")
        print(f"  Expected: {BRATS_ROOT}")
        print(f"\n💡 Please update BRATS_ROOT path in the script if needed.")
        sys.exit(1)
    
    # Get list of available predictions
    pred_files = sorted(PREDICTIONS_DIR.glob("*_segmentation.nii.gz"))
    
    if len(pred_files) == 0:
        print(f"\n❌ Error: No prediction files found in {PREDICTIONS_DIR}")
        sys.exit(1)
    
    print(f"\n✓ Found {len(pred_files)} prediction files")
    
    # Test on first 3 patients
    num_test_patients = min(3, len(pred_files))
    print(f"\n🧪 Testing on {num_test_patients} sample patients...")
    
    results = []
    
    for i, pred_file in enumerate(pred_files[:num_test_patients]):
        # Extract patient ID from filename
        # Assuming format: BraTS2021_00000_segmentation.nii.gz -> BraTS2021_00000
        patient_id = pred_file.stem.replace("_segmentation", "").replace(".nii", "")
        
        metrics = test_single_patient(
            patient_id=patient_id,
            predictions_dir=PREDICTIONS_DIR,
            brats_root=BRATS_ROOT,
            compute_hausdorff=True  # Set to False for faster testing
        )
        
        if metrics is not None:
            results.append({
                'patient_id': patient_id,
                'metrics': metrics
            })
    
    # Summary
    print(f"\n{'=' * 70}")
    print(f"SUMMARY")
    print(f"{'=' * 70}")
    print(f"\n✓ Successfully processed: {len(results)}/{num_test_patients} patients")
    
    if len(results) > 0:
        # Compute average metrics
        avg_dice_wt = np.mean([r['metrics']['wt']['dice'] for r in results])
        avg_dice_tc = np.mean([r['metrics']['tc']['dice'] for r in results])
        avg_dice_et = np.mean([r['metrics']['et']['dice'] for r in results])
        
        print(f"\n📊 Average Dice Scores:")
        print(f"  Whole Tumor (WT):     {avg_dice_wt:.4f}")
        print(f"  Tumor Core (TC):      {avg_dice_tc:.4f}")
        print(f"  Enhancing Tumor (ET): {avg_dice_et:.4f}")
        print(f"  Mean:                 {np.mean([avg_dice_wt, avg_dice_tc, avg_dice_et]):.4f}")
        
        print(f"\n✅ Metrics computation working correctly!")
        print(f"💡 Ready to process full dataset with batch script.")
    else:
        print(f"\n⚠️  No patients processed successfully.")
        print(f"💡 Please check paths and data format.")
    
    print(f"\n{'=' * 70}")


if __name__ == "__main__":
    main()