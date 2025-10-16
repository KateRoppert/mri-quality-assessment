"""
Script to visualize segmentation predictions and ground truth.

This helps understand what class 3 represents in the predictions.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


def find_ground_truth(patient_id: str, brats_root: Path) -> Path:
    """Find ground truth segmentation file for a patient."""
    patient_folder = brats_root / patient_id
    seg_files = list(patient_folder.glob("*_seg.nii.gz"))
    if len(seg_files) == 0:
        raise FileNotFoundError(f"No segmentation file found in {patient_folder}")
    return seg_files[0]


def find_middle_slice_with_tumor(segmentation: np.ndarray) -> int:
    """
    Find a middle slice that contains tumor for better visualization.
    
    Args:
        segmentation: 3D segmentation array
        
    Returns:
        Slice index with tumor
    """
    # Count non-zero voxels per slice
    tumor_per_slice = np.sum(segmentation > 0, axis=(0, 1))
    
    # Find slices with tumor
    tumor_slices = np.where(tumor_per_slice > 0)[0]
    
    if len(tumor_slices) == 0:
        # No tumor, return middle slice
        return segmentation.shape[2] // 2
    
    # Return middle tumor slice
    return tumor_slices[len(tumor_slices) // 2]


def visualize_patient(
    patient_id: str,
    predictions_dir: Path,
    brats_root: Path,
    output_dir: Path = None
):
    """
    Visualize segmentation for a patient.
    
    Args:
        patient_id: Patient ID
        predictions_dir: Directory with predictions
        brats_root: Root directory of BraTS dataset
        output_dir: Optional directory to save figures
    """
    print(f"\n{'=' * 70}")
    print(f"Visualizing Patient: {patient_id}")
    print(f"{'=' * 70}")
    
    # Load data
    loader = NiftiImageLoader()
    
    pred_file = predictions_dir / f"{patient_id}_segmentation.nii.gz"
    gt_file = find_ground_truth(patient_id, brats_root)
    
    # Also load T1ce modality for background
    t1ce_file = brats_root / patient_id / f"{patient_id}_t1ce.nii.gz"
    
    print(f"\n📁 Loading files...")
    prediction = loader.load_image(pred_file)
    ground_truth = loader.load_image(gt_file)
    
    if t1ce_file.exists():
        t1ce = loader.load_image(t1ce_file)
        print(f"  ✓ Loaded T1ce image")
    else:
        t1ce = None
        print(f"  ⚠️  T1ce not found, using empty background")
    
    # Analyze classes
    pred_classes = np.unique(prediction)
    gt_classes = np.unique(ground_truth)
    
    print(f"\n🏷️  Classes:")
    print(f"  Prediction:    {pred_classes}")
    print(f"  Ground Truth:  {gt_classes}")
    
    # Count voxels per class
    print(f"\n📊 Voxel counts in prediction:")
    for cls in pred_classes:
        count = np.sum(prediction == cls)
        percentage = (count / prediction.size) * 100
        print(f"  Class {int(cls)}: {count:>10} voxels ({percentage:.2f}%)")
    
    # Find good slice for visualization
    slice_idx = find_middle_slice_with_tumor(ground_truth)
    print(f"\n🎯 Selected slice: {slice_idx}/{prediction.shape[2]}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Patient: {patient_id} (Slice {slice_idx})', fontsize=16, fontweight='bold')
    
    # Define colors for each class
    # 0=black, 1=red, 2=green, 3=blue, 4=yellow
    colors = ['black', 'red', 'green', 'blue', 'yellow']
    cmap = ListedColormap(colors)
    
    # Row 1: Ground Truth
    # GT with T1ce background
    if t1ce is not None:
        axes[0, 0].imshow(t1ce[:, :, slice_idx], cmap='gray')
        axes[0, 0].imshow(np.ma.masked_where(ground_truth[:, :, slice_idx] == 0, 
                                              ground_truth[:, :, slice_idx]), 
                          cmap=cmap, alpha=0.6, vmin=0, vmax=4)
    else:
        axes[0, 0].imshow(ground_truth[:, :, slice_idx], cmap=cmap, vmin=0, vmax=4)
    axes[0, 0].set_title('Ground Truth (overlay)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # GT alone
    axes[0, 1].imshow(ground_truth[:, :, slice_idx], cmap=cmap, vmin=0, vmax=4)
    axes[0, 1].set_title('Ground Truth (mask only)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # GT legend
    axes[0, 2].axis('off')
    legend_text = "Ground Truth Classes:\n\n"
    legend_text += "0 = Background (black)\n"
    legend_text += "1 = NCR/NET (red)\n"
    legend_text += "2 = Edema (green)\n"
    legend_text += "4 = Enhancing (yellow)\n\n"
    legend_text += f"Classes present: {gt_classes}"
    axes[0, 2].text(0.1, 0.5, legend_text, fontsize=11, verticalalignment='center',
                     family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Row 2: Prediction
    # Prediction with T1ce background
    if t1ce is not None:
        axes[1, 0].imshow(t1ce[:, :, slice_idx], cmap='gray')
        axes[1, 0].imshow(np.ma.masked_where(prediction[:, :, slice_idx] == 0, 
                                              prediction[:, :, slice_idx]), 
                          cmap=cmap, alpha=0.6, vmin=0, vmax=4)
    else:
        axes[1, 0].imshow(prediction[:, :, slice_idx], cmap=cmap, vmin=0, vmax=4)
    axes[1, 0].set_title('Prediction (overlay)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Prediction alone
    axes[1, 1].imshow(prediction[:, :, slice_idx], cmap=cmap, vmin=0, vmax=4)
    axes[1, 1].set_title('Prediction (mask only)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # Prediction legend
    axes[1, 2].axis('off')
    legend_text = "Prediction Classes:\n\n"
    legend_text += "0 = Background (black)\n"
    legend_text += "1 = NCR/NET (red)\n"
    legend_text += "2 = Edema (green)\n"
    legend_text += "3 = ??? (blue) ⚠️\n"
    legend_text += "4 = Enhancing (yellow)\n\n"
    legend_text += f"Classes present: {pred_classes}"
    axes[1, 2].text(0.1, 0.5, legend_text, fontsize=11, verticalalignment='center',
                     family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save if output directory specified
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{patient_id}_visualization.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\n💾 Saved to: {output_file}")
    
    plt.show()
    
    # Additional analysis: where is class 3?
    if 3 in pred_classes:
        class_3_count = np.sum(prediction == 3)
        class_4_count = np.sum(prediction == 4)
        
        print(f"\n🔍 Class 3 Analysis:")
        print(f"  Class 3 voxels: {class_3_count}")
        print(f"  Class 4 voxels: {class_4_count}")
        print(f"  Ratio (3/4):    {class_3_count/class_4_count if class_4_count > 0 else 'N/A':.2f}")
        
        # Check spatial overlap with GT classes
        class_3_mask = (prediction == 3)
        
        overlap_with_gt = {}
        for gt_cls in gt_classes:
            if gt_cls == 0:
                continue
            gt_mask = (ground_truth == gt_cls)
            overlap = np.sum(class_3_mask & gt_mask)
            overlap_with_gt[int(gt_cls)] = overlap
        
        print(f"\n  Overlap with GT classes:")
        for gt_cls, overlap in overlap_with_gt.items():
            percentage = (overlap / class_3_count * 100) if class_3_count > 0 else 0
            print(f"    GT class {gt_cls}: {overlap} voxels ({percentage:.1f}%)")


def main():
    """Main function."""
    
    # Configure paths
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    PREDICTIONS_DIR = PROJECT_ROOT / "data/processed/segmentations"
    BRATS_ROOT = PROJECT_ROOT / "data/raw/BraTS2021"
    OUTPUT_DIR = PROJECT_ROOT / "data/processed/visualizations"
    
    print("=" * 70)
    print("SEGMENTATION VISUALIZATION")
    print("=" * 70)
    
    # Get patient ID to visualize (default: first one we tested)
    patient_id = "BraTS2021_00000"
    
    # Can specify different patient via command line
    if len(sys.argv) > 1:
        patient_id = sys.argv[1]
    
    print(f"\nPatient ID: {patient_id}")
    print(f"(Use: python visualize_segmentation.py PATIENT_ID to change)")
    
    visualize_patient(
        patient_id=patient_id,
        predictions_dir=PREDICTIONS_DIR,
        brats_root=BRATS_ROOT,
        output_dir=OUTPUT_DIR
    )
    
    print(f"\n{'=' * 70}")
    print("✅ Visualization complete!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()