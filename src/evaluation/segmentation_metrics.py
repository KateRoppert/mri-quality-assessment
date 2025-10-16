"""
Module for computing segmentation quality metrics.

This module provides functions to compute Dice Score, IoU, and Hausdorff Distance
for brain tumor segmentation, specifically designed for BraTS dataset format.
"""

import numpy as np
from scipy.spatial.distance import directed_hausdorff
from typing import Dict, Tuple, Optional
import warnings


def remap_prediction_to_brats(prediction: np.ndarray) -> np.ndarray:
    """
    Remap prediction labels to match BraTS standard.
    
    Fixes two issues:
    1. Classes 2 and 4 are swapped in predictions
    2. Class 3 doesn't exist in BraTS standard
    
    Args:
        prediction: 3D segmentation prediction array
        
    Returns:
        Remapped prediction with correct BraTS labels
    """
    prediction = prediction.copy()  # Don't modify original
    
    # Swap classes 2 and 4
    mask_2 = (prediction == 2)
    mask_4 = (prediction == 4)
    
    prediction[mask_2] = 4  # 2 → 4
    prediction[mask_4] = 2  # 4 → 2
    
    # Fix class 3 (map to class 1, as 81% overlaps with GT class 1)
    prediction[prediction == 3] = 1
    
    return prediction


def extract_brats_regions(segmentation: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extract BraTS tumor regions from segmentation mask.
    
    BraTS labels:
        0: Background
        1: NCR/NET (Necrotic/Non-enhancing tumor core)
        2: ED (Peritumoral edematous/invaded tissue)
        4: ET (GD-enhancing tumor)
    
    BraTS regions:
        WT (Whole Tumor) = {1, 2, 4}
        TC (Tumor Core) = {1, 4}
        ET (Enhancing Tumor) = {4}
    
    Args:
        segmentation: 3D numpy array with BraTS labels
        
    Returns:
        Dictionary with binary masks for each region:
        {'wt': binary_mask, 'tc': binary_mask, 'et': binary_mask}
    """
    regions = {
        'wt': np.isin(segmentation, [1, 2, 4]).astype(np.uint8),  # Whole Tumor
        'tc': np.isin(segmentation, [1, 4]).astype(np.uint8),     # Tumor Core
        'et': (segmentation == 4).astype(np.uint8)                # Enhancing Tumor
    }
    return regions


def dice_score(prediction: np.ndarray, ground_truth: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Dice Score (F1 score) between prediction and ground truth.
    
    Dice = 2 * |P ∩ G| / (|P| + |G|)
    
    Args:
        prediction: Binary prediction mask
        ground_truth: Binary ground truth mask
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice score in range [0, 1], where 1 is perfect overlap
    """
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)
    
    intersection = np.sum(prediction & ground_truth)
    union = np.sum(prediction) + np.sum(ground_truth)
    
    # Handle edge case: both masks are empty
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return float(dice)


def iou_score(prediction: np.ndarray, ground_truth: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard Index).
    
    IoU = |P ∩ G| / |P ∪ G|
    
    Args:
        prediction: Binary prediction mask
        ground_truth: Binary ground truth mask
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        IoU score in range [0, 1], where 1 is perfect overlap
    """
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)
    
    intersection = np.sum(prediction & ground_truth)
    union = np.sum(prediction | ground_truth)
    
    # Handle edge case: both masks are empty
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    iou = (intersection + smooth) / (union + smooth)
    return float(iou)


def hausdorff_distance_95(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """
    Compute 95th percentile Hausdorff Distance between prediction and ground truth.
    
    The Hausdorff distance measures the maximum distance between surfaces.
    95th percentile version is more robust to outliers.
    
    Args:
        prediction: Binary prediction mask
        ground_truth: Binary ground truth mask
        
    Returns:
        95th percentile Hausdorff distance in voxels.
        Returns np.inf if either mask is empty.
    """
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)
    
    # Get surface voxels (voxels with at least one background neighbor)
    pred_surface = get_surface_voxels(prediction)
    gt_surface = get_surface_voxels(ground_truth)
    
    # Handle empty surfaces
    if pred_surface.shape[0] == 0 or gt_surface.shape[0] == 0:
        return np.inf
    
    # Compute directed Hausdorff distances
    distances_pred_to_gt = compute_surface_distances(pred_surface, gt_surface)
    distances_gt_to_pred = compute_surface_distances(gt_surface, pred_surface)
    
    # Combine all distances
    all_distances = np.concatenate([distances_pred_to_gt, distances_gt_to_pred])
    
    # Return 95th percentile
    hd95 = np.percentile(all_distances, 95)
    return float(hd95)


def get_surface_voxels(mask: np.ndarray) -> np.ndarray:
    """
    Extract surface voxels from a binary mask.
    Surface voxels are those that have at least one background neighbor.
    
    Args:
        mask: Binary 3D mask
        
    Returns:
        Nx3 array of surface voxel coordinates
    """
    from scipy import ndimage
    
    # Erode mask by 1 voxel
    eroded = ndimage.binary_erosion(mask, iterations=1)
    
    # Surface is the difference
    surface = mask & ~eroded
    
    # Get coordinates
    surface_coords = np.argwhere(surface)
    
    return surface_coords


def compute_surface_distances(surface1: np.ndarray, surface2: np.ndarray) -> np.ndarray:
    """
    Compute minimum distances from each point in surface1 to surface2.
    
    Args:
        surface1: Nx3 array of coordinates
        surface2: Mx3 array of coordinates
        
    Returns:
        Array of N distances
    """
    from scipy.spatial import cKDTree
    
    # Build KD-tree for fast nearest neighbor search
    tree = cKDTree(surface2)
    
    # Find nearest neighbor distances
    distances, _ = tree.query(surface1)
    
    return distances


def compute_all_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    compute_hausdorff: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Compute all segmentation metrics for BraTS regions.
    
    Args:
        prediction: 3D segmentation prediction with BraTS labels
        ground_truth: 3D ground truth segmentation with BraTS labels
        compute_hausdorff: Whether to compute Hausdorff distance (slower)
        
    Returns:
        Dictionary with metrics for each region:
        {
            'wt': {'dice': float, 'iou': float, 'hausdorff': float},
            'tc': {'dice': float, 'iou': float, 'hausdorff': float},
            'et': {'dice': float, 'iou': float, 'hausdorff': float},
            'mean': {'dice': float, 'iou': float, 'hausdorff': float}
        }
    """
    # Extract regions
    pred_regions = extract_brats_regions(prediction)
    gt_regions = extract_brats_regions(ground_truth)
    
    results = {}
    
    # Compute metrics for each region
    for region_name in ['wt', 'tc', 'et']:
        pred_mask = pred_regions[region_name]
        gt_mask = gt_regions[region_name]
        
        region_metrics = {
            'dice': dice_score(pred_mask, gt_mask),
            'iou': iou_score(pred_mask, gt_mask)
        }
        
        if compute_hausdorff:
            try:
                hd = hausdorff_distance_95(pred_mask, gt_mask)
                region_metrics['hausdorff'] = hd
            except Exception as e:
                warnings.warn(f"Failed to compute Hausdorff for {region_name}: {e}")
                region_metrics['hausdorff'] = np.inf
        
        results[region_name] = region_metrics
    
    # Compute mean metrics across regions
    mean_metrics = {
        'dice': np.mean([results[r]['dice'] for r in ['wt', 'tc', 'et']]),
        'iou': np.mean([results[r]['iou'] for r in ['wt', 'tc', 'et']])
    }
    
    if compute_hausdorff:
        # Filter out inf values for mean calculation
        hd_values = [results[r]['hausdorff'] for r in ['wt', 'tc', 'et']]
        finite_hd = [h for h in hd_values if np.isfinite(h)]
        mean_metrics['hausdorff'] = np.mean(finite_hd) if finite_hd else np.inf
    
    results['mean'] = mean_metrics
    
    return results


def format_metrics_for_display(metrics: Dict[str, Dict[str, float]]) -> str:
    """
    Format metrics dictionary for nice console display.
    
    Args:
        metrics: Results from compute_all_metrics()
        
    Returns:
        Formatted string
    """
    lines = []
    lines.append("=" * 60)
    lines.append("Segmentation Quality Metrics")
    lines.append("=" * 60)
    
    for region in ['wt', 'tc', 'et', 'mean']:
        region_name = {
            'wt': 'Whole Tumor (WT)',
            'tc': 'Tumor Core (TC)',
            'et': 'Enhancing Tumor (ET)',
            'mean': 'Mean'
        }[region]
        
        lines.append(f"\n{region_name}:")
        lines.append(f"  Dice Score:      {metrics[region]['dice']:.4f}")
        lines.append(f"  IoU Score:       {metrics[region]['iou']:.4f}")
        
        if 'hausdorff' in metrics[region]:
            hd_str = f"{metrics[region]['hausdorff']:.2f}" if np.isfinite(metrics[region]['hausdorff']) else "inf"
            lines.append(f"  Hausdorff 95:    {hd_str}")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)