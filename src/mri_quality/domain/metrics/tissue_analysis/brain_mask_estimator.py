"""Brain mask estimation for MRI quality assessment."""

import numpy as np
from scipy import ndimage
from skimage import filters, morphology, measure
from typing import Tuple, Optional
import time


class BrainMaskEstimator:
    """
    Fast brain mask estimation using intensity-based methods.
    
    Designed for speed (<0.5s) rather than perfect accuracy.
    Good enough for quality metric enhancement.
    """
    
    def __init__(
        self,
        method: str = "otsu_morphology",
        min_brain_size: int = 1000,  # minimum voxels for brain region
        fill_holes: bool = True,
        verbose: bool = False
    ):
        """
        Initialize brain mask estimator.
        
        Args:
            method: Method for brain extraction ('otsu_morphology', 'adaptive_threshold')
            min_brain_size: Minimum size of brain region in voxels
            fill_holes: Whether to fill holes in the mask
            verbose: Print timing information
        """
        self.method = method
        self.min_brain_size = min_brain_size
        self.fill_holes = fill_holes
        self.verbose = verbose
        
        valid_methods = ["otsu_morphology", "adaptive_threshold"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}")
    
    def estimate_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Estimate brain mask from MRI image.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Binary mask (same shape as input) where 1 = brain, 0 = background
        """
        start_time = time.time()
        
        if len(image.shape) != 3:
            raise ValueError("Input must be 3D image")
        
        if self.method == "otsu_morphology":
            mask = self._otsu_morphology_method(image)
        elif self.method == "adaptive_threshold":
            mask = self._adaptive_threshold_method(image)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        # Post-processing
        mask = self._postprocess_mask(mask)
        
        if self.verbose:
            elapsed = time.time() - start_time
            brain_voxels = np.sum(mask)
            total_voxels = mask.size
            brain_percent = brain_voxels / total_voxels * 100
            
            print(f"Brain mask estimation: {elapsed:.3f}s")
            print(f"Brain region: {brain_voxels}/{total_voxels} voxels ({brain_percent:.1f}%)")
        
        return mask.astype(np.uint8)
    
    def _otsu_morphology_method(self, image: np.ndarray) -> np.ndarray:
        """
        Improved brain extraction using Otsu thresholding + morphological operations.
        
        Made less aggressive to preserve more brain tissue.
        """
        # Remove negative values and get positive voxels
        positive_image = np.maximum(image, 0)
        
        # Skip completely empty images
        if np.sum(positive_image) == 0:
            return np.zeros_like(image, dtype=bool)
        
        # Calculate Otsu threshold on non-zero voxels
        non_zero_voxels = positive_image[positive_image > 0]
        if len(non_zero_voxels) == 0:
            return np.zeros_like(image, dtype=bool)
        
        # Use lower fraction of Otsu threshold to be less aggressive
        try:
            otsu_threshold = filters.threshold_otsu(non_zero_voxels)
            # Use 50% of Otsu threshold to include more tissue (less aggressive)
            threshold = otsu_threshold * 0.5
        except:
            # Fallback to percentile if Otsu fails
            threshold = np.percentile(non_zero_voxels, 15)
        
        # Ensure minimum reasonable threshold
        min_threshold = np.percentile(non_zero_voxels, 5)
        threshold = max(threshold, min_threshold)
        
        # Apply threshold
        brain_mask = positive_image > threshold
        
        # Morphological operations to clean up the mask
        brain_mask = self._apply_morphological_operations(brain_mask)
        
        return brain_mask
    
    def _adaptive_threshold_method(self, image: np.ndarray) -> np.ndarray:
        """
        Improved adaptive thresholding method.
        
        Uses robust statistical approach that works well on both synthetic and real data.
        """
        # Remove negative values
        positive_image = np.maximum(image, 0)
        
        if np.sum(positive_image) == 0:
            return np.zeros_like(image, dtype=bool)
        
        # Get non-zero voxels for analysis
        non_zero_voxels = positive_image[positive_image > 0]
        
        if len(non_zero_voxels) == 0:
            return np.zeros_like(image, dtype=bool)
        
        # Robust threshold calculation using multiple statistics
        mean_intensity = np.mean(non_zero_voxels)
        std_intensity = np.std(non_zero_voxels)
        median_intensity = np.median(non_zero_voxels)
        
        # Calculate multiple candidate thresholds
        candidates = [
            mean_intensity * 0.3,  # 30% of mean
            median_intensity * 0.4,  # 40% of median  
            np.percentile(non_zero_voxels, 20),  # 20th percentile
            mean_intensity - 1.5 * std_intensity  # Mean - 1.5*std (excludes outliers)
        ]
        
        # Remove negative or very low candidates
        candidates = [c for c in candidates if c > np.percentile(non_zero_voxels, 5)]
        
        if not candidates:
            # Fallback to simple percentile
            threshold = np.percentile(non_zero_voxels, 15)
        else:
            # Use median of candidates for robustness
            threshold = np.median(candidates)
        
        # Ensure threshold is reasonable - not too high or too low
        threshold = np.clip(threshold, 
                          np.percentile(non_zero_voxels, 5),    # min threshold
                          np.percentile(non_zero_voxels, 60))   # max threshold
        
        # Apply threshold
        brain_mask = positive_image > threshold
        
        # Morphological operations
        brain_mask = self._apply_morphological_operations(brain_mask)
        
        return brain_mask
    
    def _apply_morphological_operations(self, mask: np.ndarray) -> np.ndarray:
        """Apply advanced morphological operations to create smooth, hole-free brain mask."""
        
        # Step 1: Remove very small noise objects
        mask = morphology.remove_small_objects(
            mask, 
            min_size=self.min_brain_size // 50,  # Remove tiny noise
            connectivity=3
        )
        
        # Step 2: Multi-level hole filling for better results
        if self.fill_holes:
            # Fill small holes slice-by-slice (more effective for ventricles)
            for axis in [0, 1, 2]:  # Fill holes in all three axes
                for slice_idx in range(mask.shape[axis]):
                    if axis == 0:
                        slice_mask = mask[slice_idx, :, :]
                    elif axis == 1:
                        slice_mask = mask[:, slice_idx, :]
                    else:
                        slice_mask = mask[:, :, slice_idx]
                    
                    filled_slice = ndimage.binary_fill_holes(slice_mask)
                    
                    if axis == 0:
                        mask[slice_idx, :, :] = filled_slice
                    elif axis == 1:
                        mask[:, slice_idx, :] = filled_slice
                    else:
                        mask[:, :, slice_idx] = filled_slice
            
            # Final 3D hole filling
            mask = ndimage.binary_fill_holes(mask)
        
        # Step 3: Morphological closing to connect nearby regions
        structure = morphology.ball(radius=3)
        mask = morphology.binary_closing(mask, structure)
        
        # Step 4: Smooth the boundaries
        # Small dilation followed by erosion for smoothing
        structure_smooth = morphology.ball(radius=2)
        mask = morphology.binary_dilation(mask, structure_smooth)
        mask = morphology.binary_erosion(mask, structure_smooth)
        
        # Step 5: Keep only the largest connected component (main brain)
        mask = self._keep_largest_component(mask)
        
        # Step 6: Final smoothing pass to eliminate remaining small holes
        if self.fill_holes:
            # One more round of hole filling after all other operations
            mask = ndimage.binary_fill_holes(mask)
        
        return mask
    
    def _keep_largest_component(self, mask: np.ndarray) -> np.ndarray:
        """Keep only the largest connected component (main brain region)."""
        
        # Find all connected components
        labeled_mask = measure.label(mask, connectivity=3)
        
        if labeled_mask.max() == 0:  # No components found
            return mask
        
        # Find the largest component
        component_sizes = np.bincount(labeled_mask.flat)[1:]  # Skip background (0)
        
        if len(component_sizes) == 0:
            return mask
        
        largest_component_label = np.argmax(component_sizes) + 1
        
        # Keep only the largest component
        largest_mask = labeled_mask == largest_component_label
        
        # Only use largest component if it's significantly large
        if np.sum(largest_mask) >= self.min_brain_size:
            return largest_mask
        else:
            return mask  # Return original if largest component is too small
    
    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """Final post-processing of the mask."""
        
        # Ensure minimum brain size
        if np.sum(mask) < self.min_brain_size:
            if self.verbose:
                print(f"Warning: Brain mask too small ({np.sum(mask)} voxels), returning empty mask")
            return np.zeros_like(mask, dtype=bool)
        
        return mask
    
    def get_brain_statistics(self, image: np.ndarray, mask: np.ndarray) -> dict:
        """
        Get statistics about the brain region.
        
        Args:
            image: Original MRI image
            mask: Brain mask
            
        Returns:
            Dictionary with brain statistics
        """
        brain_voxels = image[mask > 0]
        
        if len(brain_voxels) == 0:
            return {
                'brain_volume_voxels': 0,
                'brain_mean_intensity': 0.0,
                'brain_std_intensity': 0.0,
                'brain_min_intensity': 0.0,
                'brain_max_intensity': 0.0,
            }
        
        return {
            'brain_volume_voxels': len(brain_voxels),
            'brain_mean_intensity': float(np.mean(brain_voxels)),
            'brain_std_intensity': float(np.std(brain_voxels)),
            'brain_min_intensity': float(np.min(brain_voxels)),
            'brain_max_intensity': float(np.max(brain_voxels)),
        }


def quick_brain_mask(image: np.ndarray, verbose: bool = False) -> np.ndarray:
    """
    Convenience function for quick brain mask estimation.
    
    Args:
        image: 3D MRI image
        verbose: Print timing information
        
    Returns:
        Binary brain mask
    """
    estimator = BrainMaskEstimator(verbose=verbose)
    return estimator.estimate_mask(image)