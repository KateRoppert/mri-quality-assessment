"""Inter-slice correlation calculator for motion detection."""

import numpy as np
from .base import BaseMetricCalculator


class InterSliceCorrelationCalculator(BaseMetricCalculator):
    """Calculate correlation between adjacent slices to detect motion."""
    
    def __init__(self, axis: int = 2, sample_slices: int = 10):
        super().__init__("inter_slice_correlation")
        self.axis = axis  # Usually z-axis (2) for axial slices
        self.sample_slices = sample_slices
        
        if axis not in [0, 1, 2]:
            raise ValueError("Axis must be 0, 1, or 2")
        if sample_slices <= 0:
            raise ValueError("Sample slices must be positive")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate mean correlation between adjacent slices.
        
        Higher values indicate better consistency between slices.
        Lower values may indicate motion artifacts or acquisition problems.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Correlation value (0-1 range, higher = less motion)
        """
        self._validate_image(image)
        
        if image.shape[self.axis] < 2:
            return 1.0  # Perfect correlation for single slice
        
        # Sample slices for efficiency on large volumes
        num_slices = image.shape[self.axis]
        
        if num_slices <= self.sample_slices:
            slice_indices = range(num_slices - 1)
        else:
            # Sample uniformly across the volume
            step = max(1, num_slices // self.sample_slices)
            slice_indices = range(0, num_slices - 1, step)
        
        correlations = []
        
        for i in slice_indices:
            # Get adjacent slices
            if self.axis == 0:
                slice1 = image[i, :, :]
                slice2 = image[i + 1, :, :]
            elif self.axis == 1:
                slice1 = image[:, i, :]
                slice2 = image[:, i + 1, :]
            else:  # axis == 2
                slice1 = image[:, :, i]
                slice2 = image[:, :, i + 1]
            
            # Focus on non-zero regions
            mask1 = slice1 > 0
            mask2 = slice2 > 0
            combined_mask = mask1 & mask2
            
            if np.sum(combined_mask) < 10:  # Too few voxels for reliable correlation
                continue
            
            values1 = slice1[combined_mask]
            values2 = slice2[combined_mask]
            
            # Calculate correlation if there's sufficient variance
            if len(values1) > 1 and np.std(values1) > 0 and np.std(values2) > 0:
                correlation = np.corrcoef(values1, values2)[0, 1]
                if not np.isnan(correlation):
                    correlations.append(correlation)
        
        if len(correlations) == 0:
            return 0.0
        
        # Return mean correlation, clipped to [0, 1]
        mean_correlation = np.mean(correlations)
        return float(np.clip(mean_correlation, 0, 1))