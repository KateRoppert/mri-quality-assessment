"""Intensity uniformity calculator."""

import numpy as np
from .base import BaseMetricCalculator


class IntensityUniformityCalculator(BaseMetricCalculator):
    """Calculate intensity uniformity within brain tissue."""
    
    def __init__(self, method: str = "coefficient_of_variation"):
        super().__init__("intensity_uniformity")
        self.method = method
        
        valid_methods = ["coefficient_of_variation", "relative_std", "iqr_ratio"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate intensity uniformity.
        
        Lower values indicate more uniform intensity distribution.
        High values may indicate bias field artifacts or poor shimming.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Uniformity value (lower = more uniform)
        """
        self._validate_image(image)
        
        # Extract brain tissue (positive voxels)
        positive_voxels = image[image > 0]
        
        if len(positive_voxels) == 0:
            return float('inf')  # Infinite non-uniformity for empty image
        
        if self.method == "coefficient_of_variation":
            mean_intensity = np.mean(positive_voxels)
            std_intensity = np.std(positive_voxels)
            return std_intensity / mean_intensity if mean_intensity > 0 else float('inf')
        
        elif self.method == "relative_std":
            mean_intensity = np.mean(positive_voxels)
            std_intensity = np.std(positive_voxels)
            max_intensity = np.max(positive_voxels)
            return std_intensity / max_intensity if max_intensity > 0 else float('inf')
        
        elif self.method == "iqr_ratio":
            q75, q25 = np.percentile(positive_voxels, [75, 25])
            median = np.median(positive_voxels)
            iqr = q75 - q25
            return iqr / median if median > 0 else float('inf')
        
        return 0.0