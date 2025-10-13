"""Noise level estimation calculator."""

import numpy as np
from .base import BaseMetricCalculator


class NoiseLevelCalculator(BaseMetricCalculator):
    """Estimate noise level using background regions."""
    
    def __init__(self, percentile_threshold: float = 5):
        super().__init__("noise_level")
        self.percentile_threshold = percentile_threshold
        
        if not 0 < percentile_threshold < 50:
            raise ValueError("Percentile threshold must be between 0 and 50")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Estimate noise level from background regions.
        
        Higher values indicate more noise in the image.
        This affects SNR and overall image quality.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Noise level (standard deviation of background)
        """
        self._validate_image(image)
        
        # Get all positive voxels
        positive_voxels = image[image > 0]
        
        if len(positive_voxels) == 0:
            return 0.0
        
        # Define background as lowest intensity positive voxels
        threshold = np.percentile(positive_voxels, self.percentile_threshold)
        
        # Background voxels (low intensity but above zero)
        background_voxels = image[(image > 0) & (image <= threshold)]
        
        if len(background_voxels) == 0:
            # If no background found, use a small fraction of all positive voxels
            sorted_voxels = np.sort(positive_voxels)
            n_background = max(100, len(sorted_voxels) // 20)  # 5% or min 100
            background_voxels = sorted_voxels[:n_background]
        
        # Noise level is standard deviation of background
        noise_level = np.std(background_voxels)
        
        return float(noise_level)