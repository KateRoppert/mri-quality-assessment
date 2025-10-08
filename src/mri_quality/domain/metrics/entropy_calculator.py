"""Image entropy calculator."""

import numpy as np
from scipy.stats import entropy
from .base import BaseMetricCalculator


class EntropyCalculator(BaseMetricCalculator):
    """Calculate image entropy as quality metric."""
    
    def __init__(self, bins: int = 256):
        super().__init__("entropy")
        self.bins = bins
        
        if bins <= 0:
            raise ValueError("Number of bins must be positive")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate normalized entropy of image intensity distribution.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Entropy value as float
        """
        self._validate_image(image)
        
        # Remove zero values and flatten
        positive_voxels = image[image > 0].flatten()
        if len(positive_voxels) == 0:
            return 0.0
        
        # Calculate histogram
        hist, _ = np.histogram(positive_voxels, bins=self.bins, density=True)
        
        # Remove zero bins and normalize
        hist = hist[hist > 0]
        hist = hist / np.sum(hist)
        
        # Calculate entropy
        return entropy(hist, base=2)
