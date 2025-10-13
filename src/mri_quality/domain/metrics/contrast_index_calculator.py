"""Contrast index calculator."""

import numpy as np
from .base import BaseMetricCalculator


class ContrastIndexCalculator(BaseMetricCalculator):
    """Calculate contrast index using intensity range."""
    
    def __init__(self, method: str = "rms_contrast"):
        super().__init__("contrast_index")
        self.method = method
        
        valid_methods = ["rms_contrast", "michelson_contrast", "weber_contrast"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate contrast index.
        
        Higher values indicate better contrast between tissues.
        Low contrast may indicate poor acquisition parameters or hardware issues.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Contrast value (higher = more contrast)
        """
        self._validate_image(image)
        
        # Extract brain tissue
        positive_voxels = image[image > 0]
        
        if len(positive_voxels) == 0:
            return 0.0
        
        if self.method == "rms_contrast":
            # RMS contrast - most common and robust
            mean_intensity = np.mean(positive_voxels)
            rms_contrast = np.sqrt(np.mean((positive_voxels - mean_intensity) ** 2))
            return float(rms_contrast)
        
        elif self.method == "michelson_contrast":
            # Michelson contrast: (max - min) / (max + min)
            max_intensity = np.max(positive_voxels)
            min_intensity = np.min(positive_voxels)
            
            if max_intensity + min_intensity == 0:
                return 0.0
            
            michelson = (max_intensity - min_intensity) / (max_intensity + min_intensity)
            return float(michelson)
        
        elif self.method == "weber_contrast":
            # Weber contrast using percentiles to avoid outliers
            background = np.percentile(positive_voxels, 10)  # Low intensity
            signal = np.percentile(positive_voxels, 90)      # High intensity
            
            if background == 0:
                return float('inf')
            
            weber = (signal - background) / background
            return float(weber)
        
        return 0.0