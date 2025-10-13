"""Optimized gradient sharpness calculators with different speed/accuracy tradeoffs."""

import numpy as np
from scipy import ndimage
from .base import BaseMetricCalculator

class GradientSharpnessCalculator(BaseMetricCalculator):
    """
    Gradient sharpness calculated on a subset of slices.
    Strategy: Process only central slices where most lesions occur.
    """
    
    def __init__(self, percentile: float = 95, slice_fraction: float = 0.5, axis: int = 2):
        super().__init__("slice_based_gradient_sharpness")
        self.percentile = percentile
        self.slice_fraction = slice_fraction
        self.axis = axis
        
        if not 0 < percentile <= 100:
            raise ValueError("Percentile must be between 0 and 100")
        if not 0 < slice_fraction <= 1:
            raise ValueError("Slice fraction must be between 0 and 1")
        if axis not in [0, 1, 2]:
            raise ValueError("Axis must be 0, 1, or 2")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate sharpness on central slices only.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Sharpness value (higher = sharper)
        """
        self._validate_image(image)
        
        # Select central slices
        num_slices = image.shape[self.axis]
        num_selected = max(1, int(num_slices * self.slice_fraction))
        
        start_slice = (num_slices - num_selected) // 2
        end_slice = start_slice + num_selected
        
        # Extract central slices
        if self.axis == 0:
            central_image = image[start_slice:end_slice, :, :]
        elif self.axis == 1:
            central_image = image[:, start_slice:end_slice, :]
        else:  # axis == 2
            central_image = image[:, :, start_slice:end_slice]
        
        # Extract positive voxels
        positive_voxels = central_image > 0
        if not np.any(positive_voxels):
            return 0.0
        
        # Calculate gradients using Sobel
        gradient_x = ndimage.sobel(central_image, axis=0)
        gradient_y = ndimage.sobel(central_image, axis=1) 
        gradient_z = ndimage.sobel(central_image, axis=2)
        
        # Gradient magnitude
        gradient_magnitude = np.sqrt(
            gradient_x**2 + gradient_y**2 + gradient_z**2
        )
        
        # Focus on brain tissue gradients only
        brain_gradients = gradient_magnitude[positive_voxels]
        
        if len(brain_gradients) == 0:
            return 0.0
        
        # Calculate percentile
        sharpness = np.percentile(brain_gradients, self.percentile)
        
        return float(sharpness)