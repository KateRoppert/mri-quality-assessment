"""Signal-to-Noise Ratio calculator."""

import numpy as np
from .base import BaseMetricCalculator


class GlobalSNRCalculator(BaseMetricCalculator):
    """Calculate Global Signal-to-Noise Ratio without skull stripping."""
    
    def __init__(self, threshold_percentile: float = 10):
        super().__init__("global_snr")
        self.threshold_percentile = threshold_percentile
        
        if not 0 < threshold_percentile < 50:
            raise ValueError("Threshold percentile must be between 0 and 50")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate Global SNR using simple thresholding.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            SNR value as float
        """
        self._validate_image(image)
        
        # Remove zero/negative values
        positive_voxels = image[image > 0]
        if len(positive_voxels) == 0:
            return 0.0
        
        # Special case: if image is uniform or nearly uniform
        if np.std(positive_voxels) < 1e-6:
            # For uniform image, SNR is theoretically infinite
            # Return a high value instead
            return 1000.0
        
        # Calculate threshold to separate signal from noise
        threshold = np.percentile(positive_voxels, self.threshold_percentile)
        
        # Signal region: voxels above or equal to threshold (fixed: >= instead of >)
        signal_region = image[image >= threshold]
        if len(signal_region) == 0:
            return 0.0
        
        # Noise region: voxels below threshold but above zero  
        noise_region = image[(image > 0) & (image < threshold)]
        if len(noise_region) == 0:
            # If no noise region, use signal variability as noise estimate
            signal_std = np.std(signal_region)
            if signal_std < 1e-6:
                return 1000.0  # Nearly perfect signal
            else:
                signal_mean = np.mean(signal_region)
                return signal_mean / signal_std
        
        # Calculate SNR
        signal_mean = np.mean(signal_region)
        noise_std = np.std(noise_region)
        
        return signal_mean / noise_std if noise_std > 0 else 1000.0