"""Enhanced SNR calculator using brain masks and tissue information."""

import numpy as np
import time
from typing import Dict, Optional, Tuple
from .base import BaseMetricCalculator
from .snr_calculator import OptimizedSNRCalculator


class BrainMaskSNRCalculator(BaseMetricCalculator):
    """
    Enhanced SNR calculator using brain mask for accurate signal/noise separation.
    
    Uses brain mask to define signal regions and background regions more accurately
    than simple intensity thresholding.
    """
    
    def __init__(
        self,
        noise_region_method: str = "background_expansion",
        signal_region_method: str = "brain_core",
        background_percentile: float = 5.0,
        verbose: bool = False
    ):
        """
        Initialize enhanced SNR calculator.
        
        Args:
            noise_region_method: Method for defining noise region 
                ('background_expansion', 'brain_periphery', 'air_region')
            signal_region_method: Method for defining signal region
                ('brain_core', 'full_brain', 'tissue_specific')
            background_percentile: Percentile threshold for background detection
            verbose: Print detailed information
        """
        super().__init__("brain_mask_snr")
        self.noise_region_method = noise_region_method
        self.signal_region_method = signal_region_method
        self.background_percentile = background_percentile
        self.verbose = verbose
        
        # Cache for brain mask estimator
        self._brain_mask_estimator = None
    
    def calculate(self, image: np.ndarray, **kwargs) -> float:
        """
        Calculate enhanced SNR using brain mask.
        
        Args:
            image: 3D numpy array of MRI image
            **kwargs: Additional parameters (brain_mask, tissue_masks)
            
        Returns:
            SNR value using brain mask-based signal/noise separation
        """
        start_time = time.time()
        
        self._validate_image(image)
        
        # Get or create brain mask
        brain_mask = kwargs.get('brain_mask', None)
        if brain_mask is None:
            brain_mask = self._get_brain_mask(image)
        
        # Remove brain_mask from kwargs to avoid duplicate argument error
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'brain_mask'}
        
        # Define signal and noise regions
        signal_region = self._define_signal_region(image, brain_mask, **filtered_kwargs)
        noise_region = self._define_noise_region(image, brain_mask, **filtered_kwargs)
        
        # Calculate SNR
        snr_value = self._calculate_mask_based_snr(image, signal_region, noise_region)
        
        if self.verbose:
            elapsed = time.time() - start_time
            signal_voxels = np.sum(signal_region)
            noise_voxels = np.sum(noise_region)
            print(f"Brain mask SNR calculated in {elapsed:.3f}s: {snr_value:.4f}")
            print(f"  Signal region: {signal_voxels} voxels")
            print(f"  Noise region: {noise_voxels} voxels")
        
        return float(snr_value)
    
    def _define_signal_region(
        self, 
        image: np.ndarray, 
        brain_mask: np.ndarray, 
        **kwargs
    ) -> np.ndarray:
        """Define signal region based on brain mask and method."""
        
        # Ensure brain_mask has correct shape
        if brain_mask.shape != image.shape:
            if self.verbose:
                print(f"Warning: Brain mask shape {brain_mask.shape} != image shape {image.shape}")
            # Create a simple fallback
            return self._create_fallback_signal_region(image)
        
        if self.signal_region_method == "full_brain":
            return (brain_mask > 0).astype(bool)
        
        elif self.signal_region_method == "brain_core":
            # Use core brain region (eroded mask) to avoid edge effects
            try:
                from scipy import ndimage
                from skimage import morphology
                
                # Ensure brain_mask is boolean
                brain_bool = brain_mask.astype(bool)
                
                # Erode brain mask to get core region
                structure = morphology.ball(radius=2)
                core_mask = morphology.binary_erosion(brain_bool, structure)
                
                # Ensure we have enough voxels
                if np.sum(core_mask) < 1000:
                    return brain_bool  # Fallback to full brain
                
                return core_mask.astype(bool)
                
            except Exception as e:
                if self.verbose:
                    print(f"Error in brain_core method: {e}")
                return (brain_mask > 0).astype(bool)
        
        elif self.signal_region_method == "tissue_specific":
            # Use specific tissue type if available
            tissue_masks = kwargs.get('tissue_masks', None)
            if tissue_masks and 'gm' in tissue_masks:
                gm_mask = tissue_masks['gm']
                if gm_mask.shape == image.shape:
                    return (gm_mask > 0).astype(bool)
            
            # Fallback to full brain
            return (brain_mask > 0).astype(bool)
        
        else:
            return (brain_mask > 0).astype(bool)
    
    def _create_fallback_signal_region(self, image: np.ndarray) -> np.ndarray:
        """Create fallback signal region using simple thresholding."""
        try:
            from skimage import filters
            positive_voxels = image[image > 0]
            if len(positive_voxels) == 0:
                return np.zeros_like(image, dtype=bool)
            
            threshold = filters.threshold_otsu(positive_voxels) * 0.5
            return (image > threshold).astype(bool)
        except:
            # Ultimate fallback
            threshold = np.percentile(image[image > 0], 30) if np.sum(image > 0) > 0 else 0
            return (image > threshold).astype(bool)
    
    def _define_noise_region(
        self, 
        image: np.ndarray, 
        brain_mask: np.ndarray, 
        **kwargs
    ) -> np.ndarray:
        """Define noise region based on brain mask and method."""
        
        # Ensure brain_mask has correct shape
        if brain_mask.shape != image.shape:
            if self.verbose:
                print(f"Warning: Brain mask shape mismatch in noise region")
            return self._fallback_noise_region(image)
        
        try:
            if self.noise_region_method == "background_expansion":
                return self._background_expansion_noise_region(image, brain_mask)
            
            elif self.noise_region_method == "brain_periphery":
                return self._brain_periphery_noise_region(image, brain_mask)
            
            elif self.noise_region_method == "air_region":
                return self._air_region_noise_region(image, brain_mask)
            
            else:
                return self._fallback_noise_region(image)
                
        except Exception as e:
            if self.verbose:
                print(f"Error in noise region calculation: {e}")
            return self._fallback_noise_region(image)
    
    def _background_expansion_noise_region(self, image: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
        """Background expansion method for noise region."""
        try:
            from scipy import ndimage
            from skimage import morphology
            
            # Ensure brain_mask is boolean and correct shape
            brain_bool = brain_mask.astype(bool)
            
            # Expand brain mask
            structure = morphology.ball(radius=5)
            expanded_mask = morphology.binary_dilation(brain_bool, structure)
            
            # Noise region = expanded - original brain
            rim_region = expanded_mask & (~brain_bool)
            
            # Only include voxels with low intensity
            positive_mask = image > 0
            if np.sum(positive_mask) > 0:
                low_threshold = np.percentile(image[positive_mask], self.background_percentile)
                background_voxels = image < low_threshold
            else:
                background_voxels = np.ones_like(image, dtype=bool)
            
            noise_region = rim_region & background_voxels & positive_mask
            
            # Ensure we have enough noise voxels
            if np.sum(noise_region) < 100:
                return self._fallback_noise_region(image)
            
            return noise_region.astype(bool)
            
        except Exception:
            return self._fallback_noise_region(image)
    
    def _brain_periphery_noise_region(self, image: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
        """Brain periphery method for noise region."""
        try:
            from scipy import ndimage
            
            brain_bool = brain_mask.astype(bool)
            
            # Find brain edge voxels
            eroded = ndimage.binary_erosion(brain_bool, structure=np.ones((3,3,3)))
            brain_edges = brain_bool & (~eroded)
            
            # Filter for low-intensity edge voxels
            if np.sum(brain_edges) > 0:
                edge_intensities = image[brain_edges]
                if len(edge_intensities) > 0:
                    low_threshold = np.percentile(edge_intensities, 25)
                    noise_region = brain_edges & (image < low_threshold)
                    
                    if np.sum(noise_region) >= 100:
                        return noise_region.astype(bool)
            
            return self._fallback_noise_region(image)
            
        except Exception:
            return self._fallback_noise_region(image)
    
    def _air_region_noise_region(self, image: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
        """Air region method for noise region."""
        try:
            brain_bool = brain_mask.astype(bool)
            positive_mask = image > 0
            
            if np.sum(positive_mask) > 0:
                air_threshold = np.percentile(image[positive_mask], 5)
            else:
                return self._fallback_noise_region(image)
            
            outside_brain = ~brain_bool
            noise_region = outside_brain & positive_mask & (image < air_threshold)
            
            if np.sum(noise_region) >= 100:
                return noise_region.astype(bool)
            else:
                return self._fallback_noise_region(image)
                
        except Exception:
            return self._fallback_noise_region(image)
    
    def _fallback_noise_region(self, image: np.ndarray) -> np.ndarray:
        """Fallback noise region using simple intensity thresholding."""
        
        positive_voxels = image[image > 0]
        if len(positive_voxels) == 0:
            return np.zeros_like(image, dtype=bool)
        
        noise_threshold = np.percentile(positive_voxels, self.background_percentile)
        return (image > 0) & (image <= noise_threshold)
    
    def _calculate_mask_based_snr(
        self, 
        image: np.ndarray, 
        signal_region: np.ndarray, 
        noise_region: np.ndarray
    ) -> float:
        """Calculate SNR using defined signal and noise regions."""
        
        # Ensure masks have correct shape and dtype
        if signal_region.shape != image.shape:
            if self.verbose:
                print(f"Warning: Signal region shape {signal_region.shape} != image shape {image.shape}")
            return 0.0
            
        if noise_region.shape != image.shape:
            if self.verbose:
                print(f"Warning: Noise region shape {noise_region.shape} != image shape {image.shape}")
            return 0.0
        
        # Convert to boolean if needed
        signal_region = signal_region.astype(bool)
        noise_region = noise_region.astype(bool)
        
        # Extract signal and noise values
        signal_values = image[signal_region]
        noise_values = image[noise_region]
        
        if len(signal_values) == 0:
            if self.verbose:
                print("Warning: No signal voxels found")
            return 0.0
            
        if len(noise_values) == 0:
            if self.verbose:
                print("Warning: No noise voxels found")
            return 0.0
        
        # Calculate SNR
        signal_mean = np.mean(signal_values)
        noise_std = np.std(noise_values)
        
        if noise_std == 0:
            return float('inf')
        
        snr = signal_mean / noise_std
        return snr
    
    def _get_brain_mask(self, image: np.ndarray) -> np.ndarray:
        """Get brain mask for SNR calculation."""
        
        if self._brain_mask_estimator is None:
            # Lazy import to avoid circular dependencies
            from .tissue_analysis import BrainMaskEstimator
            
            self._brain_mask_estimator = BrainMaskEstimator(
                method="otsu_morphology",
                min_brain_size=500,
                fill_holes=False,  # Fast mode for SNR
                verbose=False
            )
        
        return self._brain_mask_estimator.estimate_mask(image)
    
    def calculate_detailed_snr_metrics(
        self, 
        image: np.ndarray, 
        brain_mask: Optional[np.ndarray] = None,
        tissue_masks: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive SNR metrics using different approaches.
        
        Returns:
            Dictionary with multiple SNR measurements
        """
        start_time = time.time()
        
        # Get brain mask if needed
        if brain_mask is None:
            brain_mask = self._get_brain_mask(image)
        
        metrics = {}
        
        # Test different signal/noise region definitions
        region_combinations = [
            ("full_brain", "background_expansion", "Full Brain vs Background"),
            ("brain_core", "background_expansion", "Brain Core vs Background"), 
            ("brain_core", "brain_periphery", "Brain Core vs Periphery"),
        ]
        
        for signal_method, noise_method, description in region_combinations:
            # Temporarily change methods
            original_signal_method = self.signal_region_method
            original_noise_method = self.noise_region_method
            
            self.signal_region_method = signal_method
            self.noise_region_method = noise_method
            
            try:
                snr_value = self.calculate(
                    image, 
                    brain_mask=brain_mask, 
                    tissue_masks=tissue_masks
                )
                
                metric_name = f"snr_{signal_method}_{noise_method}"
                metrics[metric_name] = snr_value
                
            except Exception as e:
                if self.verbose:
                    print(f"Failed to calculate {description}: {e}")
                metrics[f"snr_{signal_method}_{noise_method}"] = 0.0
            
            # Restore original methods
            self.signal_region_method = original_signal_method
            self.noise_region_method = original_noise_method
        
        # Add tissue-specific SNR if tissue masks available
        if tissue_masks:
            for tissue_name, tissue_mask in tissue_masks.items():
                if np.sum(tissue_mask) > 100:  # Sufficient voxels
                    tissue_values = image[tissue_mask > 0]
                    if len(tissue_values) > 0:
                        tissue_mean = np.mean(tissue_values)
                        tissue_std = np.std(tissue_values)
                        
                        if tissue_std > 0:
                            tissue_snr = tissue_mean / tissue_std
                            metrics[f"snr_{tissue_name}_internal"] = tissue_snr
        
        # Overall assessment
        primary_snr = metrics.get("snr_brain_core_background_expansion", 0)
        metrics['primary_snr'] = primary_snr
        metrics['snr_grade'] = self._assess_snr_grade(primary_snr)
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Detailed SNR metrics calculated in {elapsed:.3f}s")
            for metric_name, value in metrics.items():
                if metric_name != 'snr_grade':
                    print(f"  {metric_name}: {value:.4f}")
                else:
                    print(f"  {metric_name}: {value}")
        
        return metrics
    
    def _assess_snr_grade(self, snr_value: float) -> str:
        """Assess SNR quality grade."""
        
        if snr_value >= 15.0:
            return "Excellent"
        elif snr_value >= 10.0:
            return "Good"
        elif snr_value >= 7.0:
            return "Acceptable"
        elif snr_value >= 4.0:
            return "Poor"
        else:
            return "Very Poor"


class FastBrainSNRCalculator(BaseMetricCalculator):
    """
    Fast brain-mask SNR calculator optimized for express pipeline.
    
    Uses simplified brain region detection and fast SNR calculation.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize fast brain SNR calculator.
        
        Args:
            verbose: Print timing information
        """
        super().__init__("fast_brain_snr")
        self.verbose = verbose
    
    def calculate(self, image: np.ndarray, **kwargs) -> float:
        """
        Calculate fast brain-based SNR.
        
        Uses simple intensity thresholding to approximate brain/background regions.
        """
        start_time = time.time()
        
        self._validate_image(image)
        
        # Get brain mask if provided, otherwise use fast approximation
        brain_mask = kwargs.get('brain_mask', None)
        
        if brain_mask is not None:
            # Use provided brain mask
            signal_region = brain_mask > 0
        else:
            # Fast brain approximation using Otsu thresholding
            from skimage import filters
            
            positive_voxels = image[image > 0]
            if len(positive_voxels) == 0:
                return 0.0
            
            try:
                brain_threshold = filters.threshold_otsu(positive_voxels) * 0.3  # Lower threshold for brain
                signal_region = image > brain_threshold
            except:
                # Fallback to percentile
                brain_threshold = np.percentile(positive_voxels, 20)
                signal_region = image > brain_threshold
        
        # Define noise region as low-intensity background
        positive_mask = image > 0
        if np.sum(positive_mask) == 0:
            return 0.0
        
        noise_threshold = np.percentile(image[positive_mask], 5)
        noise_region = positive_mask & (image <= noise_threshold) & (~signal_region)
        
        # Calculate SNR
        if np.sum(signal_region) == 0 or np.sum(noise_region) == 0:
            return 0.0
        
        signal_mean = np.mean(image[signal_region])
        noise_std = np.std(image[noise_region])
        
        if noise_std == 0:
            return float('inf')
        
        snr = signal_mean / noise_std
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Fast brain SNR calculated in {elapsed:.3f}s: {snr:.4f}")
        
        return float(snr)