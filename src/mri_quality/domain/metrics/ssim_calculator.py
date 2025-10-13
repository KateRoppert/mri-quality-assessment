"""SSIM (Structural Similarity Index) calculator for MRI quality assessment."""

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim
from skimage.util import img_as_float
import time
from typing import Dict, Optional, Tuple, Union
from .base import BaseMetricCalculator


class SSIMCalculator(BaseMetricCalculator):
    """
    Calculate SSIM-based quality metrics for MRI images.
    
    Implements multiple SSIM approaches optimized for MRI quality assessment:
    - Local quality variations (reference-free)
    - Cross-slice consistency 
    - Template-based comparison
    - Region-specific SSIM within brain mask
    """
    
    def __init__(
        self,
        window_size: int = 7,
        method: str = "cross_slice",
        use_brain_mask: bool = True,
        gaussian_weights: bool = True,
        sigma: float = 1.5,
        verbose: bool = False
    ):
        """
        Initialize SSIM calculator.
        
        Args:
            window_size: Size of sliding window for SSIM calculation (odd number)
            method: SSIM method ('cross_slice', 'local_variance', 'template')
            use_brain_mask: Whether to restrict SSIM to brain regions
            gaussian_weights: Use gaussian weights in SSIM window
            sigma: Standard deviation for gaussian weights
            verbose: Print detailed information
        """
        super().__init__("ssim")
        self.window_size = window_size
        self.method = method
        self.use_brain_mask = use_brain_mask
        self.gaussian_weights = gaussian_weights
        self.sigma = sigma
        self.verbose = verbose
        
        # Validate parameters
        if window_size % 2 == 0:
            raise ValueError("Window size must be odd")
        
        valid_methods = ["cross_slice", "local_variance", "template", "all"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}")
        
        # Cache for brain mask estimator
        self._brain_mask_estimator = None
    
    def calculate(self, image: np.ndarray, **kwargs) -> float:
        """
        Calculate SSIM-based quality metric.
        
        Args:
            image: 3D numpy array of MRI image
            **kwargs: Additional parameters (brain_mask, reference_image, etc.)
            
        Returns:
            SSIM-based quality score (higher = better quality)
        """
        start_time = time.time()
        
        self._validate_image(image)
        
        # Get or create brain mask if needed
        brain_mask = kwargs.get('brain_mask', None)
        if self.use_brain_mask and brain_mask is None:
            brain_mask = self._get_brain_mask(image)
        
        # Calculate SSIM based on selected method
        if self.method == "cross_slice":
            ssim_score = self._calculate_cross_slice_ssim(image, brain_mask)
        elif self.method == "local_variance":
            ssim_score = self._calculate_local_variance_ssim(image, brain_mask)
        elif self.method == "template":
            reference_image = kwargs.get('reference_image', None)
            ssim_score = self._calculate_template_ssim(image, reference_image, brain_mask)
        elif self.method == "all":
            ssim_score = self._calculate_combined_ssim(image, brain_mask, kwargs)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"SSIM calculation ({self.method}) completed in {elapsed:.3f}s: {ssim_score:.4f}")
        
        return float(ssim_score)
    
    def _calculate_cross_slice_ssim(self, image: np.ndarray, brain_mask: Optional[np.ndarray] = None) -> float:
        """
        Calculate average SSIM between consecutive slices.
        
        This measures consistency and smoothness across the z-axis,
        which can indicate motion artifacts or acquisition problems.
        """
        if image.shape[2] < 2:
            return 1.0  # Single slice, perfect consistency
        
        ssim_scores = []
        
        for z in range(image.shape[2] - 1):
            slice_1 = image[:, :, z]
            slice_2 = image[:, :, z + 1]
            
            # Apply brain mask if provided
            if brain_mask is not None:
                mask_1 = brain_mask[:, :, z]
                mask_2 = brain_mask[:, :, z + 1]
                
                # Skip slices with insufficient brain tissue
                if np.sum(mask_1) < 100 or np.sum(mask_2) < 100:
                    continue
                
                # Create combined mask
                combined_mask = mask_1 & mask_2
                
                if np.sum(combined_mask) < 100:
                    continue
                
                # Extract brain regions
                slice_1 = slice_1 * combined_mask
                slice_2 = slice_2 * combined_mask
            
            # Normalize slices to [0, 1] range
            slice_1_norm = self._normalize_slice(slice_1)
            slice_2_norm = self._normalize_slice(slice_2)
            
            try:
                # Calculate SSIM between consecutive slices
                ssim_value = ssim(
                    slice_1_norm,
                    slice_2_norm,
                    win_size=self.window_size,
                    gaussian_weights=self.gaussian_weights,
                    sigma=self.sigma,
                    data_range=1.0
                )
                ssim_scores.append(ssim_value)
                
            except Exception:
                # Skip problematic slice pairs
                continue
        
        if not ssim_scores:
            return 0.5  # Default score if no valid comparisons
        
        return np.mean(ssim_scores)
    
    def _calculate_local_variance_ssim(self, image: np.ndarray, brain_mask: Optional[np.ndarray] = None) -> float:
        """
        Calculate SSIM-based measure of local image quality variations.
        
        Compares local regions to their smoothed versions to detect
        noise, artifacts, and quality inconsistencies.
        """
        # Create smoothed reference image
        sigma_smooth = max(1.0, self.window_size / 3.0)
        smoothed_image = ndimage.gaussian_filter(image, sigma=sigma_smooth)
        
        ssim_scores = []
        n_slices = image.shape[2]
        
        # Sample slices for efficiency (every nth slice)
        slice_step = max(1, n_slices // 20)  # Sample ~20 slices
        
        for z in range(0, n_slices, slice_step):
            original_slice = image[:, :, z]
            smoothed_slice = smoothed_image[:, :, z]
            
            # Apply brain mask if provided
            if brain_mask is not None:
                mask = brain_mask[:, :, z]
                if np.sum(mask) < 100:  # Skip slices with little brain tissue
                    continue
                
                original_slice = original_slice * mask
                smoothed_slice = smoothed_slice * mask
            
            # Normalize slices
            original_norm = self._normalize_slice(original_slice)
            smoothed_norm = self._normalize_slice(smoothed_slice)
            
            try:
                # SSIM between original and smoothed
                ssim_value = ssim(
                    original_norm,
                    smoothed_norm,
                    win_size=self.window_size,
                    gaussian_weights=self.gaussian_weights,
                    sigma=self.sigma,
                    data_range=1.0
                )
                ssim_scores.append(ssim_value)
                
            except Exception:
                continue
        
        if not ssim_scores:
            return 0.5
        
        return np.mean(ssim_scores)
    
    def _calculate_template_ssim(
        self, 
        image: np.ndarray, 
        reference_image: Optional[np.ndarray] = None,
        brain_mask: Optional[np.ndarray] = None
    ) -> float:
        """
        Calculate SSIM compared to a reference template image.
        
        Requires a high-quality reference image of similar anatomy.
        """
        if reference_image is None:
            if self.verbose:
                print("No reference image provided for template SSIM, using local variance method")
            return self._calculate_local_variance_ssim(image, brain_mask)
        
        if image.shape != reference_image.shape:
            if self.verbose:
                print("Image and reference shapes don't match, using local variance method")
            return self._calculate_local_variance_ssim(image, brain_mask)
        
        ssim_scores = []
        n_slices = image.shape[2]
        
        # Sample slices for efficiency
        slice_step = max(1, n_slices // 15)  # Sample ~15 slices
        
        for z in range(0, n_slices, slice_step):
            image_slice = image[:, :, z]
            ref_slice = reference_image[:, :, z]
            
            # Apply brain mask if provided
            if brain_mask is not None:
                mask = brain_mask[:, :, z]
                if np.sum(mask) < 100:
                    continue
                
                image_slice = image_slice * mask
                ref_slice = ref_slice * mask
            
            # Normalize slices
            image_norm = self._normalize_slice(image_slice)
            ref_norm = self._normalize_slice(ref_slice)
            
            try:
                ssim_value = ssim(
                    image_norm,
                    ref_norm,
                    win_size=self.window_size,
                    gaussian_weights=self.gaussian_weights,
                    sigma=self.sigma,
                    data_range=1.0
                )
                ssim_scores.append(ssim_value)
                
            except Exception:
                continue
        
        if not ssim_scores:
            return 0.5
        
        return np.mean(ssim_scores)
    
    def _calculate_combined_ssim(self, image: np.ndarray, brain_mask: Optional[np.ndarray], kwargs: Dict) -> float:
        """Calculate combined SSIM score from multiple methods."""
        
        cross_slice_score = self._calculate_cross_slice_ssim(image, brain_mask)
        local_variance_score = self._calculate_local_variance_ssim(image, brain_mask)
        
        # Weight the scores (cross-slice consistency is often more important)
        combined_score = 0.6 * cross_slice_score + 0.4 * local_variance_score
        
        return combined_score
    
    def _normalize_slice(self, slice_data: np.ndarray) -> np.ndarray:
        """Normalize slice to [0, 1] range for SSIM calculation."""
        
        # Remove zero background
        positive_values = slice_data[slice_data > 0]
        
        if len(positive_values) == 0:
            return np.zeros_like(slice_data, dtype=np.float64)
        
        # Robust normalization using percentiles
        low_percentile = np.percentile(positive_values, 1)
        high_percentile = np.percentile(positive_values, 99)
        
        if high_percentile <= low_percentile:
            return np.zeros_like(slice_data, dtype=np.float64)
        
        # Normalize to [0, 1]
        normalized = np.clip(
            (slice_data - low_percentile) / (high_percentile - low_percentile),
            0, 1
        )
        
        return normalized.astype(np.float64)
    
    def _get_brain_mask(self, image: np.ndarray) -> np.ndarray:
        """Get brain mask for SSIM calculation."""
        
        if self._brain_mask_estimator is None:
            # Lazy import to avoid circular dependencies
            from .tissue_analysis import BrainMaskEstimator
            
            self._brain_mask_estimator = BrainMaskEstimator(
                method="otsu_morphology",
                min_brain_size=500,
                fill_holes=False,  # Fast mode
                verbose=False
            )
        
        return self._brain_mask_estimator.estimate_mask(image)
    
    def calculate_detailed_metrics(
        self, 
        image: np.ndarray, 
        brain_mask: Optional[np.ndarray] = None,
        reference_image: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate detailed SSIM metrics for comprehensive quality assessment.
        
        Returns:
            Dictionary with multiple SSIM-based quality metrics
        """
        start_time = time.time()
        
        # Get brain mask if needed
        if self.use_brain_mask and brain_mask is None:
            brain_mask = self._get_brain_mask(image)
        
        # Calculate all SSIM variants
        metrics = {}
        
        metrics['cross_slice_ssim'] = self._calculate_cross_slice_ssim(image, brain_mask)
        metrics['local_variance_ssim'] = self._calculate_local_variance_ssim(image, brain_mask)
        
        if reference_image is not None:
            metrics['template_ssim'] = self._calculate_template_ssim(image, reference_image, brain_mask)
        
        # Combined score
        metrics['combined_ssim'] = 0.6 * metrics['cross_slice_ssim'] + 0.4 * metrics['local_variance_ssim']
        
        # Quality assessment based on SSIM scores
        metrics['quality_grade'] = self._assess_quality_grade(metrics['combined_ssim'])
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Detailed SSIM metrics calculated in {elapsed:.3f}s")
            for metric_name, value in metrics.items():
                if metric_name != 'quality_grade':
                    print(f"  {metric_name}: {value:.4f}")
                else:
                    print(f"  {metric_name}: {value}")
        
        return metrics
    
    def _assess_quality_grade(self, ssim_score: float) -> str:
        """Assess quality grade based on SSIM score."""
        
        if ssim_score >= 0.85:
            return "Excellent"
        elif ssim_score >= 0.75:
            return "Good"
        elif ssim_score >= 0.65:
            return "Acceptable"
        elif ssim_score >= 0.50:
            return "Poor"
        else:
            return "Very Poor"


class FastSSIMCalculator(BaseMetricCalculator):
    """
    Fast SSIM calculator optimized for express pipeline.
    
    Uses simplified SSIM calculation with performance optimizations.
    """
    
    def __init__(self, sample_slices: int = 10, verbose: bool = False):
        """
        Initialize fast SSIM calculator.
        
        Args:
            sample_slices: Number of slices to sample for SSIM calculation
            verbose: Print timing information
        """
        super().__init__("fast_ssim")
        self.sample_slices = sample_slices
        self.verbose = verbose
    
    def calculate(self, image: np.ndarray, **kwargs) -> float:
        """
        Calculate fast SSIM-based quality metric.
        
        Uses cross-slice consistency on a sample of slices.
        """
        start_time = time.time()
        
        self._validate_image(image)
        
        if image.shape[2] < 2:
            return 1.0
        
        # Sample slices evenly across volume
        n_slices = image.shape[2]
        sample_indices = np.linspace(0, n_slices - 2, min(self.sample_slices, n_slices - 1), dtype=int)
        
        ssim_scores = []
        
        for z in sample_indices:
            slice_1 = image[:, :, z]
            slice_2 = image[:, :, z + 1]
            
            # Fast normalization
            slice_1_norm = self._fast_normalize(slice_1)
            slice_2_norm = self._fast_normalize(slice_2)
            
            try:
                # Fast SSIM with small window
                ssim_value = ssim(
                    slice_1_norm,
                    slice_2_norm,
                    win_size=5,  # Smaller window for speed
                    gaussian_weights=False,  # Faster uniform weights
                    data_range=1.0
                )
                ssim_scores.append(ssim_value)
                
            except Exception:
                continue
        
        if not ssim_scores:
            return 0.5
        
        result = np.mean(ssim_scores)
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Fast SSIM calculation completed in {elapsed:.3f}s: {result:.4f}")
        
        return float(result)
    
    def _fast_normalize(self, slice_data: np.ndarray) -> np.ndarray:
        """Fast normalization for express pipeline."""
        
        positive_mask = slice_data > 0
        
        if not np.any(positive_mask):
            return np.zeros_like(slice_data, dtype=np.float64)
        
        positive_values = slice_data[positive_mask]
        min_val = np.min(positive_values)
        max_val = np.max(positive_values)
        
        if max_val <= min_val:
            return np.zeros_like(slice_data, dtype=np.float64)
        
        normalized = (slice_data - min_val) / (max_val - min_val)
        normalized = np.clip(normalized, 0, 1)
        
        return normalized.astype(np.float64)