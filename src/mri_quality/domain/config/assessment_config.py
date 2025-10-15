"""Configuration for quality assessment modes and metrics.

This module defines the configuration for express and refined assessment modes,
including which metrics to compute and their parameters.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Any, Optional
from enum import Enum


class AssessmentMode(Enum):
    """Assessment modes with different speed/accuracy trade-offs."""
    EXPRESS = "express"  # Fast assessment < 2s
    REFINED = "refined"  # Detailed assessment < 5s


class MetricCategory(Enum):
    """Categories of quality metrics."""
    SIGNAL_QUALITY = "signal_quality"      # SNR, CNR, noise
    IMAGE_STRUCTURE = "image_structure"    # Sharpness, uniformity, entropy
    SPATIAL_CONSISTENCY = "spatial"        # Inter-slice correlation
    ADVANCED = "advanced"                   # SSIM, tissue analysis


@dataclass
class MetricConfig:
    """Configuration for a single metric.
    
    Attributes:
        name: Unique metric name
        calculator_class: Name of calculator class (e.g., 'SNRCalculator')
        category: Metric category
        mode: Which mode includes this metric
        enabled: Whether metric is active
        parameters: Dictionary of parameters for the calculator
        weight: Weight for future aggregation (Stage 4)
    """
    name: str
    calculator_class: str
    category: MetricCategory
    mode: AssessmentMode
    enabled: bool = True
    parameters: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    
    def get_parameter(self, key: str, default: Any = None) -> Any:
        """Get a parameter value with default fallback."""
        return self.parameters.get(key, default)


@dataclass
class AssessmentConfig:
    """Complete configuration for quality assessment.
    
    This configuration defines:
    - Which metrics to compute in each mode
    - Parameters for each metric
    - Modality-specific settings
    - Performance targets
    """
    
    mode: AssessmentMode
    modalities: Set[str] = field(default_factory=lambda: {'T1', 'T2', 'FLAIR', 'T1CE'})
    metrics: List[MetricConfig] = field(default_factory=list)
    
    # Performance targets
    target_time_seconds: float = 2.0  # Will be set based on mode
    enable_parallel: bool = False      # Future optimization
    enable_gpu: bool = False           # Future optimization
    
    # Output settings
    save_intermediate_results: bool = False  # For debugging/research
    verbose: bool = False
    
    def __post_init__(self):
        """Initialize metrics if not provided and set performance targets."""
        if not self.metrics:
            self.metrics = self._get_default_metrics()
        
        # Set performance targets based on mode
        if self.mode == AssessmentMode.EXPRESS:
            self.target_time_seconds = 2.0
        elif self.mode == AssessmentMode.REFINED:
            self.target_time_seconds = 5.0
    
    def _get_default_metrics(self) -> List[MetricConfig]:
        """Get default metrics configuration based on mode."""
        if self.mode == AssessmentMode.EXPRESS:
            return self._get_express_metrics()
        elif self.mode == AssessmentMode.REFINED:
            return self._get_refined_metrics()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _get_express_metrics(self) -> List[MetricConfig]:
        """Get express mode metrics (fast, < 2s total)."""
        return [
            # Basic SNR - fast signal quality
            MetricConfig(
                name="snr_basic",
                calculator_class="OptimizedSNRCalculator",
                category=MetricCategory.SIGNAL_QUALITY,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=1.5  # Important metric
            ),
            
            # Noise level estimation
            MetricConfig(
                name="noise_level",
                calculator_class="NoiseLevelCalculator",
                category=MetricCategory.SIGNAL_QUALITY,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=1.0
            ),
            
            # Entropy - information content
            MetricConfig(
                name="entropy",
                calculator_class="EntropyCalculator",
                category=MetricCategory.IMAGE_STRUCTURE,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=0.8
            ),
            
            # Contrast index
            MetricConfig(
                name="contrast_index",
                calculator_class="ContrastIndexCalculator",
                category=MetricCategory.IMAGE_STRUCTURE,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=1.0
            ),
            
            # Gradient-based sharpness
            MetricConfig(
                name="gradient_sharpness",
                calculator_class="GradientSharpnessCalculator",
                category=MetricCategory.IMAGE_STRUCTURE,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=1.2
            ),
            
            # Intensity uniformity
            MetricConfig(
                name="intensity_uniformity",
                calculator_class="IntensityUniformityCalculator",
                category=MetricCategory.IMAGE_STRUCTURE,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=0.9
            ),
            
            # Inter-slice correlation
            MetricConfig(
                name="inter_slice_correlation",
                calculator_class="InterSliceCorrelationCalculator",
                category=MetricCategory.SPATIAL_CONSISTENCY,
                mode=AssessmentMode.EXPRESS,
                parameters={},
                weight=1.1
            ),
        ]
    
    def _get_refined_metrics(self) -> List[MetricConfig]:
        """Get refined mode metrics (detailed, < 5s total).
        
        Includes all express metrics plus advanced ones.
        """
        # Start with all express metrics
        metrics = self._get_express_metrics()
        
        # Add refined-only metrics
        refined_metrics = [
            # Enhanced SNR - Fast version (enabled by default for production)
            MetricConfig(
                name="snr_enhanced_fast",
                calculator_class="FastBrainSNRCalculator",
                category=MetricCategory.SIGNAL_QUALITY,
                mode=AssessmentMode.REFINED,
                parameters={
                    'verbose': False,
                },
                weight=1.5,
                enabled=True  # Fast version enabled by default
            ),
            
            # Enhanced SNR - Detailed version (disabled, for research)
            MetricConfig(
                name="snr_enhanced_detailed",
                calculator_class="BrainMaskSNRCalculator",
                category=MetricCategory.SIGNAL_QUALITY,
                mode=AssessmentMode.REFINED,
                parameters={
                    'noise_region_method': 'background_expansion',
                    'signal_region_method': 'brain_core',
                    'verbose': False,
                },
                weight=1.8,
                enabled=False  # More accurate but slower - enable for detailed analysis
            ),
            
            # SSIM - structural similarity (fast version for performance)
            MetricConfig(
                name="ssim_cross_slice",
                calculator_class="FastSSIMCalculator",
                category=MetricCategory.ADVANCED,
                mode=AssessmentMode.REFINED,
                parameters={
                    'sample_slices': 10,
                    'verbose': False,
                },
                weight=1.5
            ),
            
            # Optional: Full SSIM with local variance method (slower, more detailed)
            # Disabled by default - enable for research/detailed analysis
            MetricConfig(
                name="ssim_local_variance",
                calculator_class="SSIMCalculator",  # Full version, not Fast
                category=MetricCategory.ADVANCED,
                mode=AssessmentMode.REFINED,
                parameters={
                    'method': 'local_variance',
                    'use_brain_mask': True,
                    'verbose': False,
                },
                weight=1.4,
                enabled=False  # Disabled - can be enabled for detailed analysis
            ),
            
            # Tissue approximation (optional, slow on some data)
            MetricConfig(
                name="tissue_analysis",
                calculator_class="TissueApproximator",
                category=MetricCategory.ADVANCED,
                mode=AssessmentMode.REFINED,
                parameters={
                    'n_tissues': 3,  # CSF, GM, WM
                },
                weight=1.0,
                enabled=False  # Optional, can be slow
            ),
        ]
        
        metrics.extend(refined_metrics)
        return metrics
    
    def get_enabled_metrics(self) -> List[MetricConfig]:
        """Get list of enabled metrics for this configuration.
        
        Returns:
            List of enabled MetricConfig objects
        """
        return [m for m in self.metrics if m.enabled]
    
    def get_metric_by_name(self, name: str) -> Optional[MetricConfig]:
        """Get metric configuration by name.
        
        Args:
            name: Metric name to find
            
        Returns:
            MetricConfig if found, None otherwise
        """
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None
    
    def enable_metric(self, name: str):
        """Enable a metric by name.
        
        Args:
            name: Metric name to enable
        """
        metric = self.get_metric_by_name(name)
        if metric:
            metric.enabled = True
        else:
            raise ValueError(f"Metric not found: {name}")
    
    def disable_metric(self, name: str):
        """Disable a metric by name.
        
        Args:
            name: Metric name to disable
        """
        metric = self.get_metric_by_name(name)
        if metric:
            metric.enabled = False
        else:
            raise ValueError(f"Metric not found: {name}")
    
    def get_metrics_by_category(self, category: MetricCategory) -> List[MetricConfig]:
        """Get all metrics in a specific category.
        
        Args:
            category: Category to filter by
            
        Returns:
            List of metrics in that category
        """
        return [m for m in self.metrics if m.category == category]
    
    def validate_modality(self, modality: str) -> bool:
        """Check if modality is supported.
        
        Args:
            modality: Modality to check (T1, T2, FLAIR, T1CE)
            
        Returns:
            True if supported, False otherwise
        """
        return modality.upper() in self.modalities
    
    def summary(self) -> str:
        """Generate configuration summary.
        
        Returns:
            Formatted summary string
        """
        enabled = self.get_enabled_metrics()
        
        lines = [
            f"Quality Assessment Configuration",
            f"=" * 50,
            f"Mode: {self.mode.value}",
            f"Target time: {self.target_time_seconds}s",
            f"Supported modalities: {', '.join(sorted(self.modalities))}",
            f"",
            f"Enabled metrics: {len(enabled)}/{len(self.metrics)}",
        ]
        
        # Group by category
        for category in MetricCategory:
            cat_metrics = [m for m in enabled if m.category == category]
            if cat_metrics:
                lines.append(f"")
                lines.append(f"{category.value}:")
                for metric in cat_metrics:
                    lines.append(f"  - {metric.name} (weight: {metric.weight})")
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        """String representation."""
        n_enabled = len(self.get_enabled_metrics())
        return (f"AssessmentConfig(mode={self.mode.value}, "
                f"n_metrics={n_enabled}, target_time={self.target_time_seconds}s)")


# ========== Predefined Configurations ==========

def get_express_config(**kwargs) -> AssessmentConfig:
    """Get express mode configuration (< 2s).
    
    Args:
        **kwargs: Additional config parameters
        
    Returns:
        Express mode configuration
    """
    config = AssessmentConfig(
        mode=AssessmentMode.EXPRESS,
        **kwargs
    )
    return config


def get_refined_config(**kwargs) -> AssessmentConfig:
    """Get refined mode configuration (< 5s).
    
    Args:
        **kwargs: Additional config parameters
        
    Returns:
        Refined mode configuration
    """
    config = AssessmentConfig(
        mode=AssessmentMode.REFINED,
        **kwargs
    )
    return config


def get_research_config(**kwargs) -> AssessmentConfig:
    """Get configuration optimized for research (all metrics enabled).
    
    Args:
        **kwargs: Additional config parameters
        
    Returns:
        Research configuration with all metrics enabled
    """
    config = AssessmentConfig(
        mode=AssessmentMode.REFINED,
        save_intermediate_results=True,
        verbose=True,
        **kwargs
    )
    
    # Enable all metrics including optional ones
    for metric in config.metrics:
        metric.enabled = True
    
    return config


def get_minimal_config(**kwargs) -> AssessmentConfig:
    """Get minimal configuration (fastest, essential metrics only).
    
    Useful for quick checks or when time is critical.
    
    Args:
        **kwargs: Additional config parameters
        
    Returns:
        Minimal configuration
    """
    config = AssessmentConfig(
        mode=AssessmentMode.EXPRESS,
        **kwargs
    )
    
    # Keep only most essential metrics
    essential = {'snr_basic', 'gradient_sharpness', 'inter_slice_correlation'}
    for metric in config.metrics:
        metric.enabled = metric.name in essential
    
    return config


# ========== Modality-Specific Adjustments ==========

def adjust_config_for_modality(config: AssessmentConfig, modality: str) -> AssessmentConfig:
    """Adjust configuration parameters based on MRI modality.
    
    Different modalities may benefit from different parameter settings
    or metric weights.
    
    Args:
        config: Base configuration
        modality: MRI modality (T1, T2, FLAIR, T1CE)
        
    Returns:
        Adjusted configuration
    """
    modality = modality.upper()
    
    if not config.validate_modality(modality):
        raise ValueError(f"Unsupported modality: {modality}")
    
    # Future: Add modality-specific adjustments here
    # For example, FLAIR might need different thresholds
    # T1CE might benefit from enhanced SNR more than others
    
    # For now, return as-is
    # This is a placeholder for Stage 4 optimizations
    
    return config