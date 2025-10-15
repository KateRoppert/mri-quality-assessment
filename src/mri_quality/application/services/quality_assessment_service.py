"""Quality assessment service - main orchestrator for MRI quality evaluation.

This service coordinates all quality metrics and provides a unified interface
for both production pipelines and research analysis.
"""

import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Union
import numpy as np
import nibabel as nib

from mri_quality.domain.config.assessment_config import (
    AssessmentConfig,
    AssessmentMode,
    MetricConfig,
    get_express_config,
    get_refined_config,
)
from mri_quality.domain.models.quality_result import (
    QualityAssessmentResult,
    QualityAssessmentResultCollection,
)

# Import all metric calculators
from mri_quality.domain.metrics.snr_calculator import OptimizedSNRCalculator
from mri_quality.domain.metrics.noise_level_calculator import NoiseLevelCalculator
from mri_quality.domain.metrics.entropy_calculator import EntropyCalculator
from mri_quality.domain.metrics.contrast_index_calculator import ContrastIndexCalculator
from mri_quality.domain.metrics.gradient_sharpness_calculator import GradientSharpnessCalculator
from mri_quality.domain.metrics.intensity_uniformity_calculator import IntensityUniformityCalculator
from mri_quality.domain.metrics.inter_slice_correlation_calculator import InterSliceCorrelationCalculator
from mri_quality.domain.metrics.enhanced_snr_calculator import BrainMaskSNRCalculator, FastBrainSNRCalculator
from mri_quality.domain.metrics.ssim_calculator import SSIMCalculator, FastSSIMCalculator
from mri_quality.domain.metrics.tissue_analysis.tissue_approximator import TissueApproximator


logger = logging.getLogger(__name__)


class QualityAssessmentService:
    """Main service for MRI quality assessment.
    
    This service orchestrates all quality metrics and provides a simple interface
    for evaluating MRI image quality. It supports both fast (express) and detailed
    (refined) assessment modes.
    
    Usage:
        # Express mode for production pipeline
        service = QualityAssessmentService(mode='express')
        result = service.assess(image, modality='T1')
        
        # Refined mode for research
        service = QualityAssessmentService(mode='refined')
        result = service.assess(image, modality='FLAIR')
        
        # Custom configuration
        config = get_research_config()
        service = QualityAssessmentService(config=config)
        result = service.assess(image, modality='T1CE')
    """
    
    def __init__(
        self,
        config: Optional[AssessmentConfig] = None,
        mode: Optional[str] = None,
    ):
        """Initialize quality assessment service.
        
        Args:
            config: Assessment configuration. If None, created from mode.
            mode: Assessment mode ('express' or 'refined'). 
                  Ignored if config is provided.
        """
        # Create config from mode if not provided
        if config is None:
            if mode is None:
                mode = 'express'
            
            if mode == 'express':
                config = get_express_config()
            elif mode == 'refined':
                config = get_refined_config()
            else:
                raise ValueError(f"Invalid mode: {mode}. Use 'express' or 'refined'")
        
        self.config = config
        self._initialize_calculators()
        
        logger.info(f"Initialized QualityAssessmentService with {len(self.config.get_enabled_metrics())} metrics")
    
    def _initialize_calculators(self):
        """Initialize all metric calculators based on configuration."""
        self.calculators = {}
        
        # Mapping from calculator class names to actual classes
        calculator_classes = {
            'SNRCalculator': OptimizedSNRCalculator,
            'OptimizedSNRCalculator': OptimizedSNRCalculator,
            'NoiseLevelCalculator': NoiseLevelCalculator,
            'EntropyCalculator': EntropyCalculator,
            'ContrastIndexCalculator': ContrastIndexCalculator,
            'GradientSharpnessCalculator': GradientSharpnessCalculator,
            'IntensityUniformityCalculator': IntensityUniformityCalculator,
            'InterSliceCorrelationCalculator': InterSliceCorrelationCalculator,
            'BrainMaskSNRCalculator': BrainMaskSNRCalculator,
            'FastBrainSNRCalculator': FastBrainSNRCalculator,
            'SSIMCalculator': SSIMCalculator,
            'FastSSIMCalculator': FastSSIMCalculator,
            'TissueApproximator': TissueApproximator,
        }
        
        # Create calculator instances for enabled metrics
        for metric_config in self.config.get_enabled_metrics():
            calc_class_name = metric_config.calculator_class
            
            if calc_class_name not in calculator_classes:
                logger.warning(f"Unknown calculator class: {calc_class_name}")
                continue
            
            calc_class = calculator_classes[calc_class_name]
            
            try:
                # Create calculator instance with parameters
                calculator = calc_class(**metric_config.parameters)
                self.calculators[metric_config.name] = {
                    'calculator': calculator,
                    'config': metric_config,
                }
                logger.debug(f"Initialized calculator: {metric_config.name}")
            except Exception as e:
                logger.error(f"Failed to initialize {calc_class_name}: {e}")
                if logger.level <= logging.DEBUG:
                    import traceback
                    traceback.print_exc()
    
    def assess(
        self,
        image: Union[np.ndarray, nib.Nifti1Image, Path, str],
        modality: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QualityAssessmentResult:
        """Assess quality of an MRI image.
        
        Args:
            image: MRI image as numpy array, nibabel image, or file path
            modality: MRI modality (T1, T2, FLAIR, T1CE)
            metadata: Optional metadata to include in result
            
        Returns:
            QualityAssessmentResult with all computed metrics
            
        Raises:
            ValueError: If modality is not supported
        """
        start_time = time.time()
        
        # Validate modality
        modality = modality.upper()
        if not self.config.validate_modality(modality):
            raise ValueError(f"Unsupported modality: {modality}")
        
        # Load image if needed
        image_array = self._load_image(image)
        
        # Pre-compute brain mask for refined mode (optimization)
        brain_mask = None
        if self.config.mode == AssessmentMode.REFINED:
            brain_mask = self._compute_brain_mask_once(image_array)
        
        # Collect metrics
        metrics = {}
        warnings = []
        
        logger.info(f"Starting quality assessment for {modality} image (shape: {image_array.shape})")
        
        # Compute each enabled metric
        for metric_name, calc_info in self.calculators.items():
            calculator = calc_info['calculator']
            metric_config = calc_info['config']
            
            try:
                metric_start = time.time()
                
                # Call calculator with brain mask if available
                metric_value = self._compute_metric(
                    calculator,
                    metric_config,
                    image_array,
                    modality,
                    brain_mask
                )
                
                metric_time = time.time() - metric_start
                
                if metric_value is not None:
                    metrics[metric_name] = metric_value
                    logger.debug(f"Computed {metric_name}: {metric_value:.4f} ({metric_time:.3f}s)")
                else:
                    warnings.append(f"Metric {metric_name} returned None")
                    logger.warning(f"Metric {metric_name} returned None")
                
            except Exception as e:
                warnings.append(f"Failed to compute {metric_name}: {str(e)}")
                logger.error(f"Error computing {metric_name}: {e}", exc_info=True)
        
        execution_time = time.time() - start_time
        
        # Create result
        result = QualityAssessmentResult(
            modality=modality,
            mode=self.config.mode.value,
            metrics=metrics,
            execution_time=execution_time,
            image_shape=image_array.shape,
            warnings=warnings,
            metadata=metadata or {},
        )
        
        # Check if we met performance target
        if execution_time > self.config.target_time_seconds:
            warning_msg = (
                f"Assessment took {execution_time:.2f}s, "
                f"exceeding target of {self.config.target_time_seconds}s"
            )
            result.warnings.append(warning_msg)
            logger.warning(warning_msg)
        
        logger.info(
            f"Assessment complete: {len(metrics)} metrics computed in {execution_time:.3f}s"
        )
        
        return result
    
    def _load_image(
        self,
        image: Union[np.ndarray, nib.Nifti1Image, Path, str]
    ) -> np.ndarray:
        """Load image from various formats.
        
        Args:
            image: Image in various formats
            
        Returns:
            Image as numpy array
        """
        if isinstance(image, np.ndarray):
            return image
        
        elif isinstance(image, nib.Nifti1Image):
            return image.get_fdata()
        
        elif isinstance(image, (Path, str)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            
            img = nib.load(str(path))
            return img.get_fdata()
        
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
    
    def _compute_brain_mask_once(self, image: np.ndarray) -> np.ndarray:
        """Compute brain mask once for refined mode to avoid redundant computation.
        
        Args:
            image: Image array
            
        Returns:
            Brain mask array
        """
        try:
            from mri_quality.domain.metrics.tissue_analysis import BrainMaskEstimator
            
            estimator = BrainMaskEstimator(
                method="otsu_morphology",
                min_brain_size=500,
                fill_holes=False,
                verbose=False
            )
            
            brain_mask = estimator.estimate_mask(image)
            logger.debug(f"Pre-computed brain mask with {np.sum(brain_mask > 0)} voxels")
            
            return brain_mask
            
        except Exception as e:
            logger.warning(f"Failed to pre-compute brain mask: {e}")
            return None
    
    def _compute_metric(
        self,
        calculator,
        metric_config: MetricConfig,
        image: np.ndarray,
        modality: str,
        brain_mask: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """Compute a single metric.
        
        Args:
            calculator: Calculator instance
            metric_config: Metric configuration
            image: Image array
            modality: MRI modality
            
        Returns:
            Metric value or None if computation failed
        """
        # Handle different calculator interfaces
        calc_class_name = metric_config.calculator_class
        
        # Determine which calculators support brain_mask parameter
        calculators_with_brain_mask = {
            'BrainMaskSNRCalculator',
            'FastBrainSNRCalculator',
            'SSIMCalculator',
            'FastSSIMCalculator',
            'TissueApproximator',
        }
        
        # Pass brain_mask only to calculators that support it
        kwargs = {}
        if brain_mask is not None and calc_class_name in calculators_with_brain_mask:
            kwargs['brain_mask'] = brain_mask
        
        # Most calculators have a simple calculate() method
        if hasattr(calculator, 'calculate'):
            result = calculator.calculate(image, **kwargs)
            
            # Handle different return types
            if isinstance(result, dict):
                # Some calculators return dict with multiple values
                # For now, take the primary value
                # TODO: In future, we might want to store multiple values
                if 'value' in result:
                    return result['value']
                elif len(result) == 1:
                    return list(result.values())[0]
                else:
                    # Return the first numeric value
                    for v in result.values():
                        if isinstance(v, (int, float)):
                            return float(v)
            
            elif isinstance(result, (int, float)):
                return float(result)
            
            else:
                logger.warning(f"Unexpected result type from {calc_class_name}: {type(result)}")
                return None
        
        # TissueApproximator has different interface
        elif calc_class_name == 'TissueApproximator':
            result = calculator.approximate(image, modality=modality, **kwargs)
            
            if result is not None and 'tissue_means' in result:
                # For now, return average tissue separation as metric
                means = result['tissue_means']
                if len(means) >= 2:
                    # Return coefficient of variation of tissue means
                    tissue_cv = np.std(means) / (np.mean(means) + 1e-8)
                    return float(tissue_cv)
            
            return None
        
        else:
            logger.warning(f"Unknown calculator interface for {calc_class_name}")
            return None
    
    def assess_batch(
        self,
        images: list,
        modalities: list,
        metadata_list: Optional[list] = None,
    ) -> QualityAssessmentResultCollection:
        """Assess quality for multiple images.
        
        Useful for research analysis on datasets.
        
        Args:
            images: List of images (arrays, nibabel images, or paths)
            modalities: List of modalities for each image
            metadata_list: Optional list of metadata dicts
            
        Returns:
            QualityAssessmentResultCollection with all results
        """
        if len(images) != len(modalities):
            raise ValueError("Number of images must match number of modalities")
        
        if metadata_list is None:
            metadata_list = [None] * len(images)
        elif len(metadata_list) != len(images):
            raise ValueError("Number of metadata entries must match number of images")
        
        collection = QualityAssessmentResultCollection()
        
        logger.info(f"Starting batch assessment of {len(images)} images")
        
        for i, (image, modality, metadata) in enumerate(zip(images, modalities, metadata_list)):
            logger.info(f"Assessing image {i+1}/{len(images)}: {modality}")
            
            try:
                result = self.assess(image, modality, metadata)
                collection.add(result)
            except Exception as e:
                logger.error(f"Failed to assess image {i+1}: {e}", exc_info=True)
                # Continue with next image
        
        logger.info(f"Batch assessment complete: {len(collection)} successful")
        
        return collection
    
    def get_config(self) -> AssessmentConfig:
        """Get current configuration.
        
        Returns:
            Current AssessmentConfig
        """
        return self.config
    
    def summary(self) -> str:
        """Get service summary.
        
        Returns:
            Formatted summary string
        """
        lines = [
            f"Quality Assessment Service",
            f"=" * 50,
            f"Mode: {self.config.mode.value}",
            f"Active calculators: {len(self.calculators)}",
            f"Target time: {self.config.target_time_seconds}s",
            f"",
            f"Enabled metrics:",
        ]
        
        for metric_name in self.calculators.keys():
            lines.append(f"  - {metric_name}")
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"QualityAssessmentService(mode={self.config.mode.value}, "
                f"n_metrics={len(self.calculators)})")


# ========== Convenience Functions ==========

def assess_quality(
    image: Union[np.ndarray, nib.Nifti1Image, Path, str],
    modality: str,
    mode: str = 'express',
    **kwargs
) -> QualityAssessmentResult:
    """Convenience function for quick quality assessment.
    
    Args:
        image: MRI image (array, nibabel image, or path)
        modality: MRI modality (T1, T2, FLAIR, T1CE)
        mode: Assessment mode ('express' or 'refined')
        **kwargs: Additional arguments passed to service
        
    Returns:
        QualityAssessmentResult
        
    Example:
        >>> result = assess_quality('t1.nii.gz', modality='T1', mode='express')
        >>> print(result.summary())
    """
    service = QualityAssessmentService(mode=mode)
    return service.assess(image, modality, **kwargs)


def assess_quality_batch(
    images: list,
    modalities: list,
    mode: str = 'express',
    **kwargs
) -> QualityAssessmentResultCollection:
    """Convenience function for batch quality assessment.
    
    Args:
        images: List of MRI images
        modalities: List of modalities for each image
        mode: Assessment mode ('express' or 'refined')
        **kwargs: Additional arguments
        
    Returns:
        QualityAssessmentResultCollection
        
    Example:
        >>> images = ['t1.nii.gz', 't2.nii.gz']
        >>> modalities = ['T1', 'T2']
        >>> collection = assess_quality_batch(images, modalities, mode='refined')
        >>> collection.to_csv('results.csv')
    """
    service = QualityAssessmentService(mode=mode)
    return service.assess_batch(images, modalities, **kwargs)