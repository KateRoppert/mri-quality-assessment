"""Quality assessment service."""

from typing import List, Dict
import numpy as np

from ..protocols import MetricCalculator


class QualityAssessmentService:
    """Service for assessing image quality using multiple metrics."""
    
    def __init__(self, calculators: List[MetricCalculator]):
        if not calculators:
            raise ValueError("At least one calculator must be provided")
        
        self._calculators = calculators
        self._validate_unique_names()
    
    def _validate_unique_names(self) -> None:
        """Ensure all calculators have unique names."""
        names = [calc.name for calc in self._calculators]
        if len(names) != len(set(names)):
            raise ValueError("All metric calculators must have unique names")
    
    def assess_quality(self, image: np.ndarray) -> Dict[str, float]:
        """
        Assess image quality using all configured calculators.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Dictionary mapping metric names to values
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be numpy array")
        
        results = {}
        for calculator in self._calculators:
            try:
                results[calculator.name] = calculator.calculate(image)
            except Exception as e:
                # Log error and set metric to 0 (could be configurable)
                print(f"Error calculating {calculator.name}: {e}")
                results[calculator.name] = 0.0
        
        return results
    
    @property
    def available_metrics(self) -> List[str]:
        """Get list of available metric names."""
        return [calc.name for calc in self._calculators]
