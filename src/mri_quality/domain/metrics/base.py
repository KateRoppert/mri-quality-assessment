"""Base classes for metric calculators."""

from abc import ABC, abstractmethod
import numpy as np


class BaseMetricCalculator(ABC):
    """Abstract base class for metric calculators."""
    
    def __init__(self, name: str):
        self._name = name
    
    @property
    def name(self) -> str:
        return self._name
    
    @abstractmethod
    def calculate(self, image: np.ndarray) -> float:
        """Calculate metric value for given image."""
        pass
    
    def _validate_image(self, image: np.ndarray) -> None:
        """Validate input image."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be numpy array")
        if image.size == 0:
            raise ValueError("Image cannot be empty")
        if len(image.shape) not in [2, 3]:
            raise ValueError("Image must be 2D or 3D")
