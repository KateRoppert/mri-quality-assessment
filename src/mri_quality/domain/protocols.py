"""Protocols (interfaces) for MRI quality assessment."""

from typing import Protocol, Dict, Any
import numpy as np

from .entities import QualityMetrics, Patient


class ImageLoader(Protocol):
    """Protocol for loading medical images."""
    
    def load_image(self, file_path: str) -> np.ndarray:
        """Load image from file path."""
        ...


class MetricCalculator(Protocol):
    """Protocol for calculating quality metrics."""
    
    def calculate(self, image: np.ndarray) -> float:
        """Calculate metric value for given image."""
        ...
    
    @property
    def name(self) -> str:
        """Get metric name."""
        ...


class DataRepository(Protocol):
    """Protocol for data persistence."""
    
    def save_metrics(self, metrics: QualityMetrics) -> None:
        """Save quality metrics."""
        ...
    
    def load_metrics(self, patient_id: str, modality: str) -> QualityMetrics:
        """Load quality metrics for patient and modality."""
        ...
    
    def get_all_patients(self) -> list[Patient]:
        """Get all patients."""
        ...
