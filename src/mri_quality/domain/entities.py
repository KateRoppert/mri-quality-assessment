"""Domain entities for MRI quality assessment."""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any


@dataclass
class Patient:
    """Patient entity with MRI modalities."""
    
    patient_id: str
    modalities: Dict[str, str]  # modality_name -> file_path
    
    def __post_init__(self):
        if not self.patient_id:
            raise ValueError("Patient ID cannot be empty")
        if not self.modalities:
            raise ValueError("Patient must have at least one modality")


@dataclass
class QualityMetrics:
    """Quality metrics for a specific patient and modality."""
    
    patient_id: str
    modality: str
    metrics: Dict[str, float]
    timestamp: datetime
    
    def __post_init__(self):
        if not self.patient_id:
            raise ValueError("Patient ID cannot be empty")
        if not self.modality:
            raise ValueError("Modality cannot be empty")
        if not self.metrics:
            raise ValueError("Metrics cannot be empty")


@dataclass
class SegmentationQuality:
    """Segmentation quality metrics."""
    
    patient_id: str
    dice_score: float
    iou_score: float
    hausdorff_distance: float
    
    def is_good_quality(self, threshold: float = 0.85) -> bool:
        """Determine if segmentation quality is good based on Dice score."""
        return self.dice_score >= threshold
