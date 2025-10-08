"""Use case for processing patient MRI data."""

from datetime import datetime
from typing import Dict, Any

from ...domain.entities import Patient, QualityMetrics
from ...domain.protocols import ImageLoader, DataRepository
from ...domain.services.quality_assessment import QualityAssessmentService


class ProcessPatientUseCase:
    """Use case for processing a single patient's MRI data."""
    
    def __init__(
        self,
        image_loader: ImageLoader,
        quality_service: QualityAssessmentService,
        data_repository: DataRepository
    ):
        self._image_loader = image_loader
        self._quality_service = quality_service
        self._data_repository = data_repository
    
    def execute(self, patient: Patient) -> Dict[str, QualityMetrics]:
        """
        Process all modalities for a patient.
        
        Args:
            patient: Patient entity with modalities
            
        Returns:
            Dictionary mapping modality names to quality metrics
        """
        results = {}
        
        for modality, file_path in patient.modalities.items():
            try:
                # Load image
                image = self._image_loader.load_image(file_path)
                
                # Calculate quality metrics
                metrics = self._quality_service.assess_quality(image)
                
                # Create quality metrics entity
                quality_metrics = QualityMetrics(
                    patient_id=patient.patient_id,
                    modality=modality,
                    metrics=metrics,
                    timestamp=datetime.now()
                )
                
                # Save metrics
                self._data_repository.save_metrics(quality_metrics)
                
                results[modality] = quality_metrics
                
            except Exception as e:
                print(f"Error processing {patient.patient_id} {modality}: {e}")
                # Could implement error handling strategy here
                
        return results
