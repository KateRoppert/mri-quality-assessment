#!/usr/bin/env python
"""Test script for running quality metrics on a single BraTS sample."""

import sys
from pathlib import Path
import numpy as np
import time

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mri_quality.domain.entities import Patient
from mri_quality.domain.metrics.snr_calculator import GlobalSNRCalculator
from mri_quality.domain.metrics.entropy_calculator import EntropyCalculator
from mri_quality.domain.services.quality_assessment import QualityAssessmentService
from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader
from mri_quality.application.use_cases.process_patient import ProcessPatientUseCase


class MockRepository:
    """Mock repository for testing."""
    
    def __init__(self):
        self.saved_metrics = {}
    
    def save_metrics(self, metrics):
        key = f"{metrics.patient_id}_{metrics.modality}"
        self.saved_metrics[key] = metrics
        print(f"✅ Saved metrics for {key}")
    
    def load_metrics(self, patient_id, modality):
        pass
    
    def get_all_patients(self):
        pass


def find_sample_patient(brats_path: Path) -> str:
    """Find the first available patient in BraTS dataset."""
    if not brats_path.exists():
        raise FileNotFoundError(f"BraTS path not found: {brats_path}")
    
    # Look for patient directories
    patient_dirs = [d for d in brats_path.iterdir() if d.is_dir() and d.name.startswith("BraTS")]
    
    if not patient_dirs:
        raise FileNotFoundError("No BraTS patient directories found")
    
    return patient_dirs[0].name


def create_patient_entity(patient_id: str, brats_path: Path) -> Patient:
    """Create Patient entity with modality file paths."""
    patient_dir = brats_path / patient_id
    
    modalities = {}
    for modality in ["t1", "t1ce", "t2", "flair"]:
        file_path = patient_dir / f"{patient_id}_{modality}.nii.gz"
        if file_path.exists():
            modalities[modality] = str(file_path)
        else:
            print(f"⚠️  Warning: {modality} file not found for {patient_id}")
    
    if not modalities:
        raise FileNotFoundError(f"No modality files found for {patient_id}")
    
    return Patient(patient_id=patient_id, modalities=modalities)


def test_single_image(file_path: str):
    """Test quality metrics on a single image."""
    print(f"\n🔍 Testing single image: {file_path}")
    
    # Load image
    loader = NiftiImageLoader()
    start_time = time.time()
    image = loader.load_image(file_path)
    load_time = time.time() - start_time
    
    print(f"📊 Image shape: {image.shape}")
    print(f"📊 Image dtype: {image.dtype}")
    print(f"📊 Value range: [{image.min():.2f}, {image.max():.2f}]")
    print(f"⏱️  Load time: {load_time:.3f}s")
    
    # Test individual calculators
    calculators = [
        GlobalSNRCalculator(),
        EntropyCalculator()
    ]
    
    print("\n📈 Individual Metrics:")
    total_calc_time = 0
    
    for calc in calculators:
        start_time = time.time()
        try:
            value = calc.calculate(image)
            calc_time = time.time() - start_time
            total_calc_time += calc_time
            print(f"  {calc.name}: {value:.4f} (time: {calc_time:.3f}s)")
        except Exception as e:
            print(f"  {calc.name}: ERROR - {e}")
    
    print(f"\n⏱️  Total calculation time: {total_calc_time:.3f}s")
    
    # Test service
    print("\n🔧 Testing QualityAssessmentService:")
    service = QualityAssessmentService(calculators)
    
    start_time = time.time()
    metrics = service.assess_quality(image)
    service_time = time.time() - start_time
    
    print(f"  Service metrics: {metrics}")
    print(f"  Service time: {service_time:.3f}s")
    
    return metrics


def test_full_patient(patient: Patient):
    """Test full patient processing pipeline."""
    print(f"\n👤 Testing patient: {patient.patient_id}")
    print(f"📁 Modalities: {list(patient.modalities.keys())}")
    
    # Setup components
    image_loader = NiftiImageLoader()
    calculators = [
        GlobalSNRCalculator(),
        EntropyCalculator()
    ]
    quality_service = QualityAssessmentService(calculators)
    repository = MockRepository()
    
    # Create use case
    use_case = ProcessPatientUseCase(
        image_loader=image_loader,
        quality_service=quality_service,
        data_repository=repository
    )
    
    # Execute
    start_time = time.time()
    results = use_case.execute(patient)
    total_time = time.time() - start_time
    
    print(f"\n📊 Results:")
    for modality, quality_metrics in results.items():
        print(f"  {modality}:")
        for metric_name, value in quality_metrics.metrics.items():
            print(f"    {metric_name}: {value:.4f}")
    
    print(f"\n⏱️  Total processing time: {total_time:.3f}s")
    print(f"📈 Average time per modality: {total_time/len(results):.3f}s")
    
    return results


def main():
    """Main test function."""
    print("🚀 Testing MRI Quality Assessment on BraTS Sample")
    print("=" * 60)
    
    # Configuration
    brats_path = Path("data/raw/BraTS2021")
    
    try:
        # Find sample patient
        patient_id = find_sample_patient(brats_path)
        print(f"📂 Found sample patient: {patient_id}")
        
        # Create patient entity
        patient = create_patient_entity(patient_id, brats_path)
        
        # Test single image first (T1CE if available, otherwise first available)
        test_modality = "t1ce" if "t1ce" in patient.modalities else list(patient.modalities.keys())[0]
        test_single_image(patient.modalities[test_modality])
        
        # Test full patient processing
        test_full_patient(patient)
        
        print("\n✅ All tests completed successfully!")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Please ensure BraTS data is available at: data/raw/BraTS2021/")
        print("   Expected structure:")
        print("   data/raw/BraTS2021/")
        print("   ├── BraTS2021_00001/")
        print("   │   ├── BraTS2021_00001_t1.nii.gz")
        print("   │   ├── BraTS2021_00001_t1ce.nii.gz")
        print("   │   ├── BraTS2021_00001_t2.nii.gz")
        print("   │   └── BraTS2021_00001_flair.nii.gz")
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()