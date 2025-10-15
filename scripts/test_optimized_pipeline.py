#!/usr/bin/env python
"""Test the optimized pipeline performance with all implemented calculators."""

import sys
from pathlib import Path
import numpy as np
import time
from typing import Dict, Any, List

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")

from mri_quality.domain.entities import Patient
from mri_quality.domain.services.quality_assessment import QualityAssessmentService
from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader
from mri_quality.application.use_cases.process_patient import ProcessPatientUseCase


def import_all_calculators():
    """Import all available calculator classes."""
    calculators = {}
    
    try:
        from mri_quality.domain.metrics.snr_calculator import OptimizedSNRCalculator, GlobalSNRCalculator
        calculators['OptimizedSNR'] = OptimizedSNRCalculator
        calculators['GlobalSNR'] = GlobalSNRCalculator
        print("✅ SNR calculators imported")
    except ImportError as e:
        print(f"❌ Could not import SNR calculators: {e}")
    
    try:
        from mri_quality.domain.metrics.entropy_calculator import EntropyCalculator
        calculators['Entropy'] = EntropyCalculator
        print("✅ Entropy calculator imported")
    except ImportError as e:
        print(f"❌ Could not import entropy calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.gradient_sharpness_calculator import GradientSharpnessCalculator
        calculators['GradientSharpness'] = GradientSharpnessCalculator
        print("✅ Gradient Sharpness calculator imported")
    except ImportError as e:
        print(f"❌ Could not import gradient sharpness calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.intensity_uniformity_calculator import IntensityUniformityCalculator
        calculators['IntensityUniformity'] = IntensityUniformityCalculator
        print("✅ Intensity Uniformity calculator imported")
    except ImportError as e:
        print(f"❌ Could not import intensity uniformity calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.inter_slice_correlation_calculator import InterSliceCorrelationCalculator
        calculators['InterSliceCorrelation'] = InterSliceCorrelationCalculator
        print("✅ Inter-slice Correlation calculator imported")
    except ImportError as e:
        print(f"❌ Could not import inter-slice correlation calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.noise_level_calculator import NoiseLevelCalculator
        calculators['NoiseLevel'] = NoiseLevelCalculator
        print("✅ Noise Level calculator imported")
    except ImportError as e:
        print(f"❌ Could not import noise level calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.contrast_index_calculator import ContrastIndexCalculator
        calculators['ContrastIndex'] = ContrastIndexCalculator
        print("✅ Contrast Index calculator imported")
    except ImportError as e:
        print(f"❌ Could not import contrast index calculator: {e}")
    
    return calculators


class MockRepository:
    """Mock repository for testing."""
    
    def __init__(self):
        self.saved_metrics = {}
    
    def save_metrics(self, metrics):
        key = f"{metrics.patient_id}_{metrics.modality}"
        self.saved_metrics[key] = metrics
    
    def load_metrics(self, patient_id, modality):
        pass
    
    def get_all_patients(self):
        pass


def compare_snr_calculators(image_path: str, available_calculators: Dict):
    """Compare SNR calculators performance."""
    print(f"\n🔬 SNR Calculators Comparison on: {Path(image_path).name}")
    print("-" * 60)
    
    if 'OptimizedSNR' not in available_calculators and 'GlobalSNR' not in available_calculators:
        print("❌ No SNR calculators available for comparison")
        return
    
    # Load image
    loader = NiftiImageLoader()
    image = loader.load_image(image_path)
    
    # Test available SNR calculators
    snr_calculators = []
    if 'OptimizedSNR' in available_calculators:
        snr_calculators.append(("Optimized SNR", available_calculators['OptimizedSNR']()))
    if 'GlobalSNR' in available_calculators:
        snr_calculators.append(("Global SNR", available_calculators['GlobalSNR']()))
    
    results = {}
    
    for name, calculator in snr_calculators:
        # Warm-up
        calculator.calculate(image)
        
        # Benchmark
        times = []
        snr_values = []
        
        for i in range(5):
            start_time = time.time()
            snr_value = calculator.calculate(image)
            end_time = time.time()
            
            times.append(end_time - start_time)
            snr_values.append(snr_value)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        avg_snr = np.mean(snr_values)
        std_snr = np.std(snr_values)
        
        results[name] = {
            'time': avg_time,
            'time_std': std_time,
            'snr': avg_snr,
            'snr_std': std_snr
        }
        
        print(f"  {name:<15} {avg_time:.3f}±{std_time:.3f}s  SNR: {avg_snr:.4f}±{std_snr:.4f}")
    
    # Calculate improvement if both available
    if len(results) == 2:
        calc_names = list(results.keys())
        calc1, calc2 = results[calc_names[0]], results[calc_names[1]]
        
        speedup = calc2['time'] / calc1['time'] if calc1['time'] != 0 else 1
        snr_diff = abs(calc1['snr'] - calc2['snr'])
        snr_rel_diff = snr_diff / max(calc1['snr'], calc2['snr']) * 100
        
        print(f"\n📊 Comparison:")
        print(f"  ⚡ Speed ratio: {speedup:.1f}x")
        print(f"  🎯 SNR difference: {snr_diff:.4f} ({snr_rel_diff:.2f}%)")


def test_express_pipeline_configurations():
    """Test different express pipeline configurations."""
    print(f"\n🚀 Express Pipeline Configuration Testing")
    print("=" * 70)
    
    # Find BraTS data
    brats_path = Path("data/raw/BraTS2021")
    if not brats_path.exists():
        print("❌ No BraTS data found. Run generate_mock_data.py first.")
        return
    
    # Find patient
    patient_dirs = [d for d in brats_path.iterdir() 
                   if d.is_dir() and d.name.startswith("BraTS")]
    
    if not patient_dirs:
        print("❌ No patient directories found.")
        return
    
    patient_id = patient_dirs[0].name
    patient_dir = patient_dirs[0]
    
    # Create patient entity
    modalities = {}
    for modality in ["t1", "t1ce", "t2", "flair"]:
        file_path = patient_dir / f"{patient_id}_{modality}.nii.gz"
        if file_path.exists():
            modalities[modality] = str(file_path)
    
    patient = Patient(patient_id=patient_id, modalities=modalities)
    print(f"👤 Testing patient: {patient_id}")
    print(f"🔍 Modalities: {list(modalities.keys())}")
    
    # Import calculators
    available_calculators = import_all_calculators()
    
    if not available_calculators:
        print("❌ No calculators available for testing")
        return
    
    # Define test configurations
    configurations = []
    
    # Express configuration (fastest metrics only)
    express_calcs = []
    if 'OptimizedSNR' in available_calculators:
        express_calcs.append(available_calculators['OptimizedSNR']())
    if 'Entropy' in available_calculators:
        express_calcs.append(available_calculators['Entropy']())
    if express_calcs:
        configurations.append(("Express (SNR + Entropy)", express_calcs))
    
    # Standard configuration (more comprehensive)
    standard_calcs = []
    for calc_name in ['OptimizedSNR', 'Entropy', 'GradientSharpness', 'NoiseLevel']:
        if calc_name in available_calculators:
            standard_calcs.append(available_calculators[calc_name]())
    if standard_calcs:
        configurations.append(("Standard (4 metrics)", standard_calcs))
    
    # Comprehensive configuration (all available metrics)
    comprehensive_calcs = []
    for calc_class in available_calculators.values():
        comprehensive_calcs.append(calc_class())
    if comprehensive_calcs:
        configurations.append(("Comprehensive (all metrics)", comprehensive_calcs))
    
    # Test each configuration
    for config_name, calculators in configurations:
        print(f"\n🔧 Testing: {config_name}")
        print(f"   Calculators: {[calc.name for calc in calculators]}")
        
        # Setup pipeline
        image_loader = NiftiImageLoader()
        quality_service = QualityAssessmentService(calculators)
        repository = MockRepository()
        
        use_case = ProcessPatientUseCase(
            image_loader=image_loader,
            quality_service=quality_service,
            data_repository=repository
        )
        
        # Warm-up
        try:
            use_case.execute(patient)
            repository.saved_metrics.clear()
        except Exception as e:
            print(f"   ❌ Warm-up failed: {e}")
            continue
        
        # Benchmark
        start_time = time.time()
        try:
            results = use_case.execute(patient)
            total_time = time.time() - start_time
            
            avg_time_per_modality = total_time / len(modalities)
            
            print(f"   ⏱️  Total time: {total_time:.3f}s")
            print(f"   📈 Avg per modality: {avg_time_per_modality:.3f}s")
            print(f"   📊 Metrics per modality: {len(calculators)}")
            
            # Performance assessment
            if total_time < 2.0:
                print(f"   ✅ Excellent! Meets express criteria (<2s)")
            elif total_time < 5.0:
                print(f"   ⚠️  Acceptable for standard pipeline (<5s)")
            else:
                print(f"   ❌ Too slow for real-time use (>5s)")
            
            # Show sample results
            if results:
                sample_modality = list(results.keys())[0]
                sample_metrics = results[sample_modality].metrics
                print(f"   🔍 Sample metrics ({sample_modality}): {sample_metrics}")
        
        except Exception as e:
            print(f"   ❌ Execution failed: {e}")


def test_individual_calculators_performance():
    """Test individual calculator performance."""
    print(f"\n🧪 Individual Calculator Performance")
    print("-" * 50)
    
    available_calculators = import_all_calculators()
    
    if not available_calculators:
        print("❌ No calculators available for testing")
        return
    
    # Create test image
    test_image = np.random.normal(100, 20, (100, 100, 50))
    test_image = np.maximum(test_image, 0)  # No negative values
    
    print(f"📊 Testing on synthetic image: {test_image.shape}")
    
    for calc_name, calc_class in available_calculators.items():
        try:
            calculator = calc_class()
            
            # Warm-up
            calculator.calculate(test_image)
            
            # Benchmark
            times = []
            values = []
            
            for i in range(10):
                start_time = time.time()
                value = calculator.calculate(test_image)
                end_time = time.time()
                
                times.append(end_time - start_time)
                values.append(value)
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            avg_value = np.mean(values)
            std_value = np.std(values)
            
            print(f"  {calc_name:<20} {avg_time:.4f}±{std_time:.4f}s  Value: {avg_value:.4f}±{std_value:.4f}")
            
        except Exception as e:
            print(f"  {calc_name:<20} ERROR: {e}")


def test_edge_cases():
    """Test performance on edge cases."""
    print(f"\n🧪 Edge Cases Performance Test")
    print("-" * 50)
    
    available_calculators = import_all_calculators()
    
    if not available_calculators:
        print("❌ No calculators available for testing")
        return
    
    edge_cases = [
        ("Empty image", np.zeros((50, 50, 25))),
        ("Uniform image", np.ones((50, 50, 25)) * 100),
        ("Binary image", np.random.choice([0, 100], size=(50, 50, 25))),
        ("High noise", np.random.normal(50, 25, (50, 50, 25))),
    ]
    
    print(f"Testing {len(available_calculators)} calculators on {len(edge_cases)} edge cases:")
    
    for case_name, image in edge_cases:
        print(f"\n🔍 {case_name}:")
        image = np.maximum(image, 0)  # Ensure non-negative
        
        for calc_name, calc_class in available_calculators.items():
            try:
                calculator = calc_class()
                start_time = time.time()
                value = calculator.calculate(image)
                calc_time = time.time() - start_time
                
                print(f"  {calc_name:<20} {calc_time:.4f}s  Value: {value:.4f}")
                
            except Exception as e:
                print(f"  {calc_name:<20} ERROR: {e}")


def main():
    """Main test function."""
    print("🎯 Updated Pipeline Performance Analysis")
    print("=" * 80)
    
    # Find sample image for detailed comparison
    brats_path = Path("data/raw/BraTS2021")
    sample_image = None
    
    if brats_path.exists():
        patient_dirs = [d for d in brats_path.iterdir() 
                       if d.is_dir() and d.name.startswith("BraTS")]
        
        if patient_dirs:
            patient_id = patient_dirs[0].name
            sample_image = patient_dirs[0] / f"{patient_id}_t1ce.nii.gz"
    
    # Import all available calculators
    print("\n📦 Importing calculators:")
    available_calculators = import_all_calculators()
    print(f"✅ Successfully imported {len(available_calculators)} calculators")
    
    # Test 1: SNR calculator comparison (if available)
    if sample_image and sample_image.exists():
        compare_snr_calculators(str(sample_image), available_calculators)
    else:
        print("\n⚠️ No sample image found for SNR comparison")
    
    # Test 2: Express pipeline configurations
    test_express_pipeline_configurations()
    
    # Test 3: Individual calculator performance
    test_individual_calculators_performance()
    
    # Test 4: Edge cases
    test_edge_cases()
    
    print(f"\n🎉 Updated performance analysis complete!")
    
    print(f"\n💡 Next steps for Stage 2.2 (Refined metrics):")
    print(f"   1. ✅ Express metrics implemented and tested")
    print(f"   2. 🔄 Ready for tissue segmentation approximation")
    print(f"   3. 🔄 Ready for SSIM implementation")
    print(f"   4. 🔄 Ready for bias field estimation")
    print(f"   5. 🔄 Ready for artifact detection CNN")


if __name__ == "__main__":
    main()