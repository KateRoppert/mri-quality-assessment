#!/usr/bin/env python
"""Test each calculator individually with detailed analysis."""

import sys
from pathlib import Path
import numpy as np
import time
from typing import Dict, Any, List, Tuple

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")

from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


def import_calculators():
    """Import all calculator classes."""
    calculators = {}
    
    try:
        from mri_quality.domain.metrics.snr_calculator import OptimizedSNRCalculator, GlobalSNRCalculator
        calculators['Optimized SNR'] = OptimizedSNRCalculator
        calculators['Global SNR'] = GlobalSNRCalculator
    except ImportError as e:
        print(f"⚠️ Could not import SNR calculators: {e}")
    
    try:
        from mri_quality.domain.metrics.entropy_calculator import EntropyCalculator
        calculators['Entropy'] = EntropyCalculator
    except ImportError as e:
        print(f"⚠️ Could not import entropy calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.gradient_sharpness_calculator import GradientSharpnessCalculator
        calculators['Gradient Sharpness'] = GradientSharpnessCalculator
    except ImportError as e:
        print(f"⚠️ Could not import gradient sharpness calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.intensity_uniformity_calculator import IntensityUniformityCalculator
        calculators['Intensity Uniformity'] = IntensityUniformityCalculator
    except ImportError as e:
        print(f"⚠️ Could not import intensity uniformity calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.inter_slice_correlation_calculator import InterSliceCorrelationCalculator
        calculators['Inter-slice Correlation'] = InterSliceCorrelationCalculator
    except ImportError as e:
        print(f"⚠️ Could not import inter-slice correlation calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.noise_level_calculator import NoiseLevelCalculator
        calculators['Noise Level'] = NoiseLevelCalculator
    except ImportError as e:
        print(f"⚠️ Could not import noise level calculator: {e}")
    
    try:
        from mri_quality.domain.metrics.contrast_index_calculator import ContrastIndexCalculator
        calculators['Contrast Index'] = ContrastIndexCalculator
    except ImportError as e:
        print(f"⚠️ Could not import contrast index calculator: {e}")
    
    return calculators


def test_calculator_detailed(calc_class, calc_name: str, test_images: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Test a single calculator on various test images."""
    print(f"\n🔬 Testing: {calc_name}")
    print("-" * 60)
    
    try:
        calculator = calc_class()
        print(f"✅ Calculator created: {calculator.name}")
    except Exception as e:
        print(f"❌ Failed to create calculator: {e}")
        return {'name': calc_name, 'status': 'failed', 'error': str(e)}
    
    results = {
        'name': calc_name,
        'status': 'success',
        'calculator_name': calculator.name,
        'test_results': {},
        'performance': {},
        'edge_cases': {}
    }
    
    # Test on different image types
    for test_name, image in test_images.items():
        print(f"\n📊 Testing on {test_name}:")
        print(f"   Shape: {image.shape}")
        print(f"   Range: [{image.min():.2f}, {image.max():.2f}]")
        print(f"   Non-zero voxels: {np.sum(image > 0)}")
        
        try:
            # Performance test
            start_time = time.time()
            value = calculator.calculate(image)
            calc_time = time.time() - start_time
            
            print(f"   Result: {value:.4f}")
            print(f"   Time: {calc_time:.3f}s")
            
            results['test_results'][test_name] = {
                'value': value,
                'time': calc_time,
                'success': True
            }
            
        except Exception as e:
            error_msg = str(e)
            print(f"   ❌ Error: {error_msg}")
            
            results['test_results'][test_name] = {
                'value': None,
                'time': None,
                'success': False,
                'error': error_msg
            }
    
    # Performance benchmark on real data
    if 'real_data' in test_images:
        real_image = test_images['real_data']
        print(f"\n⏱️ Performance Benchmark (5 runs):")
        
        times = []
        values = []
        
        for i in range(5):
            start_time = time.time()
            try:
                value = calculator.calculate(real_image)
                calc_time = time.time() - start_time
                times.append(calc_time)
                values.append(value)
            except Exception as e:
                print(f"   Run {i+1}: Error - {e}")
                break
        
        if times:
            avg_time = np.mean(times)
            std_time = np.std(times)
            avg_value = np.mean(values)
            std_value = np.std(values)
            
            print(f"   Average time: {avg_time:.3f}±{std_time:.3f}s")
            print(f"   Average value: {avg_value:.4f}±{std_value:.4f}")
            print(f"   Reproducible: {'✅' if std_value < avg_value * 0.01 else '⚠️'}")
            
            results['performance'] = {
                'avg_time': avg_time,
                'std_time': std_time,
                'avg_value': avg_value,
                'std_value': std_value,
                'reproducible': std_value < avg_value * 0.01
            }
    
    return results


def create_test_images(real_image_path: str = None) -> Dict[str, np.ndarray]:
    """Create various test images for comprehensive testing."""
    test_images = {}
    
    # Synthetic test images
    print("🧪 Creating synthetic test images...")
    
    # 1. Empty image
    test_images['empty'] = np.zeros((50, 50, 20))
    
    # 2. Uniform image
    test_images['uniform'] = np.ones((50, 50, 20)) * 100
    
    # 3. Binary image (high contrast)
    np.random.seed(42)  # Reproducible
    test_images['binary'] = np.random.choice([0, 100], size=(50, 50, 20))
    
    # 4. Gaussian noise
    test_images['noisy'] = np.maximum(
        np.random.normal(50, 25, (50, 50, 20)), 0
    )
    
    # 5. Sharp edges
    sharp_image = np.zeros((50, 50, 20))
    sharp_image[10:40, 10:40, 5:15] = 100
    sharp_image[15:35, 15:35, 8:12] = 200
    test_images['sharp_edges'] = sharp_image
    
    # 6. Smooth gradients
    x, y, z = np.meshgrid(
        np.linspace(0, 1, 50),
        np.linspace(0, 1, 50),
        np.linspace(0, 1, 20),
        indexing='ij'
    )
    test_images['smooth_gradient'] = (x + y + z) * 100 / 3
    
    # 7. Brain-like structure
    brain_mask = (x**2 + y**2) < 0.8  # Circular mask
    brain_image = np.zeros((50, 50, 20))
    brain_image[brain_mask] = 80 + np.random.normal(0, 10, np.sum(brain_mask))
    brain_image = np.maximum(brain_image, 0)
    test_images['brain_like'] = brain_image
    
    # Load real data if available
    if real_image_path and Path(real_image_path).exists():
        try:
            print(f"📂 Loading real data: {real_image_path}")
            loader = NiftiImageLoader()
            real_image = loader.load_image(real_image_path)
            test_images['real_data'] = real_image
            print(f"   ✅ Real data loaded: {real_image.shape}")
        except Exception as e:
            print(f"   ⚠️ Could not load real data: {e}")
    
    return test_images


def analyze_calculator_behavior(results: Dict[str, Any]):
    """Analyze calculator behavior patterns."""
    print(f"\n📈 Calculator Analysis: {results['name']}")
    print("-" * 50)
    
    if results['status'] != 'success':
        print(f"❌ Calculator failed: {results.get('error', 'Unknown error')}")
        return
    
    test_results = results['test_results']
    successful_tests = {k: v for k, v in test_results.items() if v['success']}
    failed_tests = {k: v for k, v in test_results.items() if not v['success']}
    
    print(f"✅ Successful tests: {len(successful_tests)}/{len(test_results)}")
    
    if failed_tests:
        print(f"❌ Failed tests:")
        for test_name, result in failed_tests.items():
            print(f"   {test_name}: {result['error']}")
    
    if successful_tests:
        # Analyze value ranges
        values = [r['value'] for r in successful_tests.values() if r['value'] is not None]
        times = [r['time'] for r in successful_tests.values() if r['time'] is not None]
        
        if values:
            print(f"📊 Value Analysis:")
            print(f"   Range: [{min(values):.4f}, {max(values):.4f}]")
            print(f"   Mean: {np.mean(values):.4f}")
            print(f"   Std: {np.std(values):.4f}")
            
            # Check for expected behaviors
            if 'empty' in successful_tests and successful_tests['empty']['value'] == 0:
                print(f"   ✅ Correctly handles empty images")
            
            if 'uniform' in successful_tests:
                uniform_val = successful_tests['uniform']['value']
                if results['name'] in ['Gradient Sharpness'] and uniform_val < 1:
                    print(f"   ✅ Low sharpness for uniform image")
                elif results['name'] in ['Inter-slice Correlation'] and uniform_val > 0.9:
                    print(f"   ✅ High correlation for uniform image")
        
        if times:
            print(f"⏱️ Performance Analysis:")
            print(f"   Avg time: {np.mean(times):.3f}s")
            print(f"   Max time: {max(times):.3f}s")
            
            if max(times) < 0.1:
                print(f"   ✅ Fast execution (<0.1s)")
            elif max(times) < 0.5:
                print(f"   ⚠️ Moderate speed (<0.5s)")
            else:
                print(f"   ❌ Slow execution (>{max(times):.3f}s)")


def test_entropy_calculator_specifically():
    """Specific detailed test for entropy calculator."""
    print(f"\n🔍 DETAILED ENTROPY CALCULATOR TEST")
    print("=" * 60)
    
    try:
        from mri_quality.domain.metrics.entropy_calculator import EntropyCalculator
        
        # Test different bin sizes
        bin_sizes = [64, 128, 256, 512]
        test_image = np.random.normal(100, 20, (100, 100, 50))
        test_image = np.maximum(test_image, 0)
        
        print(f"Test image: shape={test_image.shape}, range=[{test_image.min():.1f}, {test_image.max():.1f}]")
        print()
        
        for bins in bin_sizes:
            calculator = EntropyCalculator(bins=bins)
            
            start_time = time.time()
            entropy_value = calculator.calculate(test_image)
            calc_time = time.time() - start_time
            
            print(f"Bins: {bins:<4} | Entropy: {entropy_value:.4f} | Time: {calc_time:.3f}s")
        
        # Test on different image types
        print(f"\nEntropy on different image types:")
        
        test_cases = {
            'Uniform': np.ones((50, 50, 20)) * 100,
            'Binary': np.random.choice([0, 100], size=(50, 50, 20)),
            'Normal distribution': np.maximum(np.random.normal(100, 20, (50, 50, 20)), 0),
            'Wide distribution': np.maximum(np.random.uniform(0, 200, (50, 50, 20)), 0)
        }
        
        calculator = EntropyCalculator()
        
        for case_name, image in test_cases.items():
            entropy_val = calculator.calculate(image)
            print(f"{case_name:<20}: {entropy_val:.4f}")
        
        print(f"\n✅ Entropy calculator detailed test completed")
        
    except ImportError as e:
        print(f"❌ Could not import entropy calculator: {e}")


def main():
    """Main test function."""
    print("🧮 Individual Calculator Testing Suite")
    print("=" * 80)
    
    # Find real data for testing
    brats_path = Path("data/raw/BraTS2021")
    real_image_path = None
    
    if brats_path.exists():
        patient_dirs = [d for d in brats_path.iterdir() 
                       if d.is_dir() and d.name.startswith("BraTS")]
        
        if patient_dirs:
            patient_id = patient_dirs[0].name
            real_image_path = str(patient_dirs[0] / f"{patient_id}_t1ce.nii.gz")
    
    # Create test images
    test_images = create_test_images(real_image_path)
    
    print(f"\n📋 Test Images Created:")
    for name, image in test_images.items():
        print(f"   {name:<20}: {image.shape} | range=[{image.min():.1f}, {image.max():.1f}]")
    
    # Import all calculators
    calculator_classes = import_calculators()
    
    if not calculator_classes:
        print("❌ No calculators could be imported!")
        return
    
    print(f"\n🔧 Available Calculators: {len(calculator_classes)}")
    for name in calculator_classes.keys():
        print(f"   - {name}")
    
    # Test each calculator
    all_results = []
    
    for calc_name, calc_class in calculator_classes.items():
        result = test_calculator_detailed(calc_class, calc_name, test_images)
        all_results.append(result)
        analyze_calculator_behavior(result)
    
    # Specific entropy test
    test_entropy_calculator_specifically()
    
    # Summary
    print(f"\n📊 TESTING SUMMARY")
    print("=" * 60)
    
    successful_calcs = [r for r in all_results if r['status'] == 'success']
    failed_calcs = [r for r in all_results if r['status'] != 'success']
    
    print(f"✅ Successful calculators: {len(successful_calcs)}")
    print(f"❌ Failed calculators: {len(failed_calcs)}")
    
    if successful_calcs:
        print(f"\n⏱️ Performance Summary:")
        print(f"{'Calculator':<25} {'Avg Time (s)':<15} {'Status'}")
        print("-" * 50)
        
        for result in successful_calcs:
            if 'performance' in result and result['performance']:
                avg_time = result['performance']['avg_time']
                status = "🚀 Fast" if avg_time < 0.1 else "⚠️ Slow" if avg_time > 0.5 else "✅ OK"
                print(f"{result['name']:<25} {avg_time:<15.3f} {status}")
    
    if failed_calcs:
        print(f"\n❌ Failed Calculators:")
        for result in failed_calcs:
            print(f"   {result['name']}: {result.get('error', 'Unknown error')}")
    
    print(f"\n💡 Next Steps:")
    if len(successful_calcs) >= 5:
        print(f"   ✅ Ready for express pipeline integration")
        print(f"   🔧 Run: python scripts/test_optimized_pipeline.py")
    else:
        print(f"   🔧 Fix failed calculators first")
        print(f"   📖 Check import errors and dependencies")


if __name__ == "__main__":
    main()