#!/usr/bin/env python
"""Benchmark different gradient sharpness implementations."""

import sys
from pathlib import Path
import numpy as np
import time
from typing import List, Dict, Tuple

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")

from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


def create_gradient_calculators():
    """Create all gradient sharpness calculator variants."""
    calculators = []
    
    # Original calculator
    try:
        from mri_quality.domain.metrics.gradient_sharpness_calculator import GradientSharpnessCalculator
        calculators.append(("Original Gradient", GradientSharpnessCalculator()))
    except ImportError:
        print("⚠️ Could not import original gradient calculator")
    
    # Import optimized calculators (inline creation for testing)
    try:
        from mri_quality.domain.metrics.base import BaseMetricCalculator
        from scipy import ndimage
        
        # Fast Gradient (downsampling)
        class FastGradientSharpnessCalculator(BaseMetricCalculator):
            def __init__(self, downsample_factor: int = 2):
                super().__init__("fast_gradient_sharpness")
                self.percentile = 95
                self.downsample_factor = downsample_factor
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                # Downsample
                if self.downsample_factor > 1:
                    ds = self.downsample_factor
                    downsampled = image[::ds, ::ds, ::ds]
                else:
                    downsampled = image
                
                positive_voxels = downsampled > 0
                if not np.any(positive_voxels):
                    return 0.0
                
                # Fast gradients
                gradient_x = ndimage.sobel(downsampled, axis=0)
                gradient_y = ndimage.sobel(downsampled, axis=1) 
                gradient_z = ndimage.sobel(downsampled, axis=2)
                
                gradient_magnitude_sq = (gradient_x**2 + gradient_y**2 + gradient_z**2)
                brain_gradients_sq = gradient_magnitude_sq[positive_voxels]
                
                if len(brain_gradients_sq) == 0:
                    return 0.0
                
                sharpness_sq = np.percentile(brain_gradients_sq, self.percentile)
                sharpness = np.sqrt(sharpness_sq)
                
                if self.downsample_factor > 1:
                    sharpness *= self.downsample_factor
                
                return float(sharpness)
        
        # Sampled Gradient
        class SampledGradientSharpnessCalculator(BaseMetricCalculator):
            def __init__(self, sample_size: int = 50000):
                super().__init__("sampled_gradient_sharpness")
                self.percentile = 95
                self.sample_size = sample_size
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                positive_mask = image > 0
                if not np.any(positive_mask):
                    return 0.0
                
                positive_coords = np.where(positive_mask)
                num_positive = len(positive_coords[0])
                
                if num_positive == 0:
                    return 0.0
                
                # Sample coordinates
                if num_positive > self.sample_size:
                    sample_indices = np.random.choice(
                        num_positive, 
                        size=self.sample_size, 
                        replace=False
                    )
                    sample_coords = (
                        positive_coords[0][sample_indices],
                        positive_coords[1][sample_indices], 
                        positive_coords[2][sample_indices]
                    )
                else:
                    sample_coords = positive_coords
                
                # Calculate gradients at sampled points
                gradients = []
                
                for i, (x, y, z) in enumerate(zip(*sample_coords)):
                    if (x > 0 and x < image.shape[0]-1 and 
                        y > 0 and y < image.shape[1]-1 and 
                        z > 0 and z < image.shape[2]-1):
                        
                        grad_x = (image[x+1, y, z] - image[x-1, y, z]) / 2
                        grad_y = (image[x, y+1, z] - image[x, y-1, z]) / 2
                        grad_z = (image[x, y, z+1] - image[x, y, z-1]) / 2
                        
                        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
                        gradients.append(grad_magnitude)
                
                if len(gradients) == 0:
                    return 0.0
                
                sharpness = np.percentile(gradients, self.percentile)
                return float(sharpness)
        
        # Slice-based Gradient
        class SliceBasedGradientSharpnessCalculator(BaseMetricCalculator):
            def __init__(self, slice_fraction: float = 0.5):
                super().__init__("slice_based_gradient_sharpness")
                self.percentile = 95
                self.slice_fraction = slice_fraction
                self.axis = 2
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                # Select central slices
                num_slices = image.shape[self.axis]
                num_selected = max(1, int(num_slices * self.slice_fraction))
                
                start_slice = (num_slices - num_selected) // 2
                end_slice = start_slice + num_selected
                
                central_image = image[:, :, start_slice:end_slice]
                
                positive_voxels = central_image > 0
                if not np.any(positive_voxels):
                    return 0.0
                
                gradient_x = ndimage.sobel(central_image, axis=0)
                gradient_y = ndimage.sobel(central_image, axis=1) 
                gradient_z = ndimage.sobel(central_image, axis=2)
                
                gradient_magnitude = np.sqrt(
                    gradient_x**2 + gradient_y**2 + gradient_z**2
                )
                
                brain_gradients = gradient_magnitude[positive_voxels]
                
                if len(brain_gradients) == 0:
                    return 0.0
                
                sharpness = np.percentile(brain_gradients, self.percentile)
                return float(sharpness)
        
        # Approximate Gradient
        class ApproximateGradientSharpnessCalculator(BaseMetricCalculator):
            def __init__(self):
                super().__init__("approximate_gradient_sharpness")
                self.percentile = 95
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                positive_voxels = image > 0
                if not np.any(positive_voxels):
                    return 0.0
                
                # Fast differences
                diff_x = np.diff(image, axis=0, prepend=0)
                diff_y = np.diff(image, axis=1, prepend=0)
                diff_z = np.diff(image, axis=2, prepend=0)
                
                # L1 norm (faster than L2)
                gradient_magnitude_approx = np.abs(diff_x) + np.abs(diff_y) + np.abs(diff_z)
                
                brain_gradients = gradient_magnitude_approx[positive_voxels]
                
                if len(brain_gradients) == 0:
                    return 0.0
                
                # Sample for percentile if large
                if len(brain_gradients) > 10000:
                    sample_size = 10000
                    sample_indices = np.random.choice(
                        len(brain_gradients), 
                        size=sample_size, 
                        replace=False
                    )
                    sample_gradients = brain_gradients[sample_indices]
                    sharpness = np.percentile(sample_gradients, self.percentile)
                else:
                    sharpness = np.percentile(brain_gradients, self.percentile)
                
                sharpness *= 0.7  # Scale to match L2
                return float(sharpness)
        
        # Hybrid Gradient  
        class HybridGradientSharpnessCalculator(BaseMetricCalculator):
            def __init__(self, downsample_factor: int = 2, slice_fraction: float = 0.6):
                super().__init__("hybrid_gradient_sharpness")
                self.percentile = 95
                self.downsample_factor = downsample_factor
                self.slice_fraction = slice_fraction
                self.axis = 2
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                # Select central slices
                num_slices = image.shape[self.axis]
                num_selected = max(1, int(num_slices * self.slice_fraction))
                
                start_slice = (num_slices - num_selected) // 2
                end_slice = start_slice + num_selected
                
                selected_image = image[:, :, start_slice:end_slice]
                
                # Downsample
                if self.downsample_factor > 1:
                    ds = self.downsample_factor
                    downsampled = selected_image[::ds, ::ds, ::ds]
                else:
                    downsampled = selected_image
                
                positive_voxels = downsampled > 0
                if not np.any(positive_voxels):
                    return 0.0
                
                # Fast differences
                diff_x = np.diff(downsampled, axis=0, prepend=0)
                diff_y = np.diff(downsampled, axis=1, prepend=0)
                diff_z = np.diff(downsampled, axis=2, prepend=0)
                
                gradient_magnitude_sq = diff_x**2 + diff_y**2 + diff_z**2
                brain_gradients_sq = gradient_magnitude_sq[positive_voxels]
                
                if len(brain_gradients_sq) == 0:
                    return 0.0
                
                sharpness_sq = np.percentile(brain_gradients_sq, self.percentile)
                sharpness = np.sqrt(sharpness_sq)
                
                if self.downsample_factor > 1:
                    sharpness *= self.downsample_factor
                
                return float(sharpness)
        
        # Add optimized calculators
        calculators.extend([
            ("Fast Gradient (2x downsample)", FastGradientSharpnessCalculator(2)),
            ("Fast Gradient (4x downsample)", FastGradientSharpnessCalculator(4)),
            ("Sampled Gradient (50k)", SampledGradientSharpnessCalculator(50000)),
            ("Sampled Gradient (20k)", SampledGradientSharpnessCalculator(20000)),
            ("Slice-based (50%)", SliceBasedGradientSharpnessCalculator(0.5)),
            ("Slice-based (30%)", SliceBasedGradientSharpnessCalculator(0.3)),
            ("Approximate Gradient", ApproximateGradientSharpnessCalculator()),
            ("Hybrid (2x + 60%)", HybridGradientSharpnessCalculator(2, 0.6)),
            ("Hybrid (4x + 40%)", HybridGradientSharpnessCalculator(4, 0.4)),
        ])
        
    except ImportError as e:
        print(f"⚠️ Could not create optimized calculators: {e}")
    
    return calculators


def benchmark_calculator(calculator, image: np.ndarray, name: str, num_runs: int = 5) -> Dict:
    """Benchmark a single gradient calculator."""
    print(f"  🔬 {name:<30}", end="", flush=True)
    
    try:
        # Warm-up
        calculator.calculate(image)
        
        # Benchmark
        times = []
        values = []
        
        for _ in range(num_runs):
            start_time = time.time()
            value = calculator.calculate(image)
            end_time = time.time()
            
            times.append(end_time - start_time)
            values.append(value)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        avg_value = np.mean(values)
        std_value = np.std(values)
        
        # Performance categories
        if avg_time < 0.05:
            speed_status = "🚀 Very Fast"
        elif avg_time < 0.1:
            speed_status = "✅ Fast"
        elif avg_time < 0.2:
            speed_status = "⚠️ Moderate"
        else:
            speed_status = "❌ Slow"
        
        print(f" {avg_time:.3f}±{std_time:.3f}s | Value: {avg_value:.1f} | {speed_status}")
        
        return {
            'name': name,
            'avg_time': avg_time,
            'std_time': std_time,
            'avg_value': avg_value,
            'std_value': std_value,
            'success': True,
            'error': None
        }
        
    except Exception as e:
        error_msg = str(e)[:50] + "..." if len(str(e)) > 50 else str(e)
        print(f" ERROR: {error_msg}")
        
        return {
            'name': name,
            'avg_time': float('inf'),
            'std_time': 0,
            'avg_value': 0,
            'std_value': 0,
            'success': False,
            'error': error_msg
        }


def test_accuracy_vs_speed(calculators: List, test_image: np.ndarray, baseline_value: float):
    """Test accuracy vs speed tradeoff."""
    print(f"\n📊 Accuracy vs Speed Analysis")
    print(f"Baseline value: {baseline_value:.1f}")
    print("-" * 80)
    
    results = []
    
    for name, calculator in calculators:
        result = benchmark_calculator(calculator, test_image, name)
        if result['success']:
            # Calculate accuracy relative to baseline
            accuracy = 1 - abs(result['avg_value'] - baseline_value) / baseline_value
            result['accuracy'] = max(0, accuracy)  # Clip negative accuracies
            
            # Calculate speed improvement relative to baseline (assuming 0.35s baseline)
            baseline_time = 0.35
            speedup = baseline_time / result['avg_time']
            result['speedup'] = speedup
            
        results.append(result)
    
    return results


def analyze_results(results: List[Dict]):
    """Analyze and recommend best approach."""
    print(f"\n📈 PERFORMANCE ANALYSIS")
    print("=" * 80)
    
    successful_results = [r for r in results if r['success']]
    failed_results = [r for r in results if not r['success']]
    
    if not successful_results:
        print("❌ No successful calculators!")
        return
    
    # Sort by speed
    by_speed = sorted(successful_results, key=lambda x: x['avg_time'])
    
    print(f"🏆 Speed Ranking:")
    print(f"{'Rank':<4} {'Calculator':<30} {'Time (s)':<10} {'Speedup':<8} {'Value':<10} {'Accuracy':<8}")
    print("-" * 80)
    
    for i, result in enumerate(by_speed[:10], 1):  # Top 10
        speedup = result.get('speedup', 1.0)
        accuracy = result.get('accuracy', 0.0)
        print(f"{i:<4} {result['name']:<30} {result['avg_time']:<10.3f} "
              f"{speedup:<8.1f}x {result['avg_value']:<10.1f} {accuracy:<8.1%}")
    
    # Find best tradeoffs
    print(f"\n🎯 RECOMMENDED APPROACHES:")
    
    # Express pipeline candidates (< 0.1s)
    express_candidates = [r for r in successful_results if r['avg_time'] < 0.1]
    if express_candidates:
        best_express = max(express_candidates, key=lambda x: x.get('accuracy', 0))
        print(f"   Express Pipeline: {best_express['name']}")
        print(f"      Time: {best_express['avg_time']:.3f}s | Accuracy: {best_express.get('accuracy', 0):.1%}")
    
    # Standard pipeline candidates (< 0.2s)
    standard_candidates = [r for r in successful_results if r['avg_time'] < 0.2]
    if standard_candidates:
        best_standard = max(standard_candidates, key=lambda x: x.get('accuracy', 0))
        print(f"   Standard Pipeline: {best_standard['name']}")
        print(f"      Time: {best_standard['avg_time']:.3f}s | Accuracy: {best_standard.get('accuracy', 0):.1%}")
    
    # Best accuracy (regardless of speed)
    best_accuracy = max(successful_results, key=lambda x: x.get('accuracy', 0))
    print(f"   Best Accuracy: {best_accuracy['name']}")
    print(f"      Time: {best_accuracy['avg_time']:.3f}s | Accuracy: {best_accuracy.get('accuracy', 0):.1%}")
    
    if failed_results:
        print(f"\n❌ Failed Calculators: {len(failed_results)}")
        for result in failed_results:
            print(f"   {result['name']}: {result['error']}")


def test_synthetic_images():
    """Test on synthetic images with known characteristics."""
    print(f"\n🧪 Synthetic Image Tests")
    print("-" * 50)
    
    # Create test images
    test_cases = {
        'Uniform': (np.ones((100, 100, 50)) * 100, "Should be ~0"),
        'Sharp Edges': (create_sharp_image(), "Should be high"),
        'Smooth Gradient': (create_smooth_image(), "Should be low-medium"),
        'Noisy': (create_noisy_image(), "Should be medium")
    }
    
    calculators = create_gradient_calculators()
    
    # Test fastest calculators on synthetic data - fix the list comprehension
    fast_calculators = [(name, calc) for name, calc in calculators if 'Fast' in name or 'Hybrid' in name][:3]
    
    if not fast_calculators:
        # Fallback to first 3 calculators if no fast ones found
        fast_calculators = calculators[:3]
    
    for test_name, (test_image, expected) in test_cases.items():
        print(f"\n📊 {test_name} Image ({expected}):")
        
        for name, calculator in fast_calculators:
            try:
                start_time = time.time()
                value = calculator.calculate(test_image)
                calc_time = time.time() - start_time
                
                print(f"  {name:<25}: {value:.1f} ({calc_time:.3f}s)")
            except Exception as e:
                print(f"  {name:<25}: ERROR - {e}")


def create_sharp_image():
    """Create image with sharp edges."""
    image = np.zeros((100, 100, 50))
    image[20:80, 20:80, 10:40] = 100
    image[30:70, 30:70, 15:35] = 200
    return image


def create_smooth_image():
    """Create image with smooth gradients."""
    x, y, z = np.meshgrid(
        np.linspace(0, 1, 100),
        np.linspace(0, 1, 100),
        np.linspace(0, 1, 50),
        indexing='ij'
    )
    return (x + y + z) * 100 / 3


def create_noisy_image():
    """Create image with noise."""
    base = create_smooth_image()
    noise = np.random.normal(0, 20, base.shape)
    return np.maximum(base + noise, 0)


def main():
    """Main benchmark function."""
    print("⚡ Gradient Sharpness Optimization Benchmark")
    print("=" * 80)
    
    # Load real data if available
    brats_path = Path("data/raw/BraTS2021")
    real_image = None
    baseline_value = None
    
    if brats_path.exists():
        patient_dirs = [d for d in brats_path.iterdir() 
                       if d.is_dir() and d.name.startswith("BraTS")]
        
        if patient_dirs:
            patient_id = patient_dirs[0].name
            image_path = patient_dirs[0] / f"{patient_id}_t1ce.nii.gz"
            
            if image_path.exists():
                print(f"📂 Loading real data: {image_path.name}")
                loader = NiftiImageLoader()
                real_image = loader.load_image(str(image_path))
                print(f"   Image shape: {real_image.shape}")
                print(f"   Value range: [{real_image.min():.1f}, {real_image.max():.1f}]")
                
                # Get baseline value from our known results
                baseline_value = 37393.2  # From previous test
    
    if real_image is None:
        print("⚠️ No real data found, using synthetic data")
        real_image = create_sharp_image()
        baseline_value = 1000.0  # Approximate for synthetic
    
    # Create calculators
    calculators = create_gradient_calculators()
    
    if not calculators:
        print("❌ No calculators available!")
        return
    
    print(f"\n🔧 Testing {len(calculators)} gradient calculators:")
    
    # Benchmark all calculators
    results = test_accuracy_vs_speed(calculators, real_image, baseline_value)
    
    # Analyze results
    analyze_results(results)
    
    # Test on synthetic images
    test_synthetic_images()
    
    print(f"\n🎉 Gradient sharpness optimization complete!")
    
    print(f"\n💡 Integration Recommendations:")
    print(f"   1. For Express Pipeline: Use fastest calculator with >90% accuracy")
    print(f"   2. For Standard Pipeline: Use best accuracy calculator <0.2s")
    print(f"   3. Update gradient_sharpness_calculator.py with chosen approach")


if __name__ == "__main__":
    main()