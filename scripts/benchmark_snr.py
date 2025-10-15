#!/usr/bin/env python
"""Benchmark different SNR calculator implementations."""

import sys
from pathlib import Path
import numpy as np
import time
from typing import List, Dict, Any

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")

from mri_quality.domain.metrics.snr_calculator import FastGlobalSNRCalculator
from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


class BenchmarkResults:
    """Store and analyze benchmark results."""
    
    def __init__(self):
        self.results = []
    
    def add_result(self, name: str, time_taken: float, snr_value: float, error: str = None):
        """Add benchmark result."""
        self.results.append({
            'name': name,
            'time': time_taken,
            'snr': snr_value,
            'error': error
        })
    
    def print_summary(self):
        """Print benchmark summary."""
        print("\n" + "="*80)
        print("📊 BENCHMARK RESULTS SUMMARY")
        print("="*80)
        
        # Sort by time
        successful_results = [r for r in self.results if r['error'] is None]
        failed_results = [r for r in self.results if r['error'] is not None]
        
        if successful_results:
            successful_results.sort(key=lambda x: x['time'])
            
            print(f"\n🏆 Performance Ranking (fastest to slowest):")
            print(f"{'Rank':<4} {'Calculator':<25} {'Time (s)':<10} {'SNR Value':<12} {'Speedup':<10}")
            print("-" * 70)
            
            fastest_time = successful_results[0]['time']
            
            for i, result in enumerate(successful_results, 1):
                speedup = fastest_time / result['time']
                print(f"{i:<4} {result['name']:<25} {result['time']:<10.3f} "
                      f"{result['snr']:<12.4f} {speedup:<10.1f}x")
        
        if failed_results:
            print(f"\n❌ Failed Calculators:")
            for result in failed_results:
                print(f"  {result['name']}: {result['error']}")
        
        print("\n" + "="*80)


def create_optimized_calculators():
    """Create all optimized calculator versions."""
    calculators = []
    
    # Original calculator
    calculators.append(("Original SNR", FastGlobalSNRCalculator()))
    
    # Try to create optimized versions
    try:
        # Add the optimized calculators by creating them manually
        # Since we haven't added them to the file yet, we'll create them inline
        
        from mri_quality.domain.metrics.base import BaseMetricCalculator
        
        class FastSampledSNR(BaseMetricCalculator):
            def __init__(self, sample_size=50000):
                super().__init__("fast_sampled_snr")
                self.sample_size = sample_size
                self.threshold_percentile = 10
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                positive_voxels = image[image > 0]
                if len(positive_voxels) == 0:
                    return 0.0
                
                # Sample for large images
                if len(positive_voxels) > self.sample_size:
                    sample_indices = np.random.choice(
                        len(positive_voxels), 
                        size=self.sample_size, 
                        replace=False
                    )
                    sample_voxels = positive_voxels[sample_indices]
                else:
                    sample_voxels = positive_voxels
                
                # Fast threshold using partition
                threshold_idx = max(1, int(len(sample_voxels) * 0.1))
                threshold = np.partition(sample_voxels, threshold_idx)[threshold_idx]
                
                # SNR on full data
                signal_voxels = positive_voxels[positive_voxels >= threshold]
                noise_voxels = positive_voxels[positive_voxels < threshold]
                
                if len(signal_voxels) == 0:
                    return 0.0
                if len(noise_voxels) == 0:
                    return 1000.0
                
                return np.mean(signal_voxels) / np.std(noise_voxels)
        
        class VectorizedSNR(BaseMetricCalculator):
            def __init__(self):
                super().__init__("vectorized_snr")
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                positive_voxels = image[image > 0]
                if len(positive_voxels) == 0:
                    return 0.0
                
                # Use quantile instead of percentile
                threshold = np.quantile(positive_voxels, 0.1)
                
                signal_voxels = positive_voxels[positive_voxels >= threshold]
                noise_voxels = positive_voxels[positive_voxels < threshold]
                
                if len(signal_voxels) == 0:
                    return 0.0
                if len(noise_voxels) == 0:
                    return 1000.0
                
                return np.mean(signal_voxels) / np.std(noise_voxels)
        
        class HistogramSNR(BaseMetricCalculator):
            def __init__(self, bins=256):
                super().__init__("histogram_snr")
                self.bins = bins
            
            def calculate(self, image: np.ndarray) -> float:
                self._validate_image(image)
                
                positive_voxels = image[image > 0]
                if len(positive_voxels) == 0:
                    return 0.0
                
                # Histogram approach
                hist, bin_edges = np.histogram(positive_voxels, bins=self.bins)
                cumsum = np.cumsum(hist)
                threshold_count = cumsum[-1] * 0.1
                threshold_bin_idx = np.searchsorted(cumsum, threshold_count)
                
                if threshold_bin_idx >= len(bin_edges) - 1:
                    threshold_bin_idx = len(bin_edges) - 2
                
                threshold = bin_edges[threshold_bin_idx]
                
                signal_voxels = positive_voxels[positive_voxels >= threshold]
                noise_voxels = positive_voxels[positive_voxels < threshold]
                
                if len(signal_voxels) == 0:
                    return 0.0
                if len(noise_voxels) == 0:
                    return 1000.0
                
                return np.mean(signal_voxels) / np.std(noise_voxels)
        
        # Add optimized calculators
        calculators.extend([
            ("Fast Sampled SNR", FastSampledSNR()),
            ("Vectorized SNR", VectorizedSNR()),
            ("Histogram SNR", HistogramSNR()),
        ])
        
    except Exception as e:
        print(f"⚠️ Could not create optimized calculators: {e}")
    
    return calculators


def benchmark_calculator(calculator, image: np.ndarray, name: str, num_runs: int = 3) -> Dict[str, Any]:
    """Benchmark a single calculator."""
    times = []
    snr_values = []
    error = None
    
    try:
        # Warm-up run (JIT compilation, etc.)
        calculator.calculate(image)
        
        # Benchmark runs
        for _ in range(num_runs):
            start_time = time.time()
            snr_value = calculator.calculate(image)
            end_time = time.time()
            
            times.append(end_time - start_time)
            snr_values.append(snr_value)
        
        avg_time = np.mean(times)
        avg_snr = np.mean(snr_values)
        std_time = np.std(times)
        
        print(f"  {name:<25} {avg_time:.3f}±{std_time:.3f}s  SNR: {avg_snr:.4f}")
        
        return {
            'name': name,
            'avg_time': avg_time,
            'std_time': std_time,
            'avg_snr': avg_snr,
            'error': None
        }
        
    except Exception as e:
        error_msg = str(e)[:50] + "..." if len(str(e)) > 50 else str(e)
        print(f"  {name:<25} ERROR: {error_msg}")
        
        return {
            'name': name,
            'avg_time': float('inf'),
            'std_time': 0,
            'avg_snr': 0,
            'error': error_msg
        }


def run_synthetic_benchmark():
    """Run benchmark on synthetic data of different sizes."""
    print("🧪 Synthetic Data Benchmark")
    print("-" * 50)
    
    calculators = create_optimized_calculators()
    
    # Test different image sizes
    sizes = [
        (64, 64, 32, "Small"),
        (128, 128, 64, "Medium"), 
        (240, 240, 155, "BraTS size")
    ]
    
    for width, height, depth, size_name in sizes:
        print(f"\n📐 Testing {size_name} images ({width}×{height}×{depth}):")
        
        # Create synthetic MRI-like image
        np.random.seed(42)  # Reproducible results
        
        # Brain-like structure
        image = np.zeros((width, height, depth))
        
        # Add brain tissue
        center_x, center_y, center_z = width//2, height//2, depth//2
        for i in range(width):
            for j in range(height):
                for k in range(depth):
                    dist = np.sqrt((i-center_x)**2 + (j-center_y)**2 + (k-center_z)**2)
                    if dist < min(width, height, depth) * 0.3:  # Brain region
                        image[i, j, k] = 100 + np.random.normal(0, 10)
        
        # Add noise
        image += np.random.normal(0, 5, image.shape)
        image = np.maximum(image, 0)  # No negative values
        
        results = BenchmarkResults()
        
        for name, calculator in calculators:
            result = benchmark_calculator(calculator, image, name)
            results.add_result(result['name'], result['avg_time'], 
                             result['avg_snr'], result['error'])
        
        # Show quick summary for this size
        successful = [r for r in results.results if r['error'] is None]
        if successful:
            fastest = min(successful, key=lambda x: x['time'])
            print(f"  🏆 Fastest: {fastest['name']} ({fastest['time']:.3f}s)")


def run_real_data_benchmark(image_path: str):
    """Run benchmark on real BraTS data."""
    print(f"\n🏥 Real Data Benchmark: {image_path}")
    print("-" * 70)
    
    try:
        # Load real image
        loader = NiftiImageLoader()
        print(f"📂 Loading: {image_path}")
        
        start_time = time.time()
        image = loader.load_image(image_path)
        load_time = time.time() - start_time
        
        print(f"📊 Image shape: {image.shape}")
        print(f"📊 Value range: [{image.min():.2f}, {image.max():.2f}]")
        print(f"📊 Load time: {load_time:.3f}s")
        print(f"\n⏱️ Calculator Performance:")
        
        calculators = create_optimized_calculators()
        results = BenchmarkResults()
        
        for name, calculator in calculators:
            result = benchmark_calculator(calculator, image, name, num_runs=5)
            results.add_result(result['name'], result['avg_time'], 
                             result['avg_snr'], result['error'])
        
        results.print_summary()
        
    except Exception as e:
        print(f"❌ Error loading real data: {e}")


def main():
    """Main benchmark function."""
    print("🚀 SNR Calculator Performance Benchmark")
    print("="*80)
    
    # Run synthetic benchmark
    run_synthetic_benchmark()
    
    # Try real data if available
    brats_path = Path("data/raw/BraTS2021")
    if brats_path.exists():
        # Find first available patient
        patient_dirs = [d for d in brats_path.iterdir() 
                       if d.is_dir() and d.name.startswith("BraTS")]
        
        if patient_dirs:
            patient_id = patient_dirs[0].name
            t1ce_path = patient_dirs[0] / f"{patient_id}_t1ce.nii.gz"
            
            if t1ce_path.exists():
                run_real_data_benchmark(str(t1ce_path))
            else:
                print("\n⚠️ No T1CE file found in BraTS data")
        else:
            print("\n⚠️ No BraTS patient directories found")
    else:
        print("\n⚠️ No BraTS data found - skipping real data benchmark")
        print("💡 Run 'python scripts/generate_mock_data.py' to create test data")


if __name__ == "__main__":
    main()