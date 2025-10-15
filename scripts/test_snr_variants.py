"""Test script to compare Fast vs Detailed SNR calculators."""

import sys
from pathlib import Path
import time

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from mri_quality.application.services.quality_assessment_service import QualityAssessmentService
from mri_quality.domain.config.assessment_config import get_refined_config


def find_test_image():
    """Find a test image."""
    data_dir = project_root / "data" / "raw" / "BraTS2021"
    
    if not data_dir.exists():
        print(f"Error: BraTS data not found at {data_dir}")
        return None, None
    
    # Find first patient
    patient_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    if not patient_dirs:
        print("Error: No patient directories found")
        return None, None
    
    patient_dir = patient_dirs[0]
    
    # Find T1 image
    t1_files = list(patient_dir.glob("*_t1.nii.gz"))
    if not t1_files:
        print("Error: No T1 image found")
        return None, None
    
    return t1_files[0], "T1"


def test_fast_version():
    """Test with Fast SNR calculator (default config)."""
    print("="*70)
    print("TEST 1: Fast Version (FastBrainSNRCalculator)")
    print("="*70)
    
    # Default refined config uses Fast version
    config = get_refined_config()
    
    print(f"\nConfiguration:")
    print(f"  Mode: {config.mode.value}")
    print(f"  Enabled metrics: {len(config.get_enabled_metrics())}")
    
    # Show SNR metrics
    snr_metrics = [m for m in config.get_enabled_metrics() if 'snr' in m.name.lower()]
    print(f"\n  SNR metrics:")
    for m in snr_metrics:
        print(f"    - {m.name}: {m.calculator_class} (enabled={m.enabled})")
    
    service = QualityAssessmentService(config=config)
    
    image_path, modality = find_test_image()
    if image_path is None:
        return None
    
    print(f"\nAssessing {modality} image: {image_path.name}")
    
    start = time.time()
    result = service.assess(image_path, modality=modality)
    elapsed = time.time() - start
    
    print(f"\n{'='*70}")
    print("RESULTS - Fast Version")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.3f}s")
    print(f"Total metrics: {len(result.metrics)}")
    
    # Show SNR metrics
    print(f"\nSNR Metrics:")
    for key, value in result.metrics.items():
        if 'snr' in key.lower():
            print(f"  {key}: {value:.4f}")
    
    print(f"\nSSIM Metrics:")
    for key, value in result.metrics.items():
        if 'ssim' in key.lower():
            print(f"  {key}: {value:.4f}")
    
    return result, elapsed


def test_detailed_version():
    """Test with Detailed SNR calculator."""
    print("\n" + "="*70)
    print("TEST 2: Detailed Version (BrainMaskSNRCalculator)")
    print("="*70)
    
    # Get refined config and enable detailed SNR
    config = get_refined_config()
    
    # Disable fast version, enable detailed version
    config.disable_metric('snr_enhanced_fast')
    config.enable_metric('snr_enhanced_detailed')
    
    print(f"\nConfiguration:")
    print(f"  Mode: {config.mode.value}")
    print(f"  Enabled metrics: {len(config.get_enabled_metrics())}")
    
    # Show SNR metrics
    snr_metrics = [m for m in config.metrics if 'snr' in m.name.lower()]
    print(f"\n  SNR metrics:")
    for m in snr_metrics:
        status = "ENABLED" if m.enabled else "disabled"
        print(f"    - {m.name}: {m.calculator_class} ({status})")
    
    service = QualityAssessmentService(config=config)
    
    image_path, modality = find_test_image()
    if image_path is None:
        return None
    
    print(f"\nAssessing {modality} image: {image_path.name}")
    
    start = time.time()
    result = service.assess(image_path, modality=modality)
    elapsed = time.time() - start
    
    print(f"\n{'='*70}")
    print("RESULTS - Detailed Version")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.3f}s")
    print(f"Total metrics: {len(result.metrics)}")
    
    # Show SNR metrics
    print(f"\nSNR Metrics:")
    for key, value in result.metrics.items():
        if 'snr' in key.lower():
            print(f"  {key}: {value:.4f}")
    
    print(f"\nSSIM Metrics:")
    for key, value in result.metrics.items():
        if 'ssim' in key.lower():
            print(f"  {key}: {value:.4f}")
    
    return result, elapsed


def test_both_versions():
    """Test with both SNR calculators enabled."""
    print("\n" + "="*70)
    print("TEST 3: Both Versions (Fast + Detailed)")
    print("="*70)
    
    # Get refined config and enable both
    config = get_refined_config()
    config.enable_metric('snr_enhanced_fast')
    config.enable_metric('snr_enhanced_detailed')
    
    print(f"\nConfiguration:")
    print(f"  Mode: {config.mode.value}")
    print(f"  Enabled metrics: {len(config.get_enabled_metrics())}")
    
    # Show SNR metrics
    snr_metrics = [m for m in config.metrics if 'snr' in m.name.lower()]
    print(f"\n  SNR metrics:")
    for m in snr_metrics:
        status = "ENABLED" if m.enabled else "disabled"
        print(f"    - {m.name}: {m.calculator_class} ({status})")
    
    service = QualityAssessmentService(config=config)
    
    image_path, modality = find_test_image()
    if image_path is None:
        return None
    
    print(f"\nAssessing {modality} image: {image_path.name}")
    
    start = time.time()
    result = service.assess(image_path, modality=modality)
    elapsed = time.time() - start
    
    print(f"\n{'='*70}")
    print("RESULTS - Both Versions")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.3f}s")
    print(f"Total metrics: {len(result.metrics)}")
    
    # Show all SNR metrics
    print(f"\nSNR Metrics (Comparison):")
    snr_results = {k: v for k, v in result.metrics.items() if 'snr' in k.lower()}
    for key in sorted(snr_results.keys()):
        print(f"  {key}: {snr_results[key]:.4f}")
    
    # Calculate difference
    if 'snr_enhanced_fast' in snr_results and 'snr_enhanced_detailed' in snr_results:
        fast_val = snr_results['snr_enhanced_fast']
        detailed_val = snr_results['snr_enhanced_detailed']
        diff = abs(fast_val - detailed_val)
        diff_pct = (diff / detailed_val) * 100 if detailed_val > 0 else 0
        
        print(f"\n  Difference:")
        print(f"    Absolute: {diff:.4f}")
        print(f"    Percentage: {diff_pct:.2f}%")
    
    return result, elapsed


def compare_results(fast_result, fast_time, detailed_result, detailed_time):
    """Compare Fast vs Detailed results."""
    print("\n" + "="*70)
    print("COMPARISON: Fast vs Detailed")
    print("="*70)
    
    print(f"\nPerformance:")
    print(f"  Fast version:     {fast_time:.3f}s")
    print(f"  Detailed version: {detailed_time:.3f}s")
    speedup = detailed_time / fast_time
    print(f"  Speedup:          {speedup:.2f}x faster")
    
    # Compare SNR values
    print(f"\nSNR Values:")
    
    fast_snr = None
    detailed_snr = None
    
    for key, value in fast_result.metrics.items():
        if 'snr_enhanced' in key:
            fast_snr = value
            print(f"  Fast:     {value:.4f}")
    
    for key, value in detailed_result.metrics.items():
        if 'snr_enhanced' in key:
            detailed_snr = value
            print(f"  Detailed: {value:.4f}")
    
    if fast_snr and detailed_snr:
        diff = abs(fast_snr - detailed_snr)
        diff_pct = (diff / detailed_snr) * 100
        print(f"\n  Difference: {diff:.4f} ({diff_pct:.2f}%)")
        
        if diff_pct < 10:
            print(f"  ✓ Values are very close (<10% difference)")
        elif diff_pct < 20:
            print(f"  ⚠ Moderate difference (10-20%)")
        else:
            print(f"  ⚠️ Significant difference (>20%)")
    
    print(f"\nRecommendation:")
    if speedup > 1.5 and (not fast_snr or not detailed_snr or abs(fast_snr - detailed_snr) / detailed_snr < 0.2):
        print(f"  ✓ Use Fast version for production (good speed/accuracy trade-off)")
    else:
        print(f"  → Consider Detailed version if accuracy is critical")


def main():
    """Run all tests."""
    print("="*70)
    print("SNR Calculator Variants - Comparison Test")
    print("="*70)
    
    # Test 1: Fast version
    fast_result, fast_time = test_fast_version()
    if fast_result is None:
        return 1
    
    # Test 2: Detailed version
    detailed_result, detailed_time = test_detailed_version()
    if detailed_result is None:
        return 1
    
    # Test 3: Both versions
    both_result, both_time = test_both_versions()
    
    # Comparison
    compare_results(fast_result, fast_time, detailed_result, detailed_time)
    
    print("\n" + "="*70)
    print("All tests complete!")
    print("="*70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())