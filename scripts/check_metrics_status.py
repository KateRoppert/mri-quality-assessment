#!/usr/bin/env python
"""Check current status of implemented metrics."""

import sys
from pathlib import Path
import importlib.util

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")


def check_file_exists(file_path: Path) -> bool:
    """Check if file exists and is readable."""
    return file_path.exists() and file_path.is_file()


def check_calculator_import(module_name: str, class_name: str) -> bool:
    """Try to import and instantiate calculator."""
    try:
        module = importlib.import_module(f"mri_quality.domain.metrics.{module_name}")
        calc_class = getattr(module, class_name)
        calculator = calc_class()  # Try to instantiate
        return True, calculator.name  # Используем .name вместо .metric_name
    except Exception as e:
        return False, str(e)


def main():
    """Check status of all metrics."""
    print("🔍 Checking Metrics Implementation Status")
    print("=" * 60)
    
    # Check base structure
    base_path = project_root / "src" / "mri_quality" / "domain" / "metrics"
    print(f"\n📁 Base metrics path: {base_path}")
    print(f"   {'✅' if base_path.exists() else '❌'} Directory exists")
    
    # Expected calculators from Stage 2.1
    expected_calculators = [
        ("snr_calculator", "OptimizedSNRCalculator", "Optimized SNR calculation"),
        ("snr_calculator", "GlobalSNRCalculator", "Global SNR calculation"),
        ("entropy_calculator", "EntropyCalculator", "Image entropy calculation"),
        ("gradient_sharpness_calculator", "GradientSharpnessCalculator", "Gradient-based sharpness"),
        ("intensity_uniformity_calculator", "IntensityUniformityCalculator", "Intensity uniformity"),
        ("inter_slice_correlation_calculator", "InterSliceCorrelationCalculator", "Inter-slice correlation"),
        ("noise_level_calculator", "NoiseLevelCalculator", "Background noise estimation"),
        ("contrast_index_calculator", "ContrastIndexCalculator", "Contrast index calculation"),
    ]
    
    print(f"\n📊 Stage 2.1 Express Metrics Status:")
    print("-" * 50)
    
    implemented = 0
    total = len(expected_calculators)
    
    for module_name, class_name, description in expected_calculators:
        file_path = base_path / f"{module_name}.py"
        file_exists = check_file_exists(file_path)
        
        if file_exists:
            can_import, result = check_calculator_import(module_name, class_name)
            if can_import:
                print(f"✅ {class_name:<25} - {description}")
                implemented += 1
            else:
                print(f"⚠️  {class_name:<25} - File exists but import failed: {result}")
        else:
            print(f"❌ {class_name:<25} - File missing: {file_path.name}")
    
    print(f"\n📈 Implementation Progress:")
    print(f"   Implemented: {implemented}/{total} ({implemented/total*100:.1f}%)")
    
    # Check supporting files
    print(f"\n🔧 Supporting Files:")
    supporting_files = [
        ("base.py", "Base calculator class"),
        ("__init__.py", "Package initialization"),
    ]
    
    for filename, description in supporting_files:
        file_path = base_path / filename
        exists = check_file_exists(file_path)
        print(f"   {'✅' if exists else '❌'} {filename:<15} - {description}")
    
    # Check if ready for Stage 2.2
    print(f"\n🎯 Readiness for Stage 2.2 (Refined Metrics):")
    
    required_for_2_2 = ["OptimizedSNRCalculator", "EntropyCalculator"]
    ready_metrics = [calc for module, calc, desc in expected_calculators 
                    if check_calculator_import(module, calc)[0]]
    
    has_required = all(req in [calc for _, calc, _ in expected_calculators 
                              if check_calculator_import(_[0] if isinstance(_, tuple) else _, calc)[0]] 
                      for req in required_for_2_2)
    
    if implemented >= 4:  # Minimum viable express metrics
        print(f"   ✅ Ready to proceed to Stage 2.2!")
        print(f"   📋 Have {implemented} express metrics implemented")
        print(f"   🚀 Can start refined metrics development")
    else:
        print(f"   ⚠️  Need at least 4 express metrics before Stage 2.2")
        print(f"   📋 Currently have {implemented} implemented")
        print(f"   🔧 Focus on completing express metrics first")
    
    print(f"\n💡 Recommendations:")
    if implemented == total:
        print(f"   🎉 All Stage 2.1 metrics implemented!")
        print(f"   ➡️  Run updated test_optimized_pipeline.py")
        print(f"   ➡️  Ready for Stage 2.2 planning")
    elif implemented >= 6:
        print(f"   👍 Most metrics implemented, finish remaining ones")
        print(f"   🧪 Test current implementation with updated pipeline")
    elif implemented >= 4:
        print(f"   ⚡ Core express metrics ready")
        print(f"   🔄 Test express pipeline performance")
        print(f"   📝 Plan Stage 2.2 implementation")
    else:
        print(f"   🔧 Focus on implementing core express metrics first")
        print(f"   🎯 Priority: OptimizedSNRCalculator, EntropyCalculator")


if __name__ == "__main__":
    main()