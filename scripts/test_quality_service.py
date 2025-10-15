"""Comprehensive test script for Quality Assessment Service.

Tests the complete quality assessment pipeline including:
- Express and refined modes
- All modalities (T1, T2, FLAIR, T1CE)
- Batch processing
- Result export (JSON, CSV)
- Performance benchmarking
"""

import sys
from pathlib import Path
import time
import numpy as np

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from mri_quality.application.services.quality_assessment_service import (
    QualityAssessmentService,
    assess_quality,
    assess_quality_batch,
)
from mri_quality.domain.config.assessment_config import (
    get_express_config,
    get_refined_config,
    get_research_config,
)
from mri_quality.domain.models.quality_result import QualityAssessmentResultCollection


def find_brats_data():
    """Find BraTS data files."""
    data_dir = project_root / "data" / "raw" / "BraTS2021"
    
    if not data_dir.exists():
        print(f"BraTS data directory not found: {data_dir}")
        return None
    
    # Find first patient directory
    patient_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not patient_dirs:
        print("No patient directories found in BraTS2021")
        return None
    
    patient_dir = patient_dirs[0]
    print(f"Using patient data: {patient_dir.name}")
    
    # Find modality files
    files = {
        'T1': None,
        'T2': None,
        'FLAIR': None,
        'T1CE': None,
    }
    
    for modality in files.keys():
        # BraTS naming: BraTS2021_XXXXX_t1.nii.gz, etc.
        modality_lower = modality.lower()
        pattern = f"*_{modality_lower}.nii.gz"
        
        matches = list(patient_dir.glob(pattern))
        if matches:
            files[modality] = matches[0]
            print(f"  Found {modality}: {matches[0].name}")
    
    return files


def test_express_mode(image_path, modality):
    """Test express mode on a single image."""
    print(f"\n{'='*60}")
    print(f"Test 1: Express Mode - {modality}")
    print(f"{'='*60}")
    
    service = QualityAssessmentService(mode='express')
    print(f"Service initialized: {service}")
    print(service.summary())
    
    print(f"\nAssessing {modality} image...")
    result = service.assess(image_path, modality=modality)
    
    print(f"\n{result.summary()}")
    
    # Check performance
    if result.execution_time > 2.0:
        print(f"\n⚠️  WARNING: Express mode took {result.execution_time:.2f}s (target: <2s)")
    else:
        print(f"\n✓ Performance OK: {result.execution_time:.2f}s < 2s")
    
    return result


def test_refined_mode(image_path, modality):
    """Test refined mode on a single image."""
    print(f"\n{'='*60}")
    print(f"Test 2: Refined Mode - {modality}")
    print(f"{'='*60}")
    
    service = QualityAssessmentService(mode='refined')
    print(f"Service initialized: {service}")
    print(service.summary())
    
    print(f"\nAssessing {modality} image...")
    result = service.assess(image_path, modality=modality)
    
    print(f"\n{result.summary()}")
    
    # Check performance
    if result.execution_time > 5.0:
        print(f"\n⚠️  WARNING: Refined mode took {result.execution_time:.2f}s (target: <5s)")
    else:
        print(f"\n✓ Performance OK: {result.execution_time:.2f}s < 5s")
    
    # Compare with express
    express_metrics = result.get_express_metrics()
    refined_metrics = result.get_refined_metrics()
    
    print(f"\nMetrics breakdown:")
    print(f"  Express metrics: {len(express_metrics)}")
    print(f"  Refined-only metrics: {len(refined_metrics)}")
    
    return result


def test_all_modalities(files):
    """Test express mode on all available modalities."""
    print(f"\n{'='*60}")
    print(f"Test 3: All Modalities Comparison (Express Mode)")
    print(f"{'='*60}")
    
    service = QualityAssessmentService(mode='express')
    results = []
    
    for modality, filepath in files.items():
        if filepath is None:
            print(f"\nSkipping {modality}: file not found")
            continue
        
        print(f"\nAssessing {modality}...")
        result = service.assess(filepath, modality=modality)
        results.append(result)
        
        print(f"  Time: {result.execution_time:.3f}s")
        print(f"  Metrics computed: {len(result.metrics)}")
        print(f"  Warnings: {len(result.warnings)}")
    
    # Compare metrics across modalities
    print(f"\n{'='*60}")
    print("Metrics Comparison Across Modalities")
    print(f"{'='*60}")
    
    if results:
        # Get common metrics
        metric_names = set(results[0].metrics.keys())
        for r in results[1:]:
            metric_names &= set(r.metrics.keys())
        
        metric_names = sorted(metric_names)
        
        print(f"\n{'Metric':<25} ", end="")
        for r in results:
            print(f"{r.modality:>12}", end="")
        print()
        print("-" * (25 + 12 * len(results)))
        
        for metric_name in metric_names:
            print(f"{metric_name:<25} ", end="")
            for r in results:
                value = r.get_metric(metric_name)
                if value is not None:
                    print(f"{value:>12.4f}", end="")
                else:
                    print(f"{'N/A':>12}", end="")
            print()
    
    return results


def test_batch_processing(files):
    """Test batch processing on multiple images."""
    print(f"\n{'='*60}")
    print(f"Test 4: Batch Processing")
    print(f"{'='*60}")
    
    # Prepare batch
    images = []
    modalities = []
    metadata_list = []
    
    for modality, filepath in files.items():
        if filepath is not None:
            images.append(filepath)
            modalities.append(modality)
            metadata_list.append({'patient_id': filepath.parent.name, 'file': filepath.name})
    
    if not images:
        print("No images available for batch processing")
        return None
    
    print(f"Processing batch of {len(images)} images...")
    
    start_time = time.time()
    collection = assess_quality_batch(images, modalities, mode='express')
    batch_time = time.time() - start_time
    
    print(f"\nBatch processing complete:")
    print(f"  Total time: {batch_time:.2f}s")
    print(f"  Average per image: {batch_time/len(images):.2f}s")
    print(f"  Successful assessments: {len(collection)}/{len(images)}")
    
    print(f"\n{collection.summary()}")
    
    return collection


def test_result_export(result, collection, output_dir):
    """Test result export in various formats."""
    print(f"\n{'='*60}")
    print(f"Test 5: Result Export")
    print(f"{'='*60}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export single result
    print("\nExporting single result...")
    
    # JSON
    json_path = output_dir / "single_result.json"
    result.to_json(json_path)
    print(f"  ✓ JSON: {json_path}")
    
    # Dict
    result_dict = result.to_dict()
    print(f"  ✓ Dict: {len(result_dict)} keys")
    
    # CSV row
    csv_row = result.to_csv_row()
    print(f"  ✓ CSV row: {len(csv_row)} columns")
    
    # Export collection
    if collection is not None and len(collection) > 0:
        print("\nExporting collection...")
        
        # JSON
        collection_json = output_dir / "collection.json"
        collection.to_json(collection_json)
        print(f"  ✓ Collection JSON: {collection_json}")
        
        # CSV
        collection_csv = output_dir / "collection.csv"
        collection.to_csv(collection_csv)
        print(f"  ✓ Collection CSV: {collection_csv}")
        
        # Try pandas if available
        try:
            df = collection.get_metrics_dataframe()
            print(f"  ✓ DataFrame: {df.shape}")
            print(f"\nDataFrame preview:")
            print(df[['modality', 'mode', 'execution_time']].to_string())
        except ImportError:
            print("  ⓘ pandas not available (optional)")
    
    print(f"\nAll results saved to: {output_dir}")


def test_convenience_functions(image_path, modality):
    """Test convenience functions."""
    print(f"\n{'='*60}")
    print(f"Test 6: Convenience Functions")
    print(f"{'='*60}")
    
    print("\nTesting assess_quality() shortcut...")
    result = assess_quality(image_path, modality=modality, mode='express')
    print(f"  ✓ Result: {result}")
    print(f"  ✓ Execution time: {result.execution_time:.3f}s")
    
    return result


def test_performance_benchmark(image_path, modality):
    """Benchmark performance across multiple runs."""
    print(f"\n{'='*60}")
    print(f"Test 7: Performance Benchmark")
    print(f"{'='*60}")
    
    n_runs = 5
    
    # Express mode
    print(f"\nBenchmarking Express mode ({n_runs} runs)...")
    service_express = QualityAssessmentService(mode='express')
    
    times_express = []
    for i in range(n_runs):
        result = service_express.assess(image_path, modality=modality)
        times_express.append(result.execution_time)
        print(f"  Run {i+1}: {result.execution_time:.3f}s")
    
    print(f"\nExpress mode statistics:")
    print(f"  Mean: {np.mean(times_express):.3f}s")
    print(f"  Std:  {np.std(times_express):.3f}s")
    print(f"  Min:  {np.min(times_express):.3f}s")
    print(f"  Max:  {np.max(times_express):.3f}s")
    
    if np.mean(times_express) < 2.0:
        print(f"  ✓ Target met: {np.mean(times_express):.3f}s < 2s")
    else:
        print(f"  ⚠️  Target missed: {np.mean(times_express):.3f}s > 2s")
    
    # Refined mode
    print(f"\nBenchmarking Refined mode ({n_runs} runs)...")
    service_refined = QualityAssessmentService(mode='refined')
    
    times_refined = []
    for i in range(n_runs):
        result = service_refined.assess(image_path, modality=modality)
        times_refined.append(result.execution_time)
        print(f"  Run {i+1}: {result.execution_time:.3f}s")
    
    print(f"\nRefined mode statistics:")
    print(f"  Mean: {np.mean(times_refined):.3f}s")
    print(f"  Std:  {np.std(times_refined):.3f}s")
    print(f"  Min:  {np.min(times_refined):.3f}s")
    print(f"  Max:  {np.max(times_refined):.3f}s")
    
    if np.mean(times_refined) < 5.0:
        print(f"  ✓ Target met: {np.mean(times_refined):.3f}s < 5s")
    else:
        print(f"  ⚠️  Target missed: {np.mean(times_refined):.3f}s > 5s")


def main():
    """Run all tests."""
    print("="*60)
    print("Quality Assessment Service - Comprehensive Test Suite")
    print("="*60)
    
    # Find data
    files = find_brats_data()
    if files is None or all(f is None for f in files.values()):
        print("\nError: No BraTS data found")
        return
    
    # Get first available modality for detailed tests
    test_modality = None
    test_file = None
    for modality, filepath in files.items():
        if filepath is not None:
            test_modality = modality
            test_file = filepath
            break
    
    if test_file is None:
        print("\nError: No valid image file found")
        return
    
    # Run tests
    try:
        # Test 1: Express mode
        result_express = test_express_mode(test_file, test_modality)
        
        # Test 2: Refined mode
        result_refined = test_refined_mode(test_file, test_modality)
        
        # Test 3: All modalities
        modality_results = test_all_modalities(files)
        
        # Test 4: Batch processing
        collection = test_batch_processing(files)
        
        # Test 5: Export
        output_dir = project_root / "results" / "quality_service_tests"
        test_result_export(result_express, collection, output_dir)
        
        # Test 6: Convenience functions
        test_convenience_functions(test_file, test_modality)
        
        # Test 7: Performance benchmark
        test_performance_benchmark(test_file, test_modality)
        
        # Final summary
        print(f"\n{'='*60}")
        print("Test Suite Complete")
        print(f"{'='*60}")
        print("✓ All tests passed successfully")
        print(f"\nResults saved to: {output_dir}")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())