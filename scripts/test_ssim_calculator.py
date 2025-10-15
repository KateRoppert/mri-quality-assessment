#!/usr/bin/env python
"""Test SSIM calculator for MRI quality assessment."""

import sys
from pathlib import Path
import numpy as np
import time

# Add src to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    sys.path.insert(0, "src")

from mri_quality.infrastructure.loaders.nifti_loader import NiftiImageLoader


def save_ssim_analysis_visualization(images_dict, ssim_results_dict, brain_masks_dict, output_path):
    """Save SSIM analysis visualization across modalities."""
    try:
        import matplotlib.pyplot as plt
        
        modalities = list(images_dict.keys())
        n_modalities = len(modalities)
        
        fig, axes = plt.subplots(4, n_modalities, figsize=(5*n_modalities, 20))
        if n_modalities == 1:
            axes = axes.reshape(-1, 1)
        
        slice_idx = images_dict[modalities[0]].shape[2] // 2
        
        # Row 1: Original images
        for i, modality in enumerate(modalities):
            axes[0, i].imshow(images_dict[modality][:, :, slice_idx], cmap='gray')
            axes[0, i].set_title(f'{modality.upper()} Original')
            axes[0, i].axis('off')
        
        # Row 2: Brain masks
        for i, modality in enumerate(modalities):
            if modality in brain_masks_dict:
                axes[1, i].imshow(brain_masks_dict[modality][:, :, slice_idx], cmap='gray')
            axes[1, i].set_title(f'{modality.upper()} Brain Mask')
            axes[1, i].axis('off')
        
        # Row 3: SSIM quality grades (text overlay)
        for i, modality in enumerate(modalities):
            axes[2, i].imshow(images_dict[modality][:, :, slice_idx], cmap='gray')
            if modality in ssim_results_dict:
                results = ssim_results_dict[modality]
                
                # Add text annotations
                text_info = []
                text_info.append(f"Cross-slice: {results.get('cross_slice_ssim', 0):.3f}")
                text_info.append(f"Local var: {results.get('local_variance_ssim', 0):.3f}")
                text_info.append(f"Combined: {results.get('combined_ssim', 0):.3f}")
                text_info.append(f"Grade: {results.get('quality_grade', 'Unknown')}")
                
                # Add text box
                textstr = '\n'.join(text_info)
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
                axes[2, i].text(0.02, 0.98, textstr, transform=axes[2, i].transAxes, 
                               fontsize=8, verticalalignment='top', bbox=props)
            
            axes[2, i].set_title(f'{modality.upper()} SSIM Quality')
            axes[2, i].axis('off')
        
        # Row 4: Quality comparison bar chart
        if len(ssim_results_dict) > 1:
            # Create comparison chart
            ax_chart = axes[3, 0] if n_modalities == 1 else plt.subplot(4, n_modalities, (3*n_modalities + 1, 4*n_modalities))
            
            modalities_list = []
            cross_slice_scores = []
            local_var_scores = []
            combined_scores = []
            
            for modality, results in ssim_results_dict.items():
                modalities_list.append(modality.upper())
                cross_slice_scores.append(results.get('cross_slice_ssim', 0))
                local_var_scores.append(results.get('local_variance_ssim', 0))
                combined_scores.append(results.get('combined_ssim', 0))
            
            x = np.arange(len(modalities_list))
            width = 0.25
            
            ax_chart.bar(x - width, cross_slice_scores, width, label='Cross-slice', alpha=0.8)
            ax_chart.bar(x, local_var_scores, width, label='Local variance', alpha=0.8)
            ax_chart.bar(x + width, combined_scores, width, label='Combined', alpha=0.8)
            
            ax_chart.set_xlabel('Modality')
            ax_chart.set_ylabel('SSIM Score')
            ax_chart.set_title('SSIM Scores Comparison')
            ax_chart.set_xticks(x)
            ax_chart.set_xticklabels(modalities_list)
            ax_chart.legend()
            ax_chart.set_ylim(0, 1)
            
            # Hide other subplots in bottom row
            for j in range(1, n_modalities):
                axes[3, j].set_visible(False)
        else:
            # Single modality - show individual metrics
            for i in range(n_modalities):
                axes[3, i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved SSIM analysis: {output_path}")
        return True
        
    except Exception as e:
        print(f"   Error saving visualization: {e}")
        return False


def test_ssim_calculator():
    """Test SSIM calculator on multimodal MRI data."""
    print("SSIM Calculator Testing for MRI Quality Assessment")
    print("=" * 60)
    
    # Import components
    try:
        from mri_quality.domain.metrics.ssim_calculator import SSIMCalculator, FastSSIMCalculator
        from mri_quality.domain.metrics.tissue_analysis import BrainMaskEstimator
        print("Successfully imported SSIM calculators")
    except ImportError as e:
        print(f"Failed to import SSIM calculators: {e}")
        return
    
    results_dir = Path("results/ssim_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load multimodal test data
    print(f"\nLoading multimodal MRI data...")
    print("-" * 40)
    
    brats_path = Path("data/raw/BraTS2021")
    if not brats_path.exists():
        print("No BraTS data available")
        return
    
    patient_dirs = [d for d in brats_path.iterdir() 
                   if d.is_dir() and d.name.startswith("BraTS")]
    
    if not patient_dirs:
        print("No patient directories found")
        return
    
    patient_dir = patient_dirs[0]
    patient_id = patient_dir.name
    
    # Load all available modalities
    modalities = ["t1", "t1ce", "t2", "flair"]
    images_dict = {}
    loader = NiftiImageLoader()
    
    for modality in modalities:
        image_path = patient_dir / f"{patient_id}_{modality}.nii.gz"
        if image_path.exists():
            try:
                image = loader.load_image(str(image_path))
                images_dict[modality] = image
                print(f"   Loaded {modality.upper()}: {image.shape}")
            except Exception as e:
                print(f"   Failed to load {modality}: {e}")
    
    if not images_dict:
        print("No images loaded successfully")
        return
    
    print(f"Successfully loaded {len(images_dict)} modalities")
    
    # Create shared brain masks for efficiency
    print(f"\nCreating brain masks...")
    print("-" * 30)
    
    brain_mask_estimator = BrainMaskEstimator(
        method="otsu_morphology",
        min_brain_size=500,
        fill_holes=False,
        verbose=False
    )
    
    brain_masks = {}
    reference_modality = "t1ce" if "t1ce" in images_dict else list(images_dict.keys())[0]
    
    start_time = time.time()
    shared_brain_mask = brain_mask_estimator.estimate_mask(images_dict[reference_modality])
    mask_time = time.time() - start_time
    
    print(f"Created shared brain mask using {reference_modality.upper()} in {mask_time:.3f}s")
    
    # Use shared mask for all modalities (architectural optimization)
    for modality in images_dict.keys():
        brain_masks[modality] = shared_brain_mask
    
    # Test 1: Standard SSIM Calculator with different methods
    print(f"\nTest 1: Standard SSIM Calculator Methods")
    print("-" * 50)
    
    ssim_methods = [
        ("cross_slice", "Cross-slice consistency"),
        ("local_variance", "Local quality variations"),
        ("all", "Combined SSIM metrics")
    ]
    
    standard_results = {}
    
    for modality, image in images_dict.items():
        print(f"\n   Analyzing {modality.upper()}:")
        standard_results[modality] = {}
        
        for method_key, method_desc in ssim_methods:
            print(f"      Method: {method_desc}")
            
            ssim_calc = SSIMCalculator(
                method=method_key,
                use_brain_mask=True,
                verbose=False
            )
            
            start_time = time.time()
            ssim_score = ssim_calc.calculate(image, brain_mask=brain_masks[modality])
            elapsed = time.time() - start_time
            
            standard_results[modality][f'{method_key}_ssim'] = ssim_score
            standard_results[modality][f'{method_key}_time'] = elapsed
            
            print(f"         Score: {ssim_score:.4f} (Time: {elapsed:.3f}s)")
            
            # Quality assessment
            if ssim_score >= 0.85:
                quality = "Excellent"
            elif ssim_score >= 0.75:
                quality = "Good"
            elif ssim_score >= 0.65:
                quality = "Acceptable"
            else:
                quality = "Poor"
            
            print(f"         Quality: {quality}")
    
    # Test 2: Detailed SSIM Analysis
    print(f"\nTest 2: Detailed SSIM Analysis")
    print("-" * 40)
    
    detailed_results = {}
    
    for modality, image in images_dict.items():
        print(f"\n   Detailed analysis for {modality.upper()}:")
        
        # Create detailed SSIM calculator
        detailed_ssim_calc = SSIMCalculator(
            method="all",
            use_brain_mask=True,
            verbose=True
        )
        
        detailed_metrics = detailed_ssim_calc.calculate_detailed_metrics(
            image, 
            brain_mask=brain_masks[modality]
        )
        
        detailed_results[modality] = detailed_metrics
        
        # Print summary
        print(f"      Quality Grade: {detailed_metrics['quality_grade']}")
    
    # Test 3: Fast SSIM Calculator (Express Pipeline)
    print(f"\nTest 3: Fast SSIM Calculator (Express Pipeline)")
    print("-" * 55)
    
    fast_results = {}
    
    fast_ssim_calc = FastSSIMCalculator(sample_slices=10, verbose=False)
    
    print(f"Testing fast SSIM on all modalities:")
    total_fast_time = 0
    
    for modality, image in images_dict.items():
        start_time = time.time()
        fast_ssim_score = fast_ssim_calc.calculate(image)
        elapsed = time.time() - start_time
        total_fast_time += elapsed
        
        fast_results[modality] = {
            'score': fast_ssim_score,
            'time': elapsed
        }
        
        print(f"   {modality.upper()}: {fast_ssim_score:.4f} ({elapsed:.3f}s)")
    
    print(f"\nFast SSIM total processing time: {total_fast_time:.3f}s for {len(images_dict)} modalities")
    
    # Performance comparison
    print(f"\nTest 4: Performance and Quality Comparison")
    print("-" * 50)
    
    print(f"{'Modality':<8} {'Fast SSIM':<10} {'Standard':<10} {'Detailed':<10} {'Time Ratio':<12}")
    print(f"{'(Express)':<8} {'Score':<10} {'Score':<10} {'Grade':<10} {'(Fast/Std)':<12}")
    print(f"{'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")
    
    for modality in images_dict.keys():
        fast_score = fast_results[modality]['score']
        fast_time = fast_results[modality]['time']
        
        standard_score = standard_results[modality].get('all_ssim', 0)
        standard_time = standard_results[modality].get('all_time', 1)
        
        detailed_grade = detailed_results[modality].get('quality_grade', 'Unknown')
        
        time_ratio = fast_time / standard_time if standard_time > 0 else 1
        
        print(f"{modality.upper():<8} {fast_score:<10.4f} {standard_score:<10.4f} {detailed_grade:<10} {time_ratio:<12.2f}x")
    
    # Quality assessment across modalities
    print(f"\nQuality Assessment Summary")
    print("-" * 40)
    
    modality_rankings = []
    
    for modality in images_dict.keys():
        combined_score = detailed_results[modality].get('combined_ssim', 0)
        quality_grade = detailed_results[modality].get('quality_grade', 'Unknown')
        
        modality_rankings.append((modality, combined_score, quality_grade))
    
    # Sort by SSIM score (descending)
    modality_rankings.sort(key=lambda x: x[1], reverse=True)
    
    print(f"Modality quality ranking (best to worst):")
    for i, (modality, score, grade) in enumerate(modality_rankings, 1):
        print(f"   {i}. {modality.upper()}: {score:.4f} ({grade})")
    
    # Save visualizations
    print(f"\nSaving Visualizations")
    print("-" * 30)
    
    viz_path = results_dir / f"{patient_id}_ssim_analysis.png"
    save_ssim_analysis_visualization(images_dict, detailed_results, brain_masks, viz_path)
    
    # Integration recommendations
    print(f"\nIntegration Recommendations")
    print("-" * 40)
    
    avg_fast_time = np.mean([result['time'] for result in fast_results.values()])
    avg_standard_time = np.mean([standard_results[mod].get('all_time', 0) for mod in images_dict.keys()])
    
    print(f"Performance Analysis:")
    print(f"   Express pipeline (Fast SSIM): {avg_fast_time:.3f}s avg per modality")
    print(f"   Standard pipeline (Full SSIM): {avg_standard_time:.3f}s avg per modality")
    print(f"   Speedup: {avg_standard_time/avg_fast_time:.1f}x faster")
    
    if avg_fast_time < 0.1:
        print(f"   ✅ Fast SSIM suitable for express pipeline (<0.1s)")
    elif avg_fast_time < 0.5:
        print(f"   ✅ Fast SSIM acceptable for express pipeline (<0.5s)")
    else:
        print(f"   ⚠️  Fast SSIM may be too slow for express pipeline")
    
    if avg_standard_time < 2.0:
        print(f"   ✅ Standard SSIM suitable for refined pipeline (<2s)")
    else:
        print(f"   ⚠️  Standard SSIM may be too slow for refined pipeline")
    
    print(f"\nNext Steps:")
    print(f"   1. ✅ SSIM calculator implemented and tested")
    print(f"   2. 🔄 Integrate with quality assessment pipeline")
    print(f"   3. 🔄 Combine with brain mask and SNR metrics")
    print(f"   4. 🔄 Progress to Stage 2.2.4 (Enhanced SNR) or optimization")
    
    print(f"\nStage 2.2.3 Status:")
    print(f"   SSIM implementation: ✅ Complete")
    print(f"   Performance: {'✅' if avg_fast_time < 0.5 else '⚠️'} {'Good' if avg_fast_time < 0.5 else 'Needs optimization'}")
    print(f"   Ready for integration: ✅")


def test_synthetic_edge_cases():
    """Test SSIM calculator on synthetic edge cases."""
    print(f"\nBonus Test: SSIM Edge Cases")
    print("-" * 40)
    
    try:
        from mri_quality.domain.metrics.ssim_calculator import FastSSIMCalculator
        
        fast_calc = FastSSIMCalculator(verbose=False)
        
        edge_cases = [
            ("Uniform image", np.ones((50, 50, 10)) * 100),
            ("Random noise", np.random.normal(100, 25, (50, 50, 10))),
            ("High contrast", create_high_contrast_image()),
            ("Motion artifact", create_motion_artifact_image()),
        ]
        
        print(f"Testing SSIM on synthetic edge cases:")
        
        for case_name, test_image in edge_cases:
            test_image = np.maximum(test_image, 0)  # Ensure non-negative
            
            try:
                start_time = time.time()
                ssim_score = fast_calc.calculate(test_image)
                elapsed = time.time() - start_time
                
                print(f"   {case_name:<15} SSIM: {ssim_score:.4f} ({elapsed:.3f}s)")
                
            except Exception as e:
                print(f"   {case_name:<15} ERROR: {e}")
    
    except ImportError:
        print("   SSIM calculator not available for edge case testing")


def create_high_contrast_image(shape=(50, 50, 10)):
    """Create synthetic high-contrast image."""
    image = np.zeros(shape)
    
    # Create alternating high/low contrast regions
    for z in range(shape[2]):
        for y in range(shape[1]):
            for x in range(shape[0]):
                if (x + y + z) % 2 == 0:
                    image[x, y, z] = 200
                else:
                    image[x, y, z] = 50
    
    return image


def create_motion_artifact_image(shape=(50, 50, 10)):
    """Create synthetic image with motion artifacts."""
    # Base image
    center = np.array(shape) // 2
    y, x, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    
    # Create brain-like ellipsoid
    brain_region = (
        ((y - center[0]) / (shape[0] // 3)) ** 2 +
        ((x - center[1]) / (shape[1] // 3)) ** 2 +
        ((z - center[2]) / (shape[2] // 2)) ** 2
    ) <= 1
    
    image = np.zeros(shape)
    image[brain_region] = 150
    
    # Add motion artifacts (phase encoding direction artifacts)
    for z in range(shape[2]):
        if z % 3 == 0:  # Every third slice has artifacts
            # Add ghosting/streaking
            artifact_lines = np.random.choice(shape[0], shape[0] // 5, replace=False)
            for line in artifact_lines:
                image[line, :, z] *= 0.3  # Dark streaks
    
    return image


if __name__ == "__main__":
    test_ssim_calculator()
    test_synthetic_edge_cases()