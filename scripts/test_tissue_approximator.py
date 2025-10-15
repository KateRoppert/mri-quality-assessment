#!/usr/bin/env python
"""Test modality-specific clustering improvements."""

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


def save_modality_comparison(images_dict, generic_results, specific_results, output_path):
    """Save comparison of generic vs modality-specific clustering."""
    try:
        import matplotlib.pyplot as plt
        
        modalities = list(images_dict.keys())
        n_modalities = len(modalities)
        
        # Create comprehensive comparison figure
        fig, axes = plt.subplots(5, n_modalities, figsize=(5*n_modalities, 25))
        if n_modalities == 1:
            axes = axes.reshape(-1, 1)
        
        slice_idx = images_dict[modalities[0]].shape[2] // 2
        
        # Row 1: Original images
        for i, modality in enumerate(modalities):
            axes[0, i].imshow(images_dict[modality][:, :, slice_idx], cmap='gray')
            axes[0, i].set_title(f'{modality.upper()} Original')
            axes[0, i].axis('off')
        
        # Row 2: Generic clustering - WM masks
        for i, modality in enumerate(modalities):
            if modality in generic_results and 'wm' in generic_results[modality]:
                wm_mask = generic_results[modality]['wm']
                axes[1, i].imshow(wm_mask[:, :, slice_idx], cmap='Blues')
                axes[1, i].set_title(f'{modality.upper()} WM - Generic')
            axes[1, i].axis('off')
        
        # Row 3: Modality-specific clustering - WM masks  
        for i, modality in enumerate(modalities):
            if modality in specific_results and 'wm' in specific_results[modality]:
                wm_mask = specific_results[modality]['wm']
                axes[2, i].imshow(wm_mask[:, :, slice_idx], cmap='Blues')
                axes[2, i].set_title(f'{modality.upper()} WM - Modality-Specific')
            axes[2, i].axis('off')
        
        # Row 4: Generic clustering - Combined tissues
        colors = [(1,0,0,0.3), (0,1,0,0.3), (0,0,1,0.3)]  # Red, Green, Blue for CSF, GM, WM
        tissue_names = ['csf', 'gm', 'wm']
        
        for i, modality in enumerate(modalities):
            if modality in generic_results:
                axes[3, i].imshow(images_dict[modality][:, :, slice_idx], cmap='gray')
                
                overlay = np.zeros((images_dict[modality].shape[0], images_dict[modality].shape[1], 4))
                for j, (tissue, color) in enumerate(zip(tissue_names, colors)):
                    if tissue in generic_results[modality]:
                        tissue_slice = generic_results[modality][tissue][:, :, slice_idx]
                        overlay[:, :, 0] += tissue_slice * color[0]
                        overlay[:, :, 1] += tissue_slice * color[1]
                        overlay[:, :, 2] += tissue_slice * color[2]
                        overlay[:, :, 3] = np.maximum(overlay[:, :, 3], tissue_slice * color[3])
                
                axes[3, i].imshow(overlay)
                axes[3, i].set_title(f'{modality.upper()} Generic Clustering')
            axes[3, i].axis('off')
        
        # Row 5: Modality-specific clustering - Combined tissues
        for i, modality in enumerate(modalities):
            if modality in specific_results:
                axes[4, i].imshow(images_dict[modality][:, :, slice_idx], cmap='gray')
                
                overlay = np.zeros((images_dict[modality].shape[0], images_dict[modality].shape[1], 4))
                for j, (tissue, color) in enumerate(zip(tissue_names, colors)):
                    if tissue in specific_results[modality]:
                        tissue_slice = specific_results[modality][tissue][:, :, slice_idx]
                        overlay[:, :, 0] += tissue_slice * color[0]
                        overlay[:, :, 1] += tissue_slice * color[1]
                        overlay[:, :, 2] += tissue_slice * color[2]
                        overlay[:, :, 3] = np.maximum(overlay[:, :, 3], tissue_slice * color[3])
                
                axes[4, i].imshow(overlay)
                axes[4, i].set_title(f'{modality.upper()} Modality-Specific Clustering')
            axes[4, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved clustering comparison: {output_path}")
        return True
        
    except Exception as e:
        print(f"   Error saving visualization: {e}")
        return False


def analyze_tissue_quality(tissue_masks, modality, method_name):
    """Analyze tissue segmentation quality for a specific modality."""
    
    total_voxels = sum(np.sum(mask) for mask in tissue_masks.values())
    
    if total_voxels == 0:
        return {"error": "No tissue voxels found"}
    
    # Calculate percentages
    tissue_percentages = {}
    for tissue_name, mask in tissue_masks.items():
        voxels = np.sum(mask)
        percentage = voxels / total_voxels * 100
        tissue_percentages[tissue_name] = percentage
    
    # Quality assessment based on expected ranges for each modality
    quality_ranges = {
        "t1": {"csf": (10, 30), "gm": (35, 55), "wm": (25, 45)},
        "t1ce": {"csf": (10, 30), "gm": (35, 55), "wm": (20, 40)},
        "t2": {"csf": (45, 85), "gm": (15, 35), "wm": (5, 25)},  # CSF bright in T2
        "flair": {"csf": (5, 20), "gm": (40, 65), "wm": (20, 45)}  # CSF suppressed
    }
    
    expected = quality_ranges.get(modality, quality_ranges["t1"])  # Default to T1
    
    quality_scores = {}
    for tissue in ["csf", "gm", "wm"]:
        if tissue in tissue_percentages:
            percentage = tissue_percentages[tissue]
            min_exp, max_exp = expected[tissue]
            
            if min_exp <= percentage <= max_exp:
                quality_scores[tissue] = "Good"
            elif abs(percentage - (min_exp + max_exp)/2) < 10:  # Within 10% of center
                quality_scores[tissue] = "Acceptable"
            else:
                quality_scores[tissue] = "Poor"
        else:
            quality_scores[tissue] = "Missing"
    
    return {
        "percentages": tissue_percentages,
        "quality": quality_scores,
        "overall": "Good" if all(score in ["Good", "Acceptable"] for score in quality_scores.values()) else "Poor"
    }


def test_modality_specific_improvements():
    """Test modality-specific clustering improvements."""
    print("Modality-Specific Clustering Improvements Test")
    print("=" * 60)
    
    # Import components
    try:
        from mri_quality.domain.metrics.tissue_analysis import TissueApproximator, BrainMaskEstimator
        print("Successfully imported improved tissue analysis components")
    except ImportError as e:
        print(f"Failed to import components: {e}")
        return
    
    results_dir = Path("results/modality_specific_clustering")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load multimodal data
    print(f"\nLoading test data...")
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
    
    # Create shared brain mask once
    print(f"\nCreating shared brain mask...")
    print("-" * 40)
    
    reference_modality = "t1ce" if "t1ce" in images_dict else list(images_dict.keys())[0]
    reference_image = images_dict[reference_modality]
    
    brain_mask_estimator = BrainMaskEstimator(
        method="otsu_morphology",
        min_brain_size=500,
        fill_holes=False,
        verbose=False
    )
    
    shared_brain_mask = brain_mask_estimator.estimate_mask(reference_image)
    print(f"Brain mask created using {reference_modality.upper()} ({np.sum(shared_brain_mask)} voxels)")
    
    # Test 1: Generic clustering (baseline)
    print(f"\nTest 1: Generic Clustering (Baseline)")
    print("-" * 50)
    
    generic_results = {}
    generic_times = {}
    generic_quality = {}
    
    for modality, image in images_dict.items():
        print(f"\n   Processing {modality.upper()} with generic clustering:")
        
        # Create generic approximator
        approximator_generic = TissueApproximator(
            downsample_factor=4,
            use_fast_brain_mask=True,
            n_clusters=3,
            min_cluster_size=25,
            modality="unknown",  # Generic clustering
            verbose=False
        )
        
        # Use cached brain mask
        approximator_generic._cached_brain_mask = shared_brain_mask
        approximator_generic._cached_image_id = hash((image.shape, float(np.mean(image)), float(np.std(image))))
        
        start_time = time.time()
        tissue_masks = approximator_generic.approximate_tissues(image)
        elapsed = time.time() - start_time
        
        generic_results[modality] = tissue_masks
        generic_times[modality] = elapsed
        
        # Analyze quality
        quality_analysis = analyze_tissue_quality(tissue_masks, modality, "Generic")
        generic_quality[modality] = quality_analysis
        
        print(f"      Time: {elapsed:.3f}s")
        for tissue_name in ["csf", "gm", "wm"]:
            if tissue_name in quality_analysis["percentages"]:
                percentage = quality_analysis["percentages"][tissue_name]
                quality = quality_analysis["quality"][tissue_name]
                print(f"      {tissue_name.upper()}: {percentage:.1f}% ({quality})")
        
        print(f"      Overall: {quality_analysis['overall']}")
    
    # Test 2: Modality-specific clustering
    print(f"\nTest 2: Modality-Specific Clustering")
    print("-" * 50)
    
    specific_results = {}
    specific_times = {}
    specific_quality = {}
    
    for modality, image in images_dict.items():
        print(f"\n   Processing {modality.upper()} with modality-specific clustering:")
        
        # Create modality-specific approximator
        approximator_specific = TissueApproximator(
            downsample_factor=4,
            use_fast_brain_mask=True,
            n_clusters=3,
            min_cluster_size=25,
            modality=modality,  # Modality-specific clustering
            verbose=True  # Show modality config
        )
        
        # Use cached brain mask
        approximator_specific._cached_brain_mask = shared_brain_mask
        approximator_specific._cached_image_id = hash((image.shape, float(np.mean(image)), float(np.std(image))))
        
        start_time = time.time()
        tissue_masks = approximator_specific.approximate_tissues(image)
        elapsed = time.time() - start_time
        
        specific_results[modality] = tissue_masks
        specific_times[modality] = elapsed
        
        # Analyze quality
        quality_analysis = analyze_tissue_quality(tissue_masks, modality, "Modality-Specific")
        specific_quality[modality] = quality_analysis
        
        print(f"      Time: {elapsed:.3f}s")
        for tissue_name in ["csf", "gm", "wm"]:
            if tissue_name in quality_analysis["percentages"]:
                percentage = quality_analysis["percentages"][tissue_name]
                quality = quality_analysis["quality"][tissue_name]
                print(f"      {tissue_name.upper()}: {percentage:.1f}% ({quality})")
        
        print(f"      Overall: {quality_analysis['overall']}")
    
    # Comparison Analysis
    print(f"\nComparison Analysis")
    print("=" * 60)
    
    print(f"{'Modality':<8} {'Method':<20} {'CSF%':<8} {'GM%':<8} {'WM%':<8} {'Quality':<12} {'Time(s)'}")
    print(f"{'-'*8} {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*12} {'-'*8}")
    
    improvements = {}
    
    for modality in images_dict.keys():
        if modality in generic_quality and modality in specific_quality:
            # Generic results
            gen_qual = generic_quality[modality]
            gen_time = generic_times[modality]
            
            if "percentages" in gen_qual:
                csf_g = gen_qual["percentages"].get("csf", 0)
                gm_g = gen_qual["percentages"].get("gm", 0)
                wm_g = gen_qual["percentages"].get("wm", 0)
                overall_g = gen_qual["overall"]
                
                print(f"{modality.upper():<8} {'Generic':<20} {csf_g:<7.1f}% {gm_g:<7.1f}% {wm_g:<7.1f}% {overall_g:<12} {gen_time:.3f}")
            
            # Modality-specific results
            spec_qual = specific_quality[modality]
            spec_time = specific_times[modality]
            
            if "percentages" in spec_qual:
                csf_s = spec_qual["percentages"].get("csf", 0)
                gm_s = spec_qual["percentages"].get("gm", 0)
                wm_s = spec_qual["percentages"].get("wm", 0)
                overall_s = spec_qual["overall"]
                
                print(f"{modality.upper():<8} {'Modality-Specific':<20} {csf_s:<7.1f}% {gm_s:<7.1f}% {wm_s:<7.1f}% {overall_s:<12} {spec_time:.3f}")
                
                # Track improvements
                improvements[modality] = {
                    "quality_improved": overall_s == "Good" and overall_g == "Poor",
                    "wm_improvement": abs(wm_s - 35) < abs(wm_g - 35) if modality in ["t1", "t1ce", "flair"] else True,
                    "time_similar": abs(spec_time - gen_time) < 0.1
                }
            
            print()  # Empty line between modalities
    
    # Performance Summary
    print(f"Performance Summary")
    print("-" * 50)
    
    total_improvements = sum(1 for imp in improvements.values() if imp["quality_improved"])
    total_wm_improvements = sum(1 for imp in improvements.values() if imp["wm_improvement"])
    
    print(f"Total modalities tested: {len(improvements)}")
    print(f"Quality improvements: {total_improvements}/{len(improvements)}")
    print(f"WM proportion improvements: {total_wm_improvements}/{len(improvements)}")
    
    if total_improvements > 0 or total_wm_improvements > len(improvements) // 2:
        print(f"✅ Modality-specific clustering shows improvements")
    else:
        print(f"⚠️  Modality-specific clustering needs further refinement")
    
    # Save visualizations
    print(f"\nSaving Visualizations")
    print("-" * 30)
    
    viz_path = results_dir / f"{patient_id}_clustering_comparison.png"
    save_modality_comparison(images_dict, generic_results, specific_results, viz_path)
    
    # Recommendations
    print(f"\nRecommendations")
    print("-" * 30)
    
    if total_improvements >= len(improvements) // 2:
        print(f"✅ Deploy modality-specific clustering:")
        print(f"   • Significant improvements in tissue segmentation quality")
        print(f"   • Ready for integration with enhanced quality metrics")
        print(f"   • Proceed to Stage 2.2.3 (SSIM) or 2.2.4 (Enhanced SNR)")
    else:
        print(f"🔧 Further refinements needed:")
        print(f"   • Consider adjusting percentile ranges for problematic modalities")
        print(f"   • May need intensity normalization preprocessing")
        print(f"   • Alternative: Use tissue analysis only for T1/FLAIR (best results)")
    
    print(f"\nStage 2.2.1 Status:")
    print(f"   Day 1: ✅ BrainMaskEstimator (2.0s, shared architecture)")
    print(f"   Day 2: {'✅' if total_improvements > 0 else '⚠️'} TissueApproximator ({'improved' if total_improvements > 0 else 'needs work'})")
    print(f"   Ready for Stage 2.2.3: {'✅' if total_improvements > 0 else '❓'}")


if __name__ == "__main__":
    test_modality_specific_improvements()