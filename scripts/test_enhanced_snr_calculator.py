#!/usr/bin/env python
"""Test enhanced SNR calculator with detailed signal/noise regions visualization."""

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


def save_signal_noise_regions_visualization(image, brain_mask, regions_dict, modality, output_path):
    """Save detailed visualization of signal and noise regions for different methods."""
    try:
        import matplotlib.pyplot as plt
        
        # Get middle slice
        slice_idx = image.shape[2] // 2
        
        # Number of methods + original
        n_methods = len(regions_dict)
        
        # Create large figure: 4 rows x n_methods columns
        fig, axes = plt.subplots(4, n_methods, figsize=(5*n_methods, 20))
        if n_methods == 1:
            axes = axes.reshape(-1, 1)
        
        # Row 1: Original images
        for i, (method_name, _) in enumerate(regions_dict.items()):
            axes[0, i].imshow(image[:, :, slice_idx], cmap='gray')
            axes[0, i].set_title(f'{modality.upper()} - {method_name}\nOriginal Image')
            axes[0, i].axis('off')
        
        # Row 2: Brain masks + Signal regions
        for i, (method_name, regions) in enumerate(regions_dict.items()):
            # Show brain mask in background
            axes[1, i].imshow(brain_mask[:, :, slice_idx], cmap='gray', alpha=0.3)
            
            # Overlay signal region in green
            if 'signal_region' in regions:
                signal_slice = regions['signal_region'][:, :, slice_idx]
                signal_overlay = np.zeros((signal_slice.shape[0], signal_slice.shape[1], 4))
                signal_overlay[:, :, 1] = signal_slice  # Green channel
                signal_overlay[:, :, 3] = signal_slice * 0.7  # Alpha
                axes[1, i].imshow(signal_overlay)
            
            signal_voxels = np.sum(regions.get('signal_region', np.zeros_like(brain_mask)))
            axes[1, i].set_title(f'{method_name}\nSignal Region ({signal_voxels} voxels)')
            axes[1, i].axis('off')
        
        # Row 3: Noise regions
        for i, (method_name, regions) in enumerate(regions_dict.items()):
            # Show original image in background
            axes[2, i].imshow(image[:, :, slice_idx], cmap='gray', alpha=0.3)
            
            # Overlay noise region in red
            if 'noise_region' in regions:
                noise_slice = regions['noise_region'][:, :, slice_idx]
                noise_overlay = np.zeros((noise_slice.shape[0], noise_slice.shape[1], 4))
                noise_overlay[:, :, 0] = noise_slice  # Red channel
                noise_overlay[:, :, 3] = noise_slice * 0.7  # Alpha
                axes[2, i].imshow(noise_overlay)
            
            noise_voxels = np.sum(regions.get('noise_region', np.zeros_like(brain_mask)))
            axes[2, i].set_title(f'{method_name}\nNoise Region ({noise_voxels} voxels)')
            axes[2, i].axis('off')
        
        # Row 4: Combined overlay (Signal=Green, Noise=Red)
        for i, (method_name, regions) in enumerate(regions_dict.items()):
            # Original image as background
            axes[3, i].imshow(image[:, :, slice_idx], cmap='gray')
            
            # Create combined overlay
            combined_overlay = np.zeros((image.shape[0], image.shape[1], 4))
            
            if 'signal_region' in regions:
                signal_slice = regions['signal_region'][:, :, slice_idx]
                combined_overlay[:, :, 1] += signal_slice * 0.6  # Green for signal
                combined_overlay[:, :, 3] = np.maximum(combined_overlay[:, :, 3], signal_slice * 0.6)
            
            if 'noise_region' in regions:
                noise_slice = regions['noise_region'][:, :, slice_idx]
                combined_overlay[:, :, 0] += noise_slice * 0.8  # Red for noise
                combined_overlay[:, :, 3] = np.maximum(combined_overlay[:, :, 3], noise_slice * 0.8)
            
            axes[3, i].imshow(combined_overlay)
            
            # Calculate SNR for this method
            snr_value = regions.get('snr_value', 0)
            axes[3, i].set_title(f'{method_name}\nCombined (SNR: {snr_value:.3f})\nGreen=Signal, Red=Noise')
            axes[3, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved signal/noise regions visualization: {output_path}")
        return True
        
    except Exception as e:
        print(f"   Error saving regions visualization: {e}")
        return False


def save_methods_comparison_chart(snr_comparison_results, output_path):
    """Save comparison chart of different SNR methods."""
    try:
        import matplotlib.pyplot as plt
        
        modalities = list(snr_comparison_results.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, modality in enumerate(modalities):
            if i >= 4:  # Only show first 4 modalities
                break
                
            results = snr_comparison_results[modality]
            
            # Extract method names and SNR values
            methods = []
            snr_values = []
            improvements = []
            
            basic_snr = results.get('basic_snr', 0)
            
            for method_name, method_results in results.items():
                if method_name.startswith('enhanced_') and isinstance(method_results, dict):
                    methods.append(method_name.replace('enhanced_', '').replace('_', '\n'))
                    snr_val = method_results.get('snr_value', 0)
                    snr_values.append(snr_val)
                    
                    if basic_snr > 0:
                        improvement = ((snr_val - basic_snr) / basic_snr) * 100
                        improvements.append(improvement)
                    else:
                        improvements.append(0)
            
            # Add basic SNR for comparison
            methods.insert(0, 'Basic\nSNR')
            snr_values.insert(0, basic_snr)
            improvements.insert(0, 0)
            
            # Create bar chart
            bars = axes[i].bar(methods, snr_values, alpha=0.7)
            
            # Color bars based on improvement
            for j, (bar, improvement) in enumerate(zip(bars, improvements)):
                if improvement > 20:
                    bar.set_color('green')
                elif improvement > 10:
                    bar.set_color('orange') 
                elif improvement > 0:
                    bar.set_color('lightblue')
                else:
                    bar.set_color('gray')
            
            axes[i].set_title(f'{modality.upper()} SNR Comparison')
            axes[i].set_ylabel('SNR Value')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add improvement percentages as text
            for j, (method, snr_val, improvement) in enumerate(zip(methods, snr_values, improvements)):
                if j > 0:  # Skip basic SNR
                    axes[i].text(j, snr_val + 0.5, f'+{improvement:.1f}%', 
                               ha='center', va='bottom', fontsize=8)
        
        # Hide unused subplots
        for i in range(len(modalities), 4):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved SNR methods comparison: {output_path}")
        return True
        
    except Exception as e:
        print(f"   Error saving comparison chart: {e}")
        return False


def test_snr_regions_visualization():
    """Test enhanced SNR with detailed signal/noise regions visualization."""
    print("Enhanced SNR Signal/Noise Regions Visualization")
    print("=" * 60)
    
    # Import components
    try:
        from mri_quality.domain.metrics.enhanced_snr_calculator import BrainMaskSNRCalculator
        from mri_quality.domain.metrics.snr_calculator import OptimizedSNRCalculator
        from mri_quality.domain.metrics.tissue_analysis import BrainMaskEstimator
        print("Successfully imported enhanced SNR calculators")
    except ImportError as e:
        print(f"Failed to import enhanced SNR calculators: {e}")
        return
    
    results_dir = Path("results/snr_regions_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    print(f"\nLoading test data...")
    print("-" * 30)
    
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
    
    # Load modalities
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
    
    # Create shared brain mask
    print(f"\nCreating shared brain mask...")
    print("-" * 30)
    
    brain_mask_estimator = BrainMaskEstimator(method="otsu_morphology", verbose=False)
    reference_modality = "t1ce" if "t1ce" in images_dict else list(images_dict.keys())[0]
    shared_brain_mask = brain_mask_estimator.estimate_mask(images_dict[reference_modality])
    
    print(f"Brain mask created using {reference_modality.upper()}")
    
    # Test different enhanced SNR methods
    print(f"\nTesting Enhanced SNR Methods with Region Visualization")
    print("-" * 60)
    
    # Define methods to test
    snr_methods = [
        ("background_expansion", "Background Expansion"),
        ("brain_periphery", "Brain Periphery"),
        ("air_region", "Air Region")
    ]
    
    signal_methods = [
        ("full_brain", "Full Brain"),
        ("brain_core", "Brain Core")
    ]
    
    # Test on one representative modality first
    test_modality = "t1ce" if "t1ce" in images_dict else list(images_dict.keys())[0]
    test_image = images_dict[test_modality]
    
    print(f"\nDetailed regions analysis for {test_modality.upper()}:")
    
    regions_analysis = {}
    basic_snr_calc = OptimizedSNRCalculator()
    basic_snr = basic_snr_calc.calculate(test_image)
    
    print(f"Basic SNR (baseline): {basic_snr:.4f}")
    
    # Test different combinations of signal/noise region methods
    method_combinations = []
    for signal_method, signal_desc in signal_methods:
        for noise_method, noise_desc in snr_methods:
            method_combinations.append((signal_method, noise_method, f"{signal_desc} + {noise_desc}"))
    
    for signal_method, noise_method, method_desc in method_combinations:
        print(f"\n   Testing: {method_desc}")
        
        # Create calculator with specific methods
        calculator = BrainMaskSNRCalculator(
            signal_region_method=signal_method,
            noise_region_method=noise_method,
            verbose=False
        )
        
        try:
            # Extract regions manually for visualization
            signal_region = calculator._define_signal_region(test_image, shared_brain_mask)
            noise_region = calculator._define_noise_region(test_image, shared_brain_mask)
            
            # Calculate SNR
            snr_value = calculator._calculate_mask_based_snr(test_image, signal_region, noise_region)
            
            # Store results
            method_key = f"{signal_method}_{noise_method}"
            regions_analysis[method_key] = {
                'signal_region': signal_region,
                'noise_region': noise_region,
                'snr_value': snr_value,
                'method_description': method_desc
            }
            
            signal_voxels = np.sum(signal_region)
            noise_voxels = np.sum(noise_region)
            improvement = ((snr_value - basic_snr) / basic_snr) * 100 if basic_snr > 0 else 0
            
            print(f"      SNR: {snr_value:.4f} ({improvement:+.1f}%)")
            print(f"      Signal voxels: {signal_voxels}")
            print(f"      Noise voxels: {noise_voxels}")
            
        except Exception as e:
            print(f"      Error: {e}")
    
    # Save detailed visualization for this modality
    if regions_analysis:
        viz_path = results_dir / f"{patient_id}_{test_modality}_regions_detailed.png"
        save_signal_noise_regions_visualization(
            test_image, shared_brain_mask, regions_analysis, test_modality, viz_path
        )
    
    # Test all modalities with best performing method
    print(f"\nTesting Best Method on All Modalities")
    print("-" * 45)
    
    # Find best performing method
    best_method_key = max(regions_analysis.keys(), 
                         key=lambda k: regions_analysis[k]['snr_value'])
    best_method_desc = regions_analysis[best_method_key]['method_description']
    
    signal_method, noise_method = best_method_key.split('_', 1)
    
    print(f"Best method: {best_method_desc}")
    
    # Test on all modalities
    all_modalities_results = {}
    
    for modality, image in images_dict.items():
        print(f"\n   {modality.upper()}:")
        
        # Basic SNR
        basic_snr = basic_snr_calc.calculate(image)
        
        # Enhanced SNR with best method
        enhanced_calc = BrainMaskSNRCalculator(
            signal_region_method=signal_method,
            noise_region_method=noise_method,
            verbose=False
        )
        
        try:
            signal_region = enhanced_calc._define_signal_region(image, shared_brain_mask)
            noise_region = enhanced_calc._define_noise_region(image, shared_brain_mask)
            enhanced_snr = enhanced_calc._calculate_mask_based_snr(image, signal_region, noise_region)
            
            improvement = ((enhanced_snr - basic_snr) / basic_snr) * 100 if basic_snr > 0 else 0
            
            print(f"      Basic SNR: {basic_snr:.4f}")
            print(f"      Enhanced SNR: {enhanced_snr:.4f} ({improvement:+.1f}%)")
            
            # Store for visualization
            all_modalities_results[modality] = {
                'basic_snr': basic_snr,
                f'enhanced_{best_method_key}': {
                    'snr_value': enhanced_snr,
                    'signal_region': signal_region,
                    'noise_region': noise_region
                }
            }
            
            # Create individual modality visualization
            modality_regions = {
                f"{best_method_desc}": {
                    'signal_region': signal_region,
                    'noise_region': noise_region,
                    'snr_value': enhanced_snr
                }
            }
            
            viz_path = results_dir / f"{patient_id}_{modality}_best_method.png"
            save_signal_noise_regions_visualization(
                image, shared_brain_mask, modality_regions, modality, viz_path
            )
            
        except Exception as e:
            print(f"      Error: {e}")
    
    # Save comparison chart
    if all_modalities_results:
        chart_path = results_dir / f"{patient_id}_snr_methods_comparison.png"
        save_methods_comparison_chart(all_modalities_results, chart_path)
    
    # Summary
    print(f"\nSummary")
    print("-" * 30)
    
    if regions_analysis:
        print(f"Method performance ranking on {test_modality.upper()}:")
        sorted_methods = sorted(regions_analysis.items(), 
                              key=lambda x: x[1]['snr_value'], reverse=True)
        
        for i, (method_key, results) in enumerate(sorted_methods[:3], 1):
            snr_val = results['snr_value']
            method_desc = results['method_description']
            improvement = ((snr_val - basic_snr) / basic_snr) * 100 if basic_snr > 0 else 0
            print(f"   {i}. {method_desc}: SNR={snr_val:.3f} ({improvement:+.1f}%)")
    
    print(f"\nVisualization files saved to: {results_dir}")
    print(f"Files created:")
    print(f"   - Detailed regions analysis for {test_modality.upper()}")
    print(f"   - Best method visualization for all modalities")
    print(f"   - SNR methods comparison chart")
    
    print(f"\nKey insights from visualization:")
    print(f"   - Signal regions show how brain tissue is selected")
    print(f"   - Noise regions reveal background/periphery selection strategy")
    print(f"   - Different methods perform better on different modalities")
    print(f"   - Region size and location directly impact SNR calculations")


if __name__ == "__main__":
    test_snr_regions_visualization()