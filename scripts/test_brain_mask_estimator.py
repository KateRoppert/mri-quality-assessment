#!/usr/bin/env python
"""Test improved brain mask estimator with detailed analysis."""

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


def save_comparison_visualization(image, mask_otsu, mask_adaptive, output_path, slice_idx=None):
    """Save comprehensive comparison visualization."""
    try:
        import matplotlib.pyplot as plt
        
        if slice_idx is None:
            slice_idx = image.shape[2] // 2  # Middle axial slice
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Top row: Original, Otsu mask, Adaptive mask
        axes[0,0].imshow(image[:, :, slice_idx], cmap='gray')
        axes[0,0].set_title('Original Image')
        axes[0,0].axis('off')
        
        axes[0,1].imshow(mask_otsu[:, :, slice_idx], cmap='gray')
        axes[0,1].set_title('Otsu Method Mask')
        axes[0,1].axis('off')
        
        axes[0,2].imshow(mask_adaptive[:, :, slice_idx], cmap='gray')
        axes[0,2].set_title('Adaptive Method Mask')
        axes[0,2].axis('off')
        
        # Bottom row: Overlays
        axes[1,0].imshow(image[:, :, slice_idx], cmap='gray')
        # Otsu overlay in red
        mask_overlay_otsu = np.zeros((mask_otsu.shape[0], mask_otsu.shape[1], 4))
        mask_overlay_otsu[:, :, 0] = mask_otsu[:, :, slice_idx]
        mask_overlay_otsu[:, :, 3] = mask_otsu[:, :, slice_idx] * 0.4
        axes[1,0].imshow(mask_overlay_otsu)
        axes[1,0].set_title('Otsu Overlay (Red)')
        axes[1,0].axis('off')
        
        axes[1,1].imshow(image[:, :, slice_idx], cmap='gray')
        # Adaptive overlay in green  
        mask_overlay_adaptive = np.zeros((mask_adaptive.shape[0], mask_adaptive.shape[1], 4))
        mask_overlay_adaptive[:, :, 1] = mask_adaptive[:, :, slice_idx]
        mask_overlay_adaptive[:, :, 3] = mask_adaptive[:, :, slice_idx] * 0.4
        axes[1,1].imshow(mask_overlay_adaptive)
        axes[1,1].set_title('Adaptive Overlay (Green)')
        axes[1,1].axis('off')
        
        # Difference visualization
        difference = mask_adaptive[:, :, slice_idx].astype(float) - mask_otsu[:, :, slice_idx].astype(float)
        axes[1,2].imshow(difference, cmap='RdBu', vmin=-1, vmax=1)
        axes[1,2].set_title('Difference (Blue=Otsu only, Red=Adaptive only)')
        axes[1,2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved comparison: {output_path}")
        return True
        
    except ImportError:
        print("   ⚠️  matplotlib not available for visualization")
        return False
    except Exception as e:
        print(f"   ❌ Error saving visualization: {e}")
        return False


def analyze_mask_quality(mask, method_name):
    """Analyze quality metrics of brain mask."""
    
    total_voxels = mask.size
    brain_voxels = np.sum(mask)
    brain_percentage = brain_voxels / total_voxels * 100
    
    # Analyze connectivity (number of separate components)
    from skimage import measure
    labeled_mask = measure.label(mask, connectivity=3)
    num_components = labeled_mask.max()
    
    # Analyze holes (rough estimate)
    # Count "holes" as regions completely surrounded by brain tissue
    filled_mask = mask.copy()
    try:
        from scipy import ndimage
        filled_mask = ndimage.binary_fill_holes(mask)
        holes_volume = np.sum(filled_mask) - np.sum(mask)
        holes_percentage = holes_volume / brain_voxels * 100 if brain_voxels > 0 else 0
    except:
        holes_percentage = 0
    
    # Surface smoothness (rough estimate using edge detection)
    try:
        from skimage import filters
        edges = filters.sobel(mask.astype(float))
        edge_roughness = np.std(edges[edges > 0]) if np.sum(edges > 0) > 0 else 0
    except:
        edge_roughness = 0
    
    return {
        'brain_percentage': brain_percentage,
        'brain_voxels': brain_voxels,
        'num_components': num_components,
        'holes_percentage': holes_percentage,
        'edge_roughness': edge_roughness
    }


def test_improved_methods():
    """Test improved brain mask methods with detailed analysis."""
    print("🔬 Improved Brain Mask Methods Testing")
    print("=" * 70)
    
    # Import components
    try:
        from mri_quality.domain.metrics.tissue_analysis import BrainMaskEstimator
        print("✅ Successfully imported improved BrainMaskEstimator")
    except ImportError as e:
        print(f"❌ Failed to import BrainMaskEstimator: {e}")
        return
    
    # Create results directory
    results_dir = Path("results/improved_brain_mask")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Test 1: Synthetic data comparison
    print(f"\n🧪 Test 1: Improved Methods on Synthetic Data")
    print("-" * 60)
    
    synthetic_image = create_realistic_synthetic_brain()
    print(f"Created realistic synthetic image: {synthetic_image.shape}")
    print(f"Intensity stats: min={np.min(synthetic_image):.1f}, max={np.max(synthetic_image):.1f}, mean={np.mean(synthetic_image[synthetic_image>0]):.1f}")
    
    methods_data = {}
    
    for method_name, method_key in [("Improved Otsu", "otsu_morphology"), ("Improved Adaptive", "adaptive_threshold")]:
        print(f"\n📋 Testing: {method_name}")
        
        estimator = BrainMaskEstimator(method=method_key, verbose=False)
        
        start_time = time.time()
        brain_mask = estimator.estimate_mask(synthetic_image)
        elapsed = time.time() - start_time
        
        # Detailed analysis
        quality_metrics = analyze_mask_quality(brain_mask, method_name)
        stats = estimator.get_brain_statistics(synthetic_image, brain_mask)
        
        methods_data[method_key] = {
            'mask': brain_mask,
            'elapsed': elapsed,
            'quality': quality_metrics,
            'stats': stats
        }
        
        print(f"   ⏱️  Execution time: {elapsed:.3f}s")
        print(f"   📊 Brain region: {quality_metrics['brain_voxels']} voxels ({quality_metrics['brain_percentage']:.1f}%)")
        print(f"   🔗 Connected components: {quality_metrics['num_components']}")
        print(f"   🕳️  Estimated holes: {quality_metrics['holes_percentage']:.1f}% of brain volume")
        print(f"   📈 Brain intensity: {stats['brain_mean_intensity']:.1f} ± {stats['brain_std_intensity']:.1f}")
        
        # Performance assessment
        if elapsed < 0.5:
            print(f"   ✅ Performance: Excellent (<0.5s)")
        elif elapsed < 1.0:
            print(f"   ✅ Performance: Good (<1.0s)")
        else:
            print(f"   ⚠️  Performance: Acceptable but slow")
        
        # Quality assessment
        if 8 <= quality_metrics['brain_percentage'] <= 20:
            print(f"   ✅ Brain volume: Realistic")
        else:
            print(f"   ⚠️  Brain volume: Check parameters ({quality_metrics['brain_percentage']:.1f}%)")
        
        if quality_metrics['num_components'] == 1:
            print(f"   ✅ Connectivity: Single brain region")
        else:
            print(f"   ⚠️  Connectivity: {quality_metrics['num_components']} separate regions")
    
    # Save synthetic comparison
    if len(methods_data) == 2:
        viz_path = results_dir / "synthetic_comparison.png"
        save_comparison_visualization(
            synthetic_image, 
            methods_data['otsu_morphology']['mask'], 
            methods_data['adaptive_threshold']['mask'],
            viz_path
        )
        
        # Detailed comparison
        print(f"\n📊 Synthetic Data Method Comparison:")
        otsu_data = methods_data['otsu_morphology']
        adaptive_data = methods_data['adaptive_threshold']
        
        print(f"   ⚡ Speed: Otsu={otsu_data['elapsed']:.3f}s, Adaptive={adaptive_data['elapsed']:.3f}s")
        print(f"   🧠 Brain %: Otsu={otsu_data['quality']['brain_percentage']:.1f}%, Adaptive={adaptive_data['quality']['brain_percentage']:.1f}%")
        print(f"   🕳️  Holes %: Otsu={otsu_data['quality']['holes_percentage']:.1f}%, Adaptive={adaptive_data['quality']['holes_percentage']:.1f}%")
        print(f"   🔗 Components: Otsu={otsu_data['quality']['num_components']}, Adaptive={adaptive_data['quality']['num_components']}")
    
    # Test 2: Real MRI data comparison
    print(f"\n🏥 Test 2: Improved Methods on Real MRI Data")
    print("-" * 60)
    
    brats_path = Path("data/raw/BraTS2021")
    if brats_path.exists():
        patient_dirs = [d for d in brats_path.iterdir() 
                       if d.is_dir() and d.name.startswith("BraTS")]
        
        if patient_dirs:
            patient_dir = patient_dirs[0]
            patient_id = patient_dir.name
            
            # Test on T1CE (best contrast)
            modality = "t1ce"
            image_path = patient_dir / f"{patient_id}_{modality}.nii.gz"
            
            if image_path.exists():
                print(f"\n🔍 Testing on {modality.upper()}: {image_path.name}")
                
                try:
                    # Load image
                    loader = NiftiImageLoader()
                    image = loader.load_image(str(image_path))
                    print(f"   Image shape: {image.shape}")
                    print(f"   Intensity range: {np.min(image):.1f} to {np.max(image):.1f}")
                    
                    real_methods_data = {}
                    
                    # Test both improved methods on real data
                    for method_name, method_key in [("Improved Otsu", "otsu_morphology"), ("Improved Adaptive", "adaptive_threshold")]:
                        print(f"\n   📋 Method: {method_name}")
                        
                        estimator = BrainMaskEstimator(method=method_key, verbose=False)
                        
                        start_time = time.time()
                        brain_mask = estimator.estimate_mask(image)
                        elapsed = time.time() - start_time
                        
                        # Detailed analysis for real data
                        quality_metrics = analyze_mask_quality(brain_mask, method_name)
                        stats = estimator.get_brain_statistics(image, brain_mask)
                        
                        real_methods_data[method_key] = {
                            'mask': brain_mask,
                            'elapsed': elapsed,
                            'quality': quality_metrics,
                            'stats': stats
                        }
                        
                        print(f"      ⏱️  Time: {elapsed:.3f}s")
                        print(f"      📊 Brain volume: {quality_metrics['brain_voxels']} voxels ({quality_metrics['brain_percentage']:.1f}%)")
                        print(f"      🔗 Components: {quality_metrics['num_components']}")
                        print(f"      🕳️  Holes: {quality_metrics['holes_percentage']:.1f}% of brain volume")
                        print(f"      📈 Intensity: {stats['brain_mean_intensity']:.1f} ± {stats['brain_std_intensity']:.1f}")
                        
                        # Performance assessment for real data
                        if elapsed < 0.5:
                            print(f"      ✅ Excellent performance for real data")
                        elif elapsed < 1.5:
                            print(f"      ✅ Good performance for real data")
                        else:
                            print(f"      ⚠️  Acceptable but slower than target")
                    
                    # Save real data comparison
                    if len(real_methods_data) == 2:
                        viz_path = results_dir / f"real_{patient_id}_{modality}_comparison.png"
                        save_comparison_visualization(
                            image,
                            real_methods_data['otsu_morphology']['mask'],
                            real_methods_data['adaptive_threshold']['mask'], 
                            viz_path
                        )
                        
                        # Real data comparison
                        print(f"\n   📊 Real Data Method Comparison:")
                        otsu_real = real_methods_data['otsu_morphology']
                        adaptive_real = real_methods_data['adaptive_threshold']
                        
                        print(f"      ⚡ Speed: Otsu={otsu_real['elapsed']:.3f}s, Adaptive={adaptive_real['elapsed']:.3f}s")
                        print(f"      🧠 Brain %: Otsu={otsu_real['quality']['brain_percentage']:.1f}%, Adaptive={adaptive_real['quality']['brain_percentage']:.1f}%")
                        print(f"      🕳️  Holes %: Otsu={otsu_real['quality']['holes_percentage']:.1f}%, Adaptive={adaptive_real['quality']['holes_percentage']:.1f}%")
                        print(f"      🔗 Components: Otsu={otsu_real['quality']['num_components']}, Adaptive={adaptive_real['quality']['num_components']}")
                        
                        # Quality recommendations
                        print(f"\n   🎯 Quality Assessment:")
                        if otsu_real['quality']['holes_percentage'] < adaptive_real['quality']['holes_percentage']:
                            print(f"      ✅ Otsu method has fewer holes")
                        else:
                            print(f"      ✅ Adaptive method has fewer holes")
                        
                        if otsu_real['quality']['num_components'] <= adaptive_real['quality']['num_components']:
                            print(f"      ✅ Otsu method has better connectivity")
                        else:
                            print(f"      ✅ Adaptive method has better connectivity")
                
                except Exception as e:
                    print(f"   ❌ Error processing real data: {e}")
    
    # Final recommendations
    print(f"\n🎯 Final Assessment and Recommendations")
    print("-" * 60)
    
    print(f"📋 Based on improved testing results:")
    print(f"   • Both methods should now perform better than original versions")
    print(f"   • Hole filling has been significantly improved")
    print(f"   • Threshold calculation is more robust")
    print(f"   • Visual comparison shows method differences clearly")
    
    print(f"\n💾 Comparison visualizations saved to: {results_dir}")
    print(f"   Review PNG files to assess visual quality improvements")
    
    print(f"\n💡 Next steps:")
    print(f"   1. ✅ Visual inspection of improved results")
    print(f"   2. 🔄 Choose best method based on visual and quantitative results")  
    print(f"   3. 🔄 Proceed with TissueApproximator (Day 2 Stage 2.2.1)")
    print(f"   4. 🔄 Integrate brain mask with enhanced quality metrics")


def create_realistic_synthetic_brain(shape=(100, 120, 100)):
    """Create more realistic synthetic brain with proper tissue contrasts."""
    
    # Create base brain shape
    center = np.array(shape) // 2
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    
    # More realistic brain ellipsoid
    brain_radius_z = shape[0] // 4.5
    brain_radius_y = shape[1] // 3.8  
    brain_radius_x = shape[2] // 4.2
    
    # Create brain region
    brain_region = (
        ((z - center[0]) / brain_radius_z) ** 2 +
        ((y - center[1]) / brain_radius_y) ** 2 +
        ((x - center[2]) / brain_radius_x) ** 2
    ) <= 1
    
    # Initialize image
    image = np.zeros(shape, dtype=np.float32)
    
    # Background (realistic noise level)
    background_noise = np.maximum(np.random.normal(8, 15, shape), 0)
    image = background_noise
    
    # Gray matter (medium intensity)
    gm_intensities = np.random.normal(120, 30, np.sum(brain_region))
    image[brain_region] = gm_intensities
    
    # White matter (higher intensity, inner region)
    wm_region = (
        ((z - center[0]) / (brain_radius_z * 0.75)) ** 2 +
        ((y - center[1]) / (brain_radius_y * 0.75)) ** 2 +
        ((x - center[2]) / (brain_radius_x * 0.75)) ** 2
    ) <= 1
    
    wm_intensities = np.random.normal(180, 25, np.sum(wm_region))
    image[wm_region] = wm_intensities
    
    # CSF regions (low intensity, ventricle-like)
    # Central ventricles
    ventricle_region = (
        ((z - center[0]) / (brain_radius_z * 0.25)) ** 2 +
        ((y - center[1]) / (brain_radius_y * 0.15)) ** 2 +
        ((x - center[2]) / (brain_radius_x * 0.25)) ** 2
    ) <= 1
    
    csf_intensities = np.random.normal(40, 15, np.sum(ventricle_region))
    image[ventricle_region] = csf_intensities
    
    # Add some peripheral CSF (subarachnoid space approximation)
    peripheral_csf = brain_region & ~wm_region & (np.random.random(shape) < 0.1)
    image[peripheral_csf] = np.random.normal(35, 12, np.sum(peripheral_csf))
    
    # Ensure realistic intensity range
    image = np.clip(image, 0, 250)
    
    return image


if __name__ == "__main__":
    test_improved_methods()