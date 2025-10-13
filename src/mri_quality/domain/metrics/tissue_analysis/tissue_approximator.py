"""Tissue approximation using K-means clustering for MRI quality assessment."""

import numpy as np
from typing import Tuple, Dict, Optional
import time
from sklearn.cluster import KMeans
from scipy import ndimage
from .brain_mask_estimator import BrainMaskEstimator


class TissueApproximator:
    """
    Fast tissue approximation using K-means clustering.
    
    Separates brain tissue into CSF, Gray Matter, and White Matter regions
    for improved quality metric calculation.
    """
    
    def __init__(
        self,
        n_clusters: int = 3,
        brain_mask_method: str = "otsu_morphology", 
        downsample_factor: int = 2,
        min_cluster_size: int = 100,
        verbose: bool = False
    ):
        """
        Initialize tissue approximator.
        
        Args:
            n_clusters: Number of tissue types (3: CSF/GM/WM, 4: CSF/GM/WM/Lesion)
            brain_mask_method: Method for brain mask estimation
            downsample_factor: Factor for downsampling during clustering (speed optimization)
            min_cluster_size: Minimum size for tissue regions
            verbose: Print timing and debug information
        """
        self.n_clusters = n_clusters
        self.brain_mask_method = brain_mask_method
        self.downsample_factor = downsample_factor
        self.min_cluster_size = min_cluster_size
        self.verbose = verbose
        
        # Initialize brain mask estimator
        self.brain_mask_estimator = BrainMaskEstimator(
            method=brain_mask_method, 
            verbose=False
        )
        
        if n_clusters not in [3, 4]:
            raise ValueError("Number of clusters must be 3 (CSF/GM/WM) or 4 (CSF/GM/WM/Lesion)")
    
    def approximate_tissues(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Approximate tissue types in brain MRI.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Dictionary with tissue masks: {'csf': mask, 'gm': mask, 'wm': mask, ...}
        """
        start_time = time.time()
        
        if len(image.shape) != 3:
            raise ValueError("Input must be 3D image")
        
        # Step 1: Estimate brain mask
        if self.verbose:
            print("Step 1: Estimating brain mask...")
        
        brain_mask = self.brain_mask_estimator.estimate_mask(image)
        brain_voxels = np.sum(brain_mask)
        
        if brain_voxels < self.min_cluster_size * self.n_clusters:
            raise ValueError(f"Brain region too small for tissue approximation: {brain_voxels} voxels")
        
        # Step 2: Extract brain intensities
        brain_intensities = image[brain_mask > 0]
        
        if self.verbose:
            print(f"Step 2: Extracted {len(brain_intensities)} brain voxels")
            print(f"Intensity range: {np.min(brain_intensities):.1f} - {np.max(brain_intensities):.1f}")
        
        # Step 3: Downsample for clustering (performance optimization)
        if self.downsample_factor > 1:
            downsampled_image, downsampled_mask = self._downsample_brain_region(image, brain_mask)
            clustering_intensities = downsampled_image[downsampled_mask > 0]
        else:
            clustering_intensities = brain_intensities
            downsampled_image = image
            downsampled_mask = brain_mask
        
        if self.verbose:
            print(f"Step 3: Using {len(clustering_intensities)} voxels for clustering")
        
        # Step 4: K-means clustering
        if self.verbose:
            print("Step 4: Performing K-means clustering...")
        
        cluster_labels, cluster_centers = self._perform_clustering(clustering_intensities)
        
        # Step 5: Assign tissue types based on cluster centers
        tissue_assignments = self._assign_tissue_types(cluster_centers)
        
        if self.verbose:
            print("Step 5: Tissue assignments:", tissue_assignments)
            for tissue, cluster_id in tissue_assignments.items():
                center = cluster_centers[cluster_id]
                count = np.sum(cluster_labels == cluster_id)
                print(f"  {tissue}: cluster {cluster_id}, center={center:.1f}, voxels={count}")
        
        # Step 6: Create full-resolution tissue masks
        tissue_masks = self._create_tissue_masks(
            image, brain_mask, downsampled_image, downsampled_mask,
            cluster_labels, cluster_centers, tissue_assignments
        )
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Tissue approximation completed in {elapsed:.3f}s")
            for tissue, mask in tissue_masks.items():
                voxel_count = np.sum(mask)
                percentage = voxel_count / brain_voxels * 100
                print(f"  {tissue}: {voxel_count} voxels ({percentage:.1f}%)")
        
        return tissue_masks
    
    def _downsample_brain_region(
        self, 
        image: np.ndarray, 
        brain_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Downsample brain region for faster clustering."""
        
        factor = self.downsample_factor
        
        # Downsample image and mask
        downsampled_image = image[::factor, ::factor, ::factor]
        downsampled_mask = brain_mask[::factor, ::factor, ::factor]
        
        # Ensure mask remains binary
        downsampled_mask = (downsampled_mask > 0.5).astype(np.uint8)
        
        return downsampled_image, downsampled_mask
    
    def _perform_clustering(self, intensities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform K-means clustering on brain intensities."""
        
        # Reshape for sklearn
        X = intensities.reshape(-1, 1)
        
        # Initialize K-means with intensity-based initial centers
        init_centers = self._initialize_cluster_centers(intensities)
        
        # Perform clustering
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            init=init_centers.reshape(-1, 1),
            n_init=1,  # Use our initialization
            max_iter=100,
            random_state=42
        )
        
        cluster_labels = kmeans.fit_predict(X)
        cluster_centers = kmeans.cluster_centers_.flatten()
        
        return cluster_labels, cluster_centers
    
    def _initialize_cluster_centers(self, intensities: np.ndarray) -> np.ndarray:
        """Initialize cluster centers based on intensity percentiles."""
        
        if self.n_clusters == 3:
            # CSF (low), GM (medium), WM (high)
            percentiles = [20, 50, 80]
        elif self.n_clusters == 4:
            # CSF (low), GM (medium-low), WM (medium-high), Lesion/Enhancement (high)
            percentiles = [15, 40, 70, 90]
        else:
            # Generic approach
            percentiles = np.linspace(10, 90, self.n_clusters)
        
        centers = np.percentile(intensities, percentiles)
        
        return centers
    
    def _assign_tissue_types(self, cluster_centers: np.ndarray) -> Dict[str, int]:
        """Assign tissue types to clusters based on intensity centers."""
        
        # Sort clusters by intensity (low to high)
        sorted_indices = np.argsort(cluster_centers)
        
        assignments = {}
        
        if self.n_clusters == 3:
            # Standard CSF/GM/WM assignment
            assignments['csf'] = sorted_indices[0]    # Lowest intensity
            assignments['gm'] = sorted_indices[1]     # Medium intensity  
            assignments['wm'] = sorted_indices[2]     # Highest intensity
            
        elif self.n_clusters == 4:
            # Extended assignment with potential lesion/enhancement
            assignments['csf'] = sorted_indices[0]    # Lowest intensity
            assignments['gm'] = sorted_indices[1]     # Medium-low intensity
            assignments['wm'] = sorted_indices[2]     # Medium-high intensity
            assignments['lesion'] = sorted_indices[3] # Highest intensity
        
        return assignments
    
    def _create_tissue_masks(
        self,
        full_image: np.ndarray,
        full_brain_mask: np.ndarray,
        clustered_image: np.ndarray,
        clustered_mask: np.ndarray,
        cluster_labels: np.ndarray,
        cluster_centers: np.ndarray,
        tissue_assignments: Dict[str, int]
    ) -> Dict[str, np.ndarray]:
        """Create full-resolution tissue masks from clustering results."""
        
        tissue_masks = {}
        
        # If we used downsampling, we need to classify full-resolution voxels
        if self.downsample_factor > 1:
            # Classify each brain voxel based on nearest cluster center
            brain_intensities = full_image[full_brain_mask > 0]
            
            # Find nearest cluster for each voxel
            distances = np.abs(brain_intensities[:, np.newaxis] - cluster_centers[np.newaxis, :])
            nearest_clusters = np.argmin(distances, axis=1)
            
            # Create masks for each tissue type
            for tissue_name, cluster_id in tissue_assignments.items():
                tissue_mask = np.zeros_like(full_image, dtype=bool)
                
                # Get voxel positions for this tissue
                brain_positions = np.where(full_brain_mask > 0)
                tissue_voxel_indices = nearest_clusters == cluster_id
                
                tissue_positions = (
                    brain_positions[0][tissue_voxel_indices],
                    brain_positions[1][tissue_voxel_indices],
                    brain_positions[2][tissue_voxel_indices]
                )
                
                tissue_mask[tissue_positions] = True
                tissue_masks[tissue_name] = tissue_mask
        
        else:
            # Direct assignment without downsampling
            for tissue_name, cluster_id in tissue_assignments.items():
                tissue_mask = np.zeros_like(full_image, dtype=bool)
                
                brain_positions = np.where(full_brain_mask > 0)
                tissue_voxel_indices = cluster_labels == cluster_id
                
                tissue_positions = (
                    brain_positions[0][tissue_voxel_indices],
                    brain_positions[1][tissue_voxel_indices],
                    brain_positions[2][tissue_voxel_indices]
                )
                
                tissue_mask[tissue_positions] = True
                tissue_masks[tissue_name] = tissue_mask
        
        # Post-process tissue masks (cleanup, smoothing)
        tissue_masks = self._postprocess_tissue_masks(tissue_masks)
        
        return tissue_masks
    
    def _postprocess_tissue_masks(self, tissue_masks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Post-process tissue masks to remove noise and smooth boundaries."""
        
        processed_masks = {}
        
        for tissue_name, mask in tissue_masks.items():
            # Remove small isolated regions
            from skimage import morphology
            processed_mask = morphology.remove_small_objects(
                mask,
                min_size=self.min_cluster_size // 10,
                connectivity=3
            )
            
            # Light smoothing
            if np.sum(processed_mask) > 0:  # Only if mask is not empty
                structure = morphology.ball(radius=1)
                processed_mask = morphology.binary_opening(processed_mask, structure)
                processed_mask = morphology.binary_closing(processed_mask, structure)
            
            processed_masks[tissue_name] = processed_mask
        
        return processed_masks
    
    def get_tissue_statistics(
        self, 
        image: np.ndarray, 
        tissue_masks: Dict[str, np.ndarray]
    ) -> Dict[str, Dict[str, float]]:
        """Calculate statistics for each tissue type."""
        
        statistics = {}
        
        for tissue_name, mask in tissue_masks.items():
            tissue_voxels = image[mask > 0]
            
            if len(tissue_voxels) == 0:
                stats = {
                    'volume_voxels': 0,
                    'mean_intensity': 0.0,
                    'std_intensity': 0.0,
                    'min_intensity': 0.0,
                    'max_intensity': 0.0,
                }
            else:
                stats = {
                    'volume_voxels': len(tissue_voxels),
                    'mean_intensity': float(np.mean(tissue_voxels)),
                    'std_intensity': float(np.std(tissue_voxels)),
                    'min_intensity': float(np.min(tissue_voxels)),
                    'max_intensity': float(np.max(tissue_voxels)),
                }
            
            statistics[tissue_name] = stats
        
        return statistics


def quick_tissue_approximation(
    image: np.ndarray, 
    n_clusters: int = 3,
    verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Convenience function for quick tissue approximation.
    
    Args:
        image: 3D MRI image
        n_clusters: Number of tissue types (3 or 4)
        verbose: Print timing information
        
    Returns:
        Dictionary with tissue masks
    """
    approximator = TissueApproximator(n_clusters=n_clusters, verbose=verbose)
    return approximator.approximate_tissues(image)