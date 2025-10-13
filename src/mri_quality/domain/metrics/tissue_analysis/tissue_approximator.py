"""Tissue approximation using K-means clustering for MRI quality assessment."""

import numpy as np
from typing import Tuple, Dict, Optional
import time
from sklearn.cluster import KMeans
from scipy import ndimage
from .brain_mask_estimator import BrainMaskEstimator


class TissueApproximator:
    """
    Fast tissue approximation using K-means clustering with modality-specific parameters.
    
    Separates brain tissue into CSF, Gray Matter, and White Matter regions
    for improved quality metric calculation.
    """
    
    def __init__(
        self,
        n_clusters: int = 3,
        brain_mask_method: str = "otsu_morphology", 
        downsample_factor: int = 3,  # Increased from 2 to 3
        min_cluster_size: int = 50,   # Reduced from 100
        use_fast_brain_mask: bool = True,  # New parameter
        modality: str = "unknown",  # New parameter for modality-specific clustering
        verbose: bool = False
    ):
        """
        Initialize tissue approximator with modality-specific parameters.
        
        Args:
            n_clusters: Number of tissue types (3: CSF/GM/WM, 4: CSF/GM/WM/Lesion)
            brain_mask_method: Method for brain mask estimation
            downsample_factor: Factor for downsampling during clustering (speed optimization)
            min_cluster_size: Minimum size for tissue regions
            use_fast_brain_mask: Use fast brain mask with minimal morphology
            modality: MRI modality for clustering optimization ("t1", "t1ce", "t2", "flair")
            verbose: Print timing and debug information
        """
        self.n_clusters = n_clusters
        self.brain_mask_method = brain_mask_method
        self.downsample_factor = downsample_factor
        self.min_cluster_size = min_cluster_size
        self.use_fast_brain_mask = use_fast_brain_mask
        self.modality = modality.lower()
        self.verbose = verbose
        
        # Initialize brain mask estimator with speed optimizations
        if use_fast_brain_mask:
            self.brain_mask_estimator = BrainMaskEstimator(
                method=brain_mask_method,
                min_brain_size=500,  # Reduced from 1000
                fill_holes=False,    # Disabled for speed
                verbose=False
            )
        else:
            self.brain_mask_estimator = BrainMaskEstimator(
                method=brain_mask_method, 
                verbose=False
            )
        
        if n_clusters not in [3, 4]:
            raise ValueError("Number of clusters must be 3 (CSF/GM/WM) or 4 (CSF/GM/WM/Lesion)")
        
        # Cache for brain mask to avoid recomputation
        self._cached_brain_mask = None
        self._cached_image_id = None
        
        # Setup modality-specific clustering configurations
        self._setup_modality_configs()
        
    def _setup_modality_configs(self):
        """Setup modality-specific clustering configurations based on MRI contrast physics."""
        
        self.modality_configs = {
            "t1": {
                "percentiles": [25, 55, 80],  # CSF dark, GM medium, WM bright
                "tissue_order": ["csf", "gm", "wm"],  # Low to high intensity
                "preprocessing": "standard",
                "description": "T1: WM bright, GM medium, CSF dark"
            },
            "t1ce": {
                "percentiles": [20, 50, 75],  # Account for contrast enhancement
                "tissue_order": ["csf", "gm", "wm"],  # Enhancement creates high intensity outliers
                "preprocessing": "robust",  # More robust to outliers
                "description": "T1CE: Enhanced lesions bright, WM bright, GM medium, CSF dark"
            },
            "t2": {
                "percentiles": [40, 65, 85],  # CSF very bright, need higher thresholds
                "tissue_order": ["wm", "gm", "csf"],  # REVERSED: WM dark, GM medium, CSF bright
                "preprocessing": "standard",
                "description": "T2: CSF very bright, GM bright, WM dark"
            },
            "flair": {
                "percentiles": [25, 60, 80],  # CSF suppressed, WM-GM contrast preserved
                "tissue_order": ["csf", "gm", "wm"],  # CSF suppressed, WM bright
                "preprocessing": "standard",
                "description": "FLAIR: CSF suppressed, WM bright, GM medium"
            },
            "unknown": {
                "percentiles": [20, 50, 80],  # Generic fallback
                "tissue_order": ["csf", "gm", "wm"],
                "preprocessing": "standard",
                "description": "Unknown modality: Generic clustering"
            }
        }
        
        # Get current modality config
        self.current_config = self.modality_configs.get(self.modality, self.modality_configs["unknown"])
        
        if self.verbose:
            print(f"Using modality config for '{self.modality}': {self.current_config['description']}")
    
    def _initialize_cluster_centers(self, intensities: np.ndarray) -> np.ndarray:
        """Initialize cluster centers based on modality-specific percentiles."""
        
        config = self.current_config
        percentiles = config["percentiles"]
        
        if self.n_clusters == 3:
            centers = np.percentile(intensities, percentiles)
        elif self.n_clusters == 4:
            # For 4 clusters, add high intensity cluster (e.g., enhancement, lesions)
            enhanced_percentiles = percentiles + [95]
            centers = np.percentile(intensities, enhanced_percentiles)
        else:
            # Generic approach
            centers = np.percentile(intensities, np.linspace(10, 90, self.n_clusters))
        
        if self.verbose:
            print(f"Initialized {self.n_clusters} cluster centers at intensities: {centers}")
        
        return centers
    
    def _assign_tissue_types(self, cluster_centers: np.ndarray) -> Dict[str, int]:
        """Assign tissue types to clusters based on modality-specific intensity relationships."""
        
        config = self.current_config
        tissue_order = config["tissue_order"]
        
        # Sort clusters by intensity (low to high)
        sorted_indices = np.argsort(cluster_centers)
        
        assignments = {}
        
        if self.n_clusters == 3:
            # Map sorted clusters to tissue types based on modality-specific order
            for i, tissue in enumerate(tissue_order):
                assignments[tissue] = sorted_indices[i]
                
        elif self.n_clusters == 4:
            # Extended assignment with potential lesion/enhancement
            for i, tissue in enumerate(tissue_order):
                assignments[tissue] = sorted_indices[i]
            # Highest intensity cluster is lesion/enhancement
            assignments['lesion'] = sorted_indices[3]
        
        if self.verbose:
            print(f"Tissue assignments for {self.modality}:")
            for tissue, cluster_id in assignments.items():
                intensity = cluster_centers[cluster_id]
                print(f"  {tissue}: cluster {cluster_id} (intensity {intensity:.1f})")
        
        return assignments
    
    def _preprocess_intensities(self, intensities: np.ndarray) -> np.ndarray:
        """Apply modality-specific preprocessing to intensities."""
        
        config = self.current_config
        preprocessing = config["preprocessing"]
        
        if preprocessing == "robust":
            # Remove extreme outliers (useful for T1CE with enhancement)
            lower_bound = np.percentile(intensities, 1)
            upper_bound = np.percentile(intensities, 99)
            intensities = np.clip(intensities, lower_bound, upper_bound)
            
            if self.verbose:
                print(f"Applied robust preprocessing: clipped to [{lower_bound:.1f}, {upper_bound:.1f}]")
        
        elif preprocessing == "normalize":
            # Normalize to 0-1 range (could be useful for some modalities)
            min_val = np.min(intensities)
            max_val = np.max(intensities)
            if max_val > min_val:
                intensities = (intensities - min_val) / (max_val - min_val) * 1000
        
        # "standard" preprocessing does nothing special
        
        return intensities
    
    def approximate_tissues(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Approximate tissue types in brain MRI with performance optimizations.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Dictionary with tissue masks: {'csf': mask, 'gm': mask, 'wm': mask, ...}
        """
        start_time = time.time()
        
        if len(image.shape) != 3:
            raise ValueError("Input must be 3D image")
        
        # Step 1: Get brain mask (with caching optimization)
        if self.verbose:
            print("Step 1: Getting brain mask...")
        
        mask_start = time.time()
        brain_mask = self._get_brain_mask_cached(image)
        mask_time = time.time() - mask_start
        
        brain_voxels = np.sum(brain_mask)
        
        if brain_voxels < self.min_cluster_size * self.n_clusters:
            raise ValueError(f"Brain region too small for tissue approximation: {brain_voxels} voxels")
        
        if self.verbose:
            print(f"Brain mask obtained in {mask_time:.3f}s")
        
        # Step 2: Downsample everything for clustering (major optimization)
        if self.verbose:
            print("Step 2: Downsampling for clustering...")
            
        downsample_start = time.time()
        downsampled_image, downsampled_mask = self._downsample_brain_region(image, brain_mask)
        clustering_intensities = downsampled_image[downsampled_mask > 0]
        downsample_time = time.time() - downsample_start
        
        if self.verbose:
            print(f"Downsampling completed in {downsample_time:.3f}s")
            print(f"Using {len(clustering_intensities)} voxels for clustering (vs {brain_voxels} original)")
        
        # Step 3: Fast K-means clustering  
        if self.verbose:
            print("Step 3: Fast K-means clustering...")
        
        cluster_start = time.time()
        cluster_labels, cluster_centers = self._perform_fast_clustering(clustering_intensities)
        cluster_time = time.time() - cluster_start
        
        # Step 4: Assign tissue types
        tissue_assignments = self._assign_tissue_types(cluster_centers)
        
        if self.verbose:
            print(f"Clustering completed in {cluster_time:.3f}s")
            print("Tissue assignments:", tissue_assignments)
        
        # Step 5: Create full-resolution tissue masks (optimized)
        masks_start = time.time()
        tissue_masks = self._create_tissue_masks_fast(
            image, brain_mask, downsampled_image, downsampled_mask,
            cluster_labels, cluster_centers, tissue_assignments
        )
        masks_time = time.time() - masks_start
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"Tissue approximation completed in {elapsed:.3f}s")
            print(f"  Brain mask: {mask_time:.3f}s")
            print(f"  Downsampling: {downsample_time:.3f}s") 
            print(f"  Clustering: {cluster_time:.3f}s")
            print(f"  Mask creation: {masks_time:.3f}s")
            
            for tissue, mask in tissue_masks.items():
                voxel_count = np.sum(mask)
                percentage = voxel_count / brain_voxels * 100
                print(f"  {tissue}: {voxel_count} voxels ({percentage:.1f}%)")
        
        return tissue_masks
    
    def _get_brain_mask_cached(self, image: np.ndarray) -> np.ndarray:
        """Get brain mask with caching to avoid recomputation."""
        
        # Create simple image ID for caching
        image_id = hash((image.shape, float(np.mean(image)), float(np.std(image))))
        
        # Check cache
        if (self._cached_image_id == image_id and 
            self._cached_brain_mask is not None):
            if self.verbose:
                print("Using cached brain mask")
            return self._cached_brain_mask
        
        # Compute new brain mask
        brain_mask = self.brain_mask_estimator.estimate_mask(image)
        
        # Cache result
        self._cached_image_id = image_id
        self._cached_brain_mask = brain_mask
        
        return brain_mask
    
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
    
    def _perform_fast_clustering(self, intensities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform optimized K-means clustering with modality-specific preprocessing."""
        
        # Apply modality-specific preprocessing
        preprocessed_intensities = self._preprocess_intensities(intensities)
        
        # Reshape for sklearn
        X = preprocessed_intensities.reshape(-1, 1)
        
        # Initialize K-means with modality-specific cluster centers
        init_centers = self._initialize_cluster_centers(preprocessed_intensities)
        
        # Perform clustering with optimized parameters
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            init=init_centers.reshape(-1, 1),
            n_init=1,      # Use our initialization (no random retries)
            max_iter=50,   # Reduced from 100 for speed
            tol=1e-3,      # Increased tolerance for faster convergence
            random_state=42
        )
        
        cluster_labels = kmeans.fit_predict(X)
        cluster_centers = kmeans.cluster_centers_.flatten()
        
        return cluster_labels, cluster_centers
    
    def _create_tissue_masks_fast(
        self,
        full_image: np.ndarray,
        full_brain_mask: np.ndarray,
        clustered_image: np.ndarray,
        clustered_mask: np.ndarray,
        cluster_labels: np.ndarray,
        cluster_centers: np.ndarray,
        tissue_assignments: Dict[str, int]
    ) -> Dict[str, np.ndarray]:
        """Create full-resolution tissue masks with performance optimizations."""
        
        tissue_masks = {}
        
        # Get all brain voxel positions once (optimization)
        brain_positions = np.where(full_brain_mask > 0)
        brain_intensities = full_image[brain_positions]
        
        # Vectorized nearest cluster assignment
        distances = np.abs(brain_intensities[:, np.newaxis] - cluster_centers[np.newaxis, :])
        nearest_clusters = np.argmin(distances, axis=1)
        
        # Create masks for each tissue type
        for tissue_name, cluster_id in tissue_assignments.items():
            tissue_mask = np.zeros_like(full_image, dtype=bool)
            
            # Find voxels belonging to this tissue
            tissue_voxel_indices = nearest_clusters == cluster_id
            
            # Set mask values (vectorized operation)
            tissue_positions = (
                brain_positions[0][tissue_voxel_indices],
                brain_positions[1][tissue_voxel_indices],
                brain_positions[2][tissue_voxel_indices]
            )
            
            tissue_mask[tissue_positions] = True
            
            # Light post-processing only if enabled
            if not self.use_fast_brain_mask:  # Skip post-processing for speed
                tissue_mask = self._postprocess_tissue_masks_light(tissue_mask)
            
            tissue_masks[tissue_name] = tissue_mask
        
        return tissue_masks
    
    def _postprocess_tissue_masks_light(self, mask: np.ndarray) -> np.ndarray:
        """Lightweight post-processing for tissue masks."""
        
        # Only remove very small isolated regions (minimal processing)
        from skimage import morphology
        
        if np.sum(mask) > self.min_cluster_size:
            processed_mask = morphology.remove_small_objects(
                mask,
                min_size=self.min_cluster_size // 20,  # Very permissive
                connectivity=1  # Reduced connectivity for speed
            )
            return processed_mask
        
        return mask
    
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
    modality: str = "unknown",
    verbose: bool = False
) -> Dict[str, np.ndarray]:
    """
    Convenience function for quick tissue approximation with modality awareness.
    
    Args:
        image: 3D MRI image
        n_clusters: Number of tissue types (3 or 4)
        modality: MRI modality for optimal clustering ("t1", "t1ce", "t2", "flair")
        verbose: Print timing information
        
    Returns:
        Dictionary with tissue masks
    """
    approximator = TissueApproximator(
        n_clusters=n_clusters, 
        modality=modality,
        verbose=verbose
    )
    return approximator.approximate_tissues(image)