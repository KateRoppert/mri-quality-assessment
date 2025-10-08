"""NIfTI image loader implementation."""

import numpy as np
from pathlib import Path


class NiftiImageLoader:
    """Load NIfTI images using nibabel."""
    
    def load_image(self, file_path: str) -> np.ndarray:
        """
        Load NIfTI image from file path.
        
        Args:
            file_path: Path to NIfTI file
            
        Returns:
            3D numpy array of image data
        """
        try:
            import nibabel as nib
        except ImportError:
            raise ImportError("nibabel is required for NIfTI loading")
        
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not path.suffix.lower() in ['.nii', '.gz']:
            raise ValueError(f"Invalid NIfTI file extension: {path.suffix}")
        
        try:
            nii_image = nib.load(file_path)
            image_data = nii_image.get_fdata()
            
            if image_data.size == 0:
                raise ValueError("Loaded image is empty")
            
            return image_data.astype(np.float32)
            
        except Exception as e:
            raise RuntimeError(f"Failed to load NIfTI file {file_path}: {e}")
