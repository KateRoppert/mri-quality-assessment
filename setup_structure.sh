#!/bin/bash

echo "🚀 Creating SOLID-based project structure..."

# Create directory structure
mkdir -p src/mri_quality/domain/{entities,protocols,metrics,services}
mkdir -p src/mri_quality/application/use_cases
mkdir -p src/mri_quality/infrastructure/{loaders,repositories}
mkdir -p src/mri_quality/presentation/api
mkdir -p tests/{unit,integration,fixtures}
mkdir -p notebooks
mkdir -p data/{raw,processed,results}
mkdir -p configs
mkdir -p scripts
mkdir -p docs

echo "📁 Directory structure created"

# Create __init__.py files
touch src/mri_quality/__init__.py
touch src/mri_quality/domain/__init__.py
touch src/mri_quality/domain/metrics/__init__.py
touch src/mri_quality/domain/services/__init__.py
touch src/mri_quality/application/__init__.py
touch src/mri_quality/application/use_cases/__init__.py
touch src/mri_quality/infrastructure/__init__.py
touch src/mri_quality/infrastructure/loaders/__init__.py
touch src/mri_quality/infrastructure/repositories/__init__.py
touch src/mri_quality/presentation/__init__.py
touch src/mri_quality/presentation/api/__init__.py
touch tests/__init__.py
touch tests/unit/__init__.py
touch tests/integration/__init__.py

echo "📝 __init__.py files created"

# Create domain entities
cat > src/mri_quality/domain/entities.py << 'EOF'
"""Domain entities for MRI quality assessment."""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any


@dataclass
class Patient:
    """Patient entity with MRI modalities."""
    
    patient_id: str
    modalities: Dict[str, str]  # modality_name -> file_path
    
    def __post_init__(self):
        if not self.patient_id:
            raise ValueError("Patient ID cannot be empty")
        if not self.modalities:
            raise ValueError("Patient must have at least one modality")


@dataclass
class QualityMetrics:
    """Quality metrics for a specific patient and modality."""
    
    patient_id: str
    modality: str
    metrics: Dict[str, float]
    timestamp: datetime
    
    def __post_init__(self):
        if not self.patient_id:
            raise ValueError("Patient ID cannot be empty")
        if not self.modality:
            raise ValueError("Modality cannot be empty")
        if not self.metrics:
            raise ValueError("Metrics cannot be empty")


@dataclass
class SegmentationQuality:
    """Segmentation quality metrics."""
    
    patient_id: str
    dice_score: float
    iou_score: float
    hausdorff_distance: float
    
    def is_good_quality(self, threshold: float = 0.85) -> bool:
        """Determine if segmentation quality is good based on Dice score."""
        return self.dice_score >= threshold
EOF

# Create domain protocols
cat > src/mri_quality/domain/protocols.py << 'EOF'
"""Protocols (interfaces) for MRI quality assessment."""

from typing import Protocol, Dict, Any
import numpy as np

from .entities import QualityMetrics, Patient


class ImageLoader(Protocol):
    """Protocol for loading medical images."""
    
    def load_image(self, file_path: str) -> np.ndarray:
        """Load image from file path."""
        ...


class MetricCalculator(Protocol):
    """Protocol for calculating quality metrics."""
    
    def calculate(self, image: np.ndarray) -> float:
        """Calculate metric value for given image."""
        ...
    
    @property
    def name(self) -> str:
        """Get metric name."""
        ...


class DataRepository(Protocol):
    """Protocol for data persistence."""
    
    def save_metrics(self, metrics: QualityMetrics) -> None:
        """Save quality metrics."""
        ...
    
    def load_metrics(self, patient_id: str, modality: str) -> QualityMetrics:
        """Load quality metrics for patient and modality."""
        ...
    
    def get_all_patients(self) -> list[Patient]:
        """Get all patients."""
        ...
EOF

# Create base metric calculator
cat > src/mri_quality/domain/metrics/base.py << 'EOF'
"""Base classes for metric calculators."""

from abc import ABC, abstractmethod
import numpy as np


class BaseMetricCalculator(ABC):
    """Abstract base class for metric calculators."""
    
    def __init__(self, name: str):
        self._name = name
    
    @property
    def name(self) -> str:
        return self._name
    
    @abstractmethod
    def calculate(self, image: np.ndarray) -> float:
        """Calculate metric value for given image."""
        pass
    
    def _validate_image(self, image: np.ndarray) -> None:
        """Validate input image."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be numpy array")
        if image.size == 0:
            raise ValueError("Image cannot be empty")
        if len(image.shape) not in [2, 3]:
            raise ValueError("Image must be 2D or 3D")
EOF

# Create SNR calculator
cat > src/mri_quality/domain/metrics/snr_calculator.py << 'EOF'
"""Signal-to-Noise Ratio calculator."""

import numpy as np
from .base import BaseMetricCalculator


class GlobalSNRCalculator(BaseMetricCalculator):
    """Calculate Global Signal-to-Noise Ratio without skull stripping."""
    
    def __init__(self, threshold_percentile: float = 10):
        super().__init__("global_snr")
        self.threshold_percentile = threshold_percentile
        
        if not 0 < threshold_percentile < 50:
            raise ValueError("Threshold percentile must be between 0 and 50")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate Global SNR using simple thresholding.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            SNR value as float
        """
        self._validate_image(image)
        
        # Remove zero/negative values
        positive_voxels = image[image > 0]
        if len(positive_voxels) == 0:
            return 0.0
        
        # Calculate threshold to separate signal from noise
        threshold = np.percentile(positive_voxels, self.threshold_percentile)
        
        # Signal region: voxels above threshold
        signal_region = image[image > threshold]
        if len(signal_region) == 0:
            return 0.0
        
        # Noise region: voxels below threshold but above zero
        noise_region = image[(image > 0) & (image <= threshold)]
        if len(noise_region) == 0:
            return float('inf')
        
        # Calculate SNR
        signal_mean = np.mean(signal_region)
        noise_std = np.std(noise_region)
        
        return signal_mean / noise_std if noise_std > 0 else float('inf')
EOF

# Create entropy calculator
cat > src/mri_quality/domain/metrics/entropy_calculator.py << 'EOF'
"""Image entropy calculator."""

import numpy as np
from scipy.stats import entropy
from .base import BaseMetricCalculator


class EntropyCalculator(BaseMetricCalculator):
    """Calculate image entropy as quality metric."""
    
    def __init__(self, bins: int = 256):
        super().__init__("entropy")
        self.bins = bins
        
        if bins <= 0:
            raise ValueError("Number of bins must be positive")
    
    def calculate(self, image: np.ndarray) -> float:
        """
        Calculate normalized entropy of image intensity distribution.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Entropy value as float
        """
        self._validate_image(image)
        
        # Remove zero values and flatten
        positive_voxels = image[image > 0].flatten()
        if len(positive_voxels) == 0:
            return 0.0
        
        # Calculate histogram
        hist, _ = np.histogram(positive_voxels, bins=self.bins, density=True)
        
        # Remove zero bins and normalize
        hist = hist[hist > 0]
        hist = hist / np.sum(hist)
        
        # Calculate entropy
        return entropy(hist, base=2)
EOF

# Create quality assessment service
cat > src/mri_quality/domain/services/quality_assessment.py << 'EOF'
"""Quality assessment service."""

from typing import List, Dict
import numpy as np

from ..protocols import MetricCalculator


class QualityAssessmentService:
    """Service for assessing image quality using multiple metrics."""
    
    def __init__(self, calculators: List[MetricCalculator]):
        if not calculators:
            raise ValueError("At least one calculator must be provided")
        
        self._calculators = calculators
        self._validate_unique_names()
    
    def _validate_unique_names(self) -> None:
        """Ensure all calculators have unique names."""
        names = [calc.name for calc in self._calculators]
        if len(names) != len(set(names)):
            raise ValueError("All metric calculators must have unique names")
    
    def assess_quality(self, image: np.ndarray) -> Dict[str, float]:
        """
        Assess image quality using all configured calculators.
        
        Args:
            image: 3D numpy array of MRI image
            
        Returns:
            Dictionary mapping metric names to values
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be numpy array")
        
        results = {}
        for calculator in self._calculators:
            try:
                results[calculator.name] = calculator.calculate(image)
            except Exception as e:
                # Log error and set metric to 0 (could be configurable)
                print(f"Error calculating {calculator.name}: {e}")
                results[calculator.name] = 0.0
        
        return results
    
    @property
    def available_metrics(self) -> List[str]:
        """Get list of available metric names."""
        return [calc.name for calc in self._calculators]
EOF

# Create NIfTI loader
cat > src/mri_quality/infrastructure/loaders/nifti_loader.py << 'EOF'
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
EOF

# Create use case
cat > src/mri_quality/application/use_cases/process_patient.py << 'EOF'
"""Use case for processing patient MRI data."""

from datetime import datetime
from typing import Dict, Any

from ...domain.entities import Patient, QualityMetrics
from ...domain.protocols import ImageLoader, DataRepository
from ...domain.services.quality_assessment import QualityAssessmentService


class ProcessPatientUseCase:
    """Use case for processing a single patient's MRI data."""
    
    def __init__(
        self,
        image_loader: ImageLoader,
        quality_service: QualityAssessmentService,
        data_repository: DataRepository
    ):
        self._image_loader = image_loader
        self._quality_service = quality_service
        self._data_repository = data_repository
    
    def execute(self, patient: Patient) -> Dict[str, QualityMetrics]:
        """
        Process all modalities for a patient.
        
        Args:
            patient: Patient entity with modalities
            
        Returns:
            Dictionary mapping modality names to quality metrics
        """
        results = {}
        
        for modality, file_path in patient.modalities.items():
            try:
                # Load image
                image = self._image_loader.load_image(file_path)
                
                # Calculate quality metrics
                metrics = self._quality_service.assess_quality(image)
                
                # Create quality metrics entity
                quality_metrics = QualityMetrics(
                    patient_id=patient.patient_id,
                    modality=modality,
                    metrics=metrics,
                    timestamp=datetime.now()
                )
                
                # Save metrics
                self._data_repository.save_metrics(quality_metrics)
                
                results[modality] = quality_metrics
                
            except Exception as e:
                print(f"Error processing {patient.patient_id} {modality}: {e}")
                # Could implement error handling strategy here
                
        return results
EOF

# Create basic test files
cat > tests/unit/test_snr_calculator.py << 'EOF'
"""Tests for SNR calculator."""

import pytest
import numpy as np
from src.mri_quality.domain.metrics.snr_calculator import GlobalSNRCalculator


class TestGlobalSNRCalculator:
    
    def test_initialization(self):
        calc = GlobalSNRCalculator()
        assert calc.name == "global_snr"
        assert calc.threshold_percentile == 10
    
    def test_invalid_percentile(self):
        with pytest.raises(ValueError):
            GlobalSNRCalculator(threshold_percentile=0)
        
        with pytest.raises(ValueError):
            GlobalSNRCalculator(threshold_percentile=50)
    
    def test_empty_image(self):
        calc = GlobalSNRCalculator()
        empty_image = np.array([])
        
        with pytest.raises(ValueError):
            calc.calculate(empty_image)
    
    def test_uniform_image(self):
        calc = GlobalSNRCalculator()
        # Uniform image should have very high SNR
        uniform_image = np.ones((10, 10, 10)) * 100
        snr = calc.calculate(uniform_image)
        assert snr > 50  # High SNR expected
    
    def test_noisy_image(self):
        calc = GlobalSNRCalculator()
        # Create image with signal and noise
        np.random.seed(42)
        signal = np.ones((10, 10, 10)) * 100
        noise = np.random.normal(0, 10, (10, 10, 10))
        noisy_image = signal + noise
        noisy_image[noisy_image < 0] = 0  # Remove negative values
        
        snr = calc.calculate(noisy_image)
        assert 0 < snr < 50  # Moderate SNR expected
EOF

# Create config file
cat > configs/config.yaml << 'EOF'
# MRI Quality Assessment Configuration

# Data paths
data:
  brats_path: "data/raw/BraTS2021"
  output_path: "data/processed"
  
# Metric calculation settings
metrics:
  snr:
    threshold_percentile: 10
  entropy:
    bins: 256
    
# Quality thresholds
quality:
  dice_threshold: 0.85
  confidence_threshold: 0.9

# Model settings
model:
  express_mode_timeout: 2.0  # seconds
  refined_mode_timeout: 5.0  # seconds
EOF

# Create requirements.txt
cat > requirements.txt << 'EOF'
numpy>=1.21.0
scipy>=1.7.0
nibabel>=3.2.0
scikit-image>=0.18.0
pandas>=1.3.0
scikit-learn>=1.0.0
lightgbm>=3.2.0
pyyaml>=5.4.0
pytest>=6.2.0
jupyter>=1.0.0
python-dateutil>=2.8.0
EOF

# Update .gitignore
cat >> .gitignore << 'EOF'

# Data files
data/
*.nii
*.nii.gz

# Results and models
results/
models/
*.pkl
*.joblib

# Jupyter notebook checkpoints
.ipynb_checkpoints/

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.env

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
EOF

echo "✅ Project structure created successfully!"
echo ""
echo "Next steps:"
echo "1. Run: chmod +x setup_structure.sh"
echo "2. Run: ./setup_structure.sh"
echo "3. Install dependencies: pip install -r requirements.txt"
echo "4. Install package in dev mode: pip install -e ."
echo "5. Run tests: pytest tests/"
echo ""
echo "🎉 Ready to start coding!"