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
