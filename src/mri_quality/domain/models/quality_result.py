"""Domain model for quality assessment results.

This module defines the structure for storing and exporting quality assessment results.
Supports both production use (simple access) and research use (detailed export/analysis).
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import json


@dataclass
class QualityAssessmentResult:
    """Structured result from MRI quality assessment.
    
    This class stores all metrics computed during quality assessment and provides
    methods for exporting results in various formats for both production pipelines
    and research analysis.
    
    Attributes:
        modality: MRI modality (T1, T2, FLAIR, T1CE)
        mode: Assessment mode ('express' or 'refined')
        metrics: Dictionary of all computed metrics
        execution_time: Total processing time in seconds
        timestamp: When assessment was performed
        image_shape: Shape of the assessed image (z, y, x)
        warnings: List of warnings encountered during assessment
        metadata: Additional metadata (file path, patient ID, etc.)
    """
    
    modality: str
    mode: str
    metrics: Dict[str, float]
    execution_time: float
    timestamp: datetime = field(default_factory=datetime.now)
    image_shape: Optional[tuple] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Placeholders for future ML-based assessment (Stage 4)
    quality_score: Optional[float] = None  # 0-100 score from ML model
    quality_grade: Optional[str] = None    # 'excellent', 'good', 'acceptable', 'poor'
    predicted_dice: Optional[float] = None # Predicted segmentation quality
    
    def __post_init__(self):
        """Validate inputs after initialization."""
        valid_modalities = ['T1', 'T2', 'FLAIR', 'T1CE']
        if self.modality.upper() not in valid_modalities:
            raise ValueError(f"Invalid modality: {self.modality}. Must be one of {valid_modalities}")
        
        valid_modes = ['express', 'refined']
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid mode: {self.mode}. Must be one of {valid_modes}")
    
    # ========== Metric Access ==========
    
    def get_metric(self, name: str, default: Optional[float] = None) -> Optional[float]:
        """Get a specific metric value.
        
        Args:
            name: Metric name
            default: Default value if metric not found
            
        Returns:
            Metric value or default
        """
        return self.metrics.get(name, default)
    
    def get_express_metrics(self) -> Dict[str, float]:
        """Get only express-mode metrics.
        
        Returns:
            Dictionary of express metrics
        """
        express_metric_names = [
            'snr_basic', 'entropy', 'contrast_index', 'gradient_sharpness',
            'intensity_uniformity', 'inter_slice_correlation', 'noise_level'
        ]
        return {k: v for k, v in self.metrics.items() if k in express_metric_names}
    
    def get_refined_metrics(self) -> Dict[str, float]:
        """Get only refined-mode metrics.
        
        Returns:
            Dictionary of refined metrics
        """
        refined_metric_names = [
            'snr_enhanced', 'snr_enhanced_fast', 'snr_enhanced_detailed',
            'ssim_cross_slice', 'ssim_local_variance', 'ssim_combined',
            'tissue_csf_mean', 'tissue_gm_mean', 'tissue_wm_mean',
            'tissue_analysis'
        ]
        return {k: v for k, v in self.metrics.items() if k in refined_metric_names}
    
    def get_all_metrics(self) -> Dict[str, float]:
        """Get all computed metrics.
        
        Returns:
            Complete metrics dictionary
        """
        return self.metrics.copy()
    
    # ========== Quality Status (Placeholders for Stage 4) ==========
    
    def is_acceptable(self) -> Optional[bool]:
        """Check if quality is acceptable for segmentation.
        
        This will be implemented in Stage 4 using ML model predictions.
        For now, returns None (unknown).
        
        Returns:
            True if acceptable, False if poor, None if not yet determined
        """
        if self.quality_grade is not None:
            return self.quality_grade in ['excellent', 'good', 'acceptable']
        return None
    
    def get_issues(self) -> List[str]:
        """Get list of quality issues detected.
        
        This will be enhanced in Stage 4 with ML-based issue detection.
        For now, returns warnings.
        
        Returns:
            List of detected issues
        """
        return self.warnings.copy()
    
    # ========== Export Methods ==========
    
    def to_dict(self, include_metadata: bool = True) -> Dict[str, Any]:
        """Convert result to dictionary.
        
        Args:
            include_metadata: Whether to include metadata field
            
        Returns:
            Dictionary representation
        """
        data = {
            'modality': self.modality,
            'mode': self.mode,
            'execution_time': self.execution_time,
            'timestamp': self.timestamp.isoformat(),
            'image_shape': self.image_shape,
            'metrics': self.metrics,
            'warnings': self.warnings,
            'quality_score': self.quality_score,
            'quality_grade': self.quality_grade,
            'predicted_dice': self.predicted_dice,
        }
        
        if include_metadata:
            data['metadata'] = self.metadata
        
        return data
    
    def to_json(self, path: Optional[Path] = None, indent: int = 2) -> str:
        """Export result to JSON format.
        
        Args:
            path: Optional path to save JSON file
            indent: JSON indentation level
            
        Returns:
            JSON string
        """
        json_str = json.dumps(self.to_dict(), indent=indent)
        
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'w') as f:
                f.write(json_str)
        
        return json_str
    
    def to_csv_row(self) -> Dict[str, Any]:
        """Convert result to a flat dictionary suitable for CSV export.
        
        This flattens nested structures for easy CSV writing and analysis.
        
        Returns:
            Flat dictionary with all data
        """
        row = {
            'modality': self.modality,
            'mode': self.mode,
            'execution_time': self.execution_time,
            'timestamp': self.timestamp.isoformat(),
            'image_shape_z': self.image_shape[0] if self.image_shape else None,
            'image_shape_y': self.image_shape[1] if self.image_shape else None,
            'image_shape_x': self.image_shape[2] if self.image_shape else None,
            'quality_score': self.quality_score,
            'quality_grade': self.quality_grade,
            'predicted_dice': self.predicted_dice,
            'n_warnings': len(self.warnings),
        }
        
        # Add all metrics with metric_ prefix
        for metric_name, value in self.metrics.items():
            row[f'metric_{metric_name}'] = value
        
        # Add metadata with meta_ prefix
        for key, value in self.metadata.items():
            row[f'meta_{key}'] = value
        
        return row
    
    def summary(self) -> str:
        """Generate a human-readable summary.
        
        Returns:
            Formatted summary string
        """
        lines = [
            f"Quality Assessment Result",
            f"=" * 50,
            f"Modality: {self.modality}",
            f"Mode: {self.mode}",
            f"Execution time: {self.execution_time:.3f}s",
            f"Image shape: {self.image_shape}",
            f"",
            f"Metrics ({len(self.metrics)}):",
        ]
        
        # Group metrics by category
        express_metrics = self.get_express_metrics()
        refined_metrics = self.get_refined_metrics()
        
        if express_metrics:
            lines.append(f"  Express metrics:")
            for name, value in express_metrics.items():
                lines.append(f"    {name}: {value:.4f}")
        
        if refined_metrics:
            lines.append(f"  Refined metrics:")
            for name, value in refined_metrics.items():
                lines.append(f"    {name}: {value:.4f}")
        
        if self.warnings:
            lines.append(f"")
            lines.append(f"Warnings ({len(self.warnings)}):")
            for warning in self.warnings:
                lines.append(f"  - {warning}")
        
        # Future ML predictions (Stage 4)
        if self.quality_score is not None:
            lines.append(f"")
            lines.append(f"Quality Assessment (ML-based):")
            lines.append(f"  Score: {self.quality_score:.1f}/100")
            lines.append(f"  Grade: {self.quality_grade}")
            if self.predicted_dice is not None:
                lines.append(f"  Predicted Dice: {self.predicted_dice:.3f}")
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"QualityAssessmentResult(modality={self.modality}, mode={self.mode}, "
                f"n_metrics={len(self.metrics)}, time={self.execution_time:.3f}s)")


class QualityAssessmentResultCollection:
    """Collection of multiple quality assessment results for batch analysis.
    
    This class is useful for research purposes when analyzing multiple images
    or comparing results across different modalities/modes.
    """
    
    def __init__(self):
        """Initialize empty collection."""
        self.results: List[QualityAssessmentResult] = []
    
    def add(self, result: QualityAssessmentResult):
        """Add a result to the collection.
        
        Args:
            result: QualityAssessmentResult to add
        """
        self.results.append(result)
    
    def to_csv(self, path: Path):
        """Export all results to CSV file.
        
        Args:
            path: Path to save CSV file
        """
        import csv
        
        if not self.results:
            raise ValueError("No results to export")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Get all possible columns from all results
        all_keys = set()
        rows = []
        for result in self.results:
            row = result.to_csv_row()
            rows.append(row)
            all_keys.update(row.keys())
        
        # Sort columns for consistent output
        fieldnames = sorted(all_keys)
        
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    
    def to_json(self, path: Path):
        """Export all results to JSON file.
        
        Args:
            path: Path to save JSON file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = [result.to_dict() for result in self.results]
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def get_metrics_dataframe(self):
        """Convert all results to pandas DataFrame.
        
        Requires pandas to be installed.
        
        Returns:
            DataFrame with all results and metrics
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for this method. Install with: pip install pandas")
        
        rows = [result.to_csv_row() for result in self.results]
        return pd.DataFrame(rows)
    
    def summary(self) -> str:
        """Generate summary statistics across all results.
        
        Returns:
            Formatted summary string
        """
        if not self.results:
            return "Empty collection"
        
        lines = [
            f"Quality Assessment Collection Summary",
            f"=" * 50,
            f"Total results: {len(self.results)}",
            f"Modalities: {set(r.modality for r in self.results)}",
            f"Modes: {set(r.mode for r in self.results)}",
            f"Average execution time: {sum(r.execution_time for r in self.results) / len(self.results):.3f}s",
            f"Total warnings: {sum(len(r.warnings) for r in self.results)}",
        ]
        
        return "\n".join(lines)
    
    def __len__(self) -> int:
        """Number of results in collection."""
        return len(self.results)
    
    def __repr__(self) -> str:
        """String representation."""
        return f"QualityAssessmentResultCollection(n_results={len(self.results)})"