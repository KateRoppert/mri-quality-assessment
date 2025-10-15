"""Batch segmentation pipeline for processing entire datasets."""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
import json
import csv
from datetime import datetime
import time

logger = logging.getLogger(__name__)


@dataclass
class PatientData:
    """Data for a single patient."""
    patient_id: str
    t1_path: Path
    t1c_path: Path
    t2_path: Path
    flair_path: Path
    gt_path: Optional[Path] = None  # Ground truth segmentation if available
    
    def has_all_modalities(self) -> bool:
        """Check if all required modalities are present."""
        return all([
            self.t1_path and self.t1_path.exists(),
            self.t1c_path and self.t1c_path.exists(),
            self.t2_path and self.t2_path.exists(),
            self.flair_path and self.flair_path.exists(),
        ])
    
    def has_ground_truth(self) -> bool:
        """Check if ground truth is available."""
        return self.gt_path is not None and self.gt_path.exists()


@dataclass
class SegmentationJob:
    """Record of a segmentation job."""
    patient_id: str
    status: str  # 'pending', 'processing', 'completed', 'failed'
    task_id: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: Optional[float] = None  # seconds
    result_path: Optional[Path] = None
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for saving."""
        data = asdict(self)
        # Convert datetime objects to strings
        if self.start_time:
            data['start_time'] = self.start_time.isoformat()
        if self.end_time:
            data['end_time'] = self.end_time.isoformat()
        # Convert Path to string
        if self.result_path:
            data['result_path'] = str(self.result_path)
        return data


class BatchSegmentationPipeline:
    """Pipeline for batch segmentation of multiple patients.
    
    This pipeline:
    - Discovers patients in dataset
    - Submits segmentation tasks
    - Tracks progress
    - Saves results and logs
    
    Usage:
        pipeline = BatchSegmentationPipeline(
            data_dir=Path("data/raw/BraTS2021"),
            output_dir=Path("data/processed/segmentations"),
            segmentation_client=client
        )
        
        results = pipeline.run(max_patients=10)
    """
    
    def __init__(
        self,
        data_dir: Path,
        output_dir: Path,
        segmentation_client,
        log_dir: Optional[Path] = None,
        model: str = "Unet+Folds",
    ):
        """Initialize batch segmentation pipeline.
        
        Args:
            data_dir: Directory containing patient data (e.g., BraTS2021)
            output_dir: Directory to save segmentation results
            segmentation_client: SegmentationClient instance
            log_dir: Directory for logs (default: output_dir/logs)
            model: Model name to use for segmentation
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.client = segmentation_client
        self.model = model
        
        # Setup logging
        if log_dir is None:
            log_dir = output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Job tracking
        self.jobs: List[SegmentationJob] = []
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        logger.info(f"Initialized BatchSegmentationPipeline")
        logger.info(f"  Data dir: {self.data_dir}")
        logger.info(f"  Output dir: {self.output_dir}")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Run ID: {self.run_id}")
    
    def discover_patients(self) -> List[PatientData]:
        """Discover all patients in dataset.
        
        Returns:
            List of PatientData objects
        """
        logger.info(f"Discovering patients in: {self.data_dir}")
        
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {self.data_dir}")
        
        patients = []
        
        # Find all patient directories
        patient_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        logger.info(f"Found {len(patient_dirs)} patient directories")
        
        for patient_dir in sorted(patient_dirs):
            patient_id = patient_dir.name
            
            # Look for required modalities
            # BraTS naming: BraTS2021_XXXXX_<modality>.nii.gz
            t1_files = list(patient_dir.glob("*_t1.nii.gz"))
            t1c_files = list(patient_dir.glob("*_t1ce.nii.gz"))
            t2_files = list(patient_dir.glob("*_t2.nii.gz"))
            flair_files = list(patient_dir.glob("*_flair.nii.gz"))
            
            # Ground truth (if available)
            gt_files = list(patient_dir.glob("*_seg.nii.gz"))
            
            if t1_files and t1c_files and t2_files and flair_files:
                patient = PatientData(
                    patient_id=patient_id,
                    t1_path=t1_files[0],
                    t1c_path=t1c_files[0],
                    t2_path=t2_files[0],
                    flair_path=flair_files[0],
                    gt_path=gt_files[0] if gt_files else None,
                )
                patients.append(patient)
                
                if logger.level <= logging.DEBUG:
                    logger.debug(f"  {patient_id}: T1={t1_files[0].name}, "
                               f"T1C={t1c_files[0].name}, T2={t2_files[0].name}, "
                               f"FLAIR={flair_files[0].name}, GT={gt_files[0].name if gt_files else 'N/A'}")
            else:
                logger.warning(f"  {patient_id}: Missing modalities (skipping)")
        
        logger.info(f"Discovered {len(patients)} complete patients")
        logger.info(f"  With ground truth: {sum(p.has_ground_truth() for p in patients)}")
        
        return patients
    
    def run(
        self,
        patients: Optional[List[PatientData]] = None,
        max_patients: Optional[int] = None,
        skip_existing: bool = True,
        delay_between_jobs: float = 0.5,  # Уменьшил с 1.0
        start_from: int = 0,  # NEW: возможность продолжить с определённого пациента
    ) -> List[SegmentationJob]:
        """Run batch segmentation pipeline.
        
        Args:
            patients: List of patients to process (if None, discover automatically)
            max_patients: Maximum number of patients to process (for testing)
            skip_existing: Skip patients with existing segmentation results
            delay_between_jobs: Delay in seconds between submitting jobs
            
        Returns:
            List of SegmentationJob records
        """
        # Discover patients if not provided
        if patients is None:
            patients = self.discover_patients()
        
        # Limit number of patients if requested
        if max_patients is not None:
            patients = patients[:max_patients]
            logger.info(f"Limiting to {max_patients} patients")
        
        # Skip to start position if specified
        if start_from > 0:
            logger.info(f"Starting from patient #{start_from}")
            patients = patients[start_from:]
        
        # Check server health
        if not self.client.check_server_health():
            raise RuntimeError("Segmentation server is not accessible")
        
        logger.info(f"Starting batch segmentation of {len(patients)} patients")
        logger.info(f"=" * 70)
        
        start_time = datetime.now()
        
        # Progress tracking
        total_to_process = len(patients)
        
        for i, patient in enumerate(patients, 1):
            logger.info(f"\n[{i}/{total_to_process}] Processing: {patient.patient_id}")
            logger.info(f"  Progress: {(i-1)/total_to_process*100:.1f}% complete")
            
            # Check if already processed
            expected_output = self.output_dir / f"{patient.patient_id}_segmentation.nii.gz"
            if skip_existing and expected_output.exists():
                logger.info(f"  Skipping (already processed): {expected_output}")
                job = SegmentationJob(
                    patient_id=patient.patient_id,
                    status='completed',
                    result_path=expected_output,
                )
                self.jobs.append(job)
                continue
            
            # Create job record
            job = SegmentationJob(
                patient_id=patient.patient_id,
                status='processing',
                start_time=datetime.now(),
            )
            self.jobs.append(job)
            
            try:
                # Submit segmentation task
                result, result_path = self.client.segment_async(
                    t1_path=patient.t1_path,
                    t1c_path=patient.t1c_path,
                    t2_path=patient.t2_path,
                    flair_path=patient.flair_path,
                    model=self.model,
                    patient_id=patient.patient_id,
                    output_dir=self.output_dir,
                )
                
                # Update job record
                job.status = 'completed'
                job.task_id = result.task_id
                job.result_path = result_path
                job.end_time = datetime.now()
                job.duration = (job.end_time - job.start_time).total_seconds()
                
                logger.info(f"  ✓ Completed in {job.duration:.1f}s")
                logger.info(f"  Result: {result_path}")
                
                # Calculate ETA
                if i > 1:  # Need at least 2 completed to estimate
                    completed_jobs = [j for j in self.jobs if j.status == 'completed' and j.duration]
                    if completed_jobs:
                        avg_time = sum(j.duration for j in completed_jobs) / len(completed_jobs)
                        remaining = total_to_process - i
                        eta_seconds = remaining * avg_time
                        eta_minutes = eta_seconds / 60
                        logger.info(f"  ETA: ~{eta_minutes:.1f} minutes remaining ({remaining} patients left)")
                
            except Exception as e:
                # Update job record with error
                job.status = 'failed'
                job.error = str(e)
                job.end_time = datetime.now()
                job.duration = (job.end_time - job.start_time).total_seconds()
                
                logger.error(f"  ✗ Failed: {e}")
            
            # Save progress after each patient
            self._save_progress()
            
            # Delay before next job (to avoid overwhelming server)
            if i < len(patients):
                time.sleep(delay_between_jobs)
        
        # Final summary
        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()
        
        self._print_summary(total_duration)
        self._save_final_report()
        
        return self.jobs
    
    def _save_progress(self):
        """Save current progress to file."""
        progress_file = self.log_dir / f"progress_{self.run_id}.json"
        
        data = {
            'run_id': self.run_id,
            'timestamp': datetime.now().isoformat(),
            'total_jobs': len(self.jobs),
            'completed': sum(1 for j in self.jobs if j.status == 'completed'),
            'failed': sum(1 for j in self.jobs if j.status == 'failed'),
            'jobs': [j.to_dict() for j in self.jobs],
        }
        
        with open(progress_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _save_final_report(self):
        """Save final report in multiple formats."""
        # JSON report
        json_file = self.log_dir / f"report_{self.run_id}.json"
        with open(json_file, 'w') as f:
            json.dump([j.to_dict() for j in self.jobs], f, indent=2)
        logger.info(f"\nSaved JSON report: {json_file}")
        
        # CSV report
        csv_file = self.log_dir / f"report_{self.run_id}.csv"
        with open(csv_file, 'w', newline='') as f:
            if self.jobs:
                writer = csv.DictWriter(f, fieldnames=self.jobs[0].to_dict().keys())
                writer.writeheader()
                for job in self.jobs:
                    writer.writerow(job.to_dict())
        logger.info(f"Saved CSV report: {csv_file}")
    
    def _print_summary(self, total_duration: float):
        """Print summary of batch processing."""
        completed = [j for j in self.jobs if j.status == 'completed']
        failed = [j for j in self.jobs if j.status == 'failed']
        
        logger.info(f"\n" + "=" * 70)
        logger.info("BATCH SEGMENTATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total patients: {len(self.jobs)}")
        logger.info(f"  Completed: {len(completed)} ({len(completed)/len(self.jobs)*100:.1f}%)")
        logger.info(f"  Failed: {len(failed)} ({len(failed)/len(self.jobs)*100:.1f}%)")
        logger.info(f"\nTotal duration: {total_duration/60:.1f} minutes")
        
        if completed:
            avg_duration = sum(j.duration for j in completed if j.duration) / len(completed)
            logger.info(f"Average per patient: {avg_duration:.1f}s")
        
        if failed:
            logger.info(f"\nFailed patients:")
            for job in failed:
                logger.info(f"  - {job.patient_id}: {job.error}")
        
        logger.info(f"\nResults saved to: {self.output_dir}")
        logger.info(f"Logs saved to: {self.log_dir}")
        logger.info("=" * 70)