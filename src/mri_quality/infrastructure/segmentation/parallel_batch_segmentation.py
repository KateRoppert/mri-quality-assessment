"""Parallel batch segmentation using threading for maximum GPU utilization."""

import logging
import threading
import queue
import time
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import json

logger = logging.getLogger(__name__)


@dataclass  
class PatientData:
    """Data for a single patient."""
    patient_id: str
    t1_path: Path
    t1c_path: Path
    t2_path: Path
    flair_path: Path
    gt_path: Optional[Path] = None


@dataclass
class SegmentationJob:
    """Record of a segmentation job."""
    patient_id: str
    status: str
    task_id: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: Optional[float] = None
    result_path: Optional[Path] = None
    error: Optional[str] = None


class ParallelBatchPipeline:
    """Parallel pipeline that keeps N segmentation jobs running simultaneously.
    
    This pipeline:
    - Maintains a pool of N active jobs (e.g., 3 for 3 GPUs)
    - Submits new jobs immediately when slots become available
    - Monitors all active jobs in parallel
    
    Usage:
        pipeline = ParallelBatchPipeline(
            client=segmentation_client,
            output_dir=Path("data/processed/segmentations"),
            max_parallel=3  # Number of GPUs
        )
        
        results = pipeline.run(patients)
    """
    
    def __init__(
        self,
        segmentation_client,
        output_dir: Path,
        max_parallel: int = 3,
        log_dir: Optional[Path] = None,
    ):
        """Initialize parallel pipeline.
        
        Args:
            segmentation_client: SegmentationClient instance
            output_dir: Output directory for results
            max_parallel: Maximum parallel jobs (should match server GPU count)
            log_dir: Directory for logs
        """
        self.client = segmentation_client
        self.output_dir = Path(output_dir)
        self.max_parallel = max_parallel
        
        if log_dir is None:
            log_dir = output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Job tracking
        self.jobs: Dict[str, SegmentationJob] = {}
        self.active_jobs: queue.Queue = queue.Queue()  # Currently running
        self.completed_jobs: List[SegmentationJob] = []
        self.failed_jobs: List[SegmentationJob] = []
        
        # Threading
        self.lock = threading.Lock()
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        logger.info(f"Initialized ParallelBatchPipeline")
        logger.info(f"  Max parallel jobs: {max_parallel}")
        logger.info(f"  Output dir: {output_dir}")
    
    def discover_patients(self, data_dir: Path) -> List[PatientData]:
        """Discover all patients in dataset."""
        logger.info(f"Discovering patients in: {data_dir}")
        
        patients = []
        patient_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        
        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            
            t1 = list(patient_dir.glob("*_t1.nii.gz"))
            t1c = list(patient_dir.glob("*_t1ce.nii.gz"))
            t2 = list(patient_dir.glob("*_t2.nii.gz"))
            flair = list(patient_dir.glob("*_flair.nii.gz"))
            gt = list(patient_dir.glob("*_seg.nii.gz"))
            
            if t1 and t1c and t2 and flair:
                patients.append(PatientData(
                    patient_id=patient_id,
                    t1_path=t1[0],
                    t1c_path=t1c[0],
                    t2_path=t2[0],
                    flair_path=flair[0],
                    gt_path=gt[0] if gt else None,
                ))
        
        logger.info(f"Discovered {len(patients)} patients")
        return patients
    
    def run(
        self,
        patients: List[PatientData],
        skip_existing: bool = True,
    ) -> List[SegmentationJob]:
        """Run parallel batch segmentation.
        
        Args:
            patients: List of patients to process
            skip_existing: Skip patients with existing results
            
        Returns:
            List of all jobs
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"PARALLEL BATCH SEGMENTATION")
        logger.info(f"{'='*70}")
        logger.info(f"Total patients: {len(patients)}")
        logger.info(f"Max parallel: {self.max_parallel}")
        logger.info(f"{'='*70}\n")
        
        # Filter patients
        to_process = []
        for patient in patients:
            result_file = self.output_dir / f"{patient.patient_id}_segmentation.nii.gz"
            if skip_existing and result_file.exists():
                logger.info(f"Skipping {patient.patient_id} (exists)")
                job = SegmentationJob(
                    patient_id=patient.patient_id,
                    status='completed',
                    result_path=result_file,
                )
                self.jobs[patient.patient_id] = job
                self.completed_jobs.append(job)
            else:
                to_process.append(patient)
        
        if not to_process:
            logger.info("All patients already processed!")
            return list(self.jobs.values())
        
        logger.info(f"Need to process: {len(to_process)} patients\n")
        
        # Create queue of patients to process
        patient_queue = queue.Queue()
        for patient in to_process:
            patient_queue.put(patient)
        
        start_time = time.time()
        
        # Start worker threads
        workers = []
        for i in range(self.max_parallel):
            worker = threading.Thread(
                target=self._worker_thread,
                args=(patient_queue, i),
                daemon=True
            )
            worker.start()
            workers.append(worker)
            logger.info(f"Started worker thread {i+1}/{self.max_parallel}")
        
        # Wait for all workers to finish
        for worker in workers:
            worker.join()
        
        elapsed = time.time() - start_time
        
        # Final summary
        self._print_summary(elapsed, len(to_process))
        self._save_results()
        
        return list(self.jobs.values())
    
    def _worker_thread(self, patient_queue: queue.Queue, worker_id: int):
        """Worker thread that processes patients from queue."""
        logger.info(f"Worker {worker_id} started")
        
        while True:
            try:
                # Get next patient (non-blocking with timeout)
                patient = patient_queue.get(timeout=1)
            except queue.Empty:
                # No more patients
                logger.info(f"Worker {worker_id} finished (queue empty)")
                break
            
            try:
                self._process_patient(patient, worker_id)
            except Exception as e:
                logger.error(f"Worker {worker_id} error processing {patient.patient_id}: {e}")
                with self.lock:
                    job = SegmentationJob(
                        patient_id=patient.patient_id,
                        status='failed',
                        error=str(e),
                    )
                    self.jobs[patient.patient_id] = job
                    self.failed_jobs.append(job)
            finally:
                patient_queue.task_done()
    
    def _process_patient(self, patient: PatientData, worker_id: int):
        """Process a single patient."""
        patient_id = patient.patient_id
        
        # Create job record
        job = SegmentationJob(
            patient_id=patient_id,
            status='processing',
            start_time=datetime.now(),
        )
        
        with self.lock:
            self.jobs[patient_id] = job
            remaining = sum(1 for j in self.jobs.values() 
                          if j.status in ['pending', 'processing'])
            completed = len(self.completed_jobs)
            total = completed + remaining
            logger.info(f"[Worker {worker_id}] Processing {patient_id} "
                       f"({completed}/{total} completed)")
        
        try:
            # Submit and wait for completion
            result, result_path = self.client.segment_async(
                t1_path=patient.t1_path,
                t1c_path=patient.t1c_path,
                t2_path=patient.t2_path,
                flair_path=patient.flair_path,
                model=self.client.model if hasattr(self.client, 'model') else "Unet+Folds",
                patient_id=patient_id,
                output_dir=self.output_dir,
            )
            
            # Update job
            job.status = 'completed'
            job.task_id = result.task_id
            job.result_path = result_path
            job.end_time = datetime.now()
            job.duration = (job.end_time - job.start_time).total_seconds()
            
            with self.lock:
                self.completed_jobs.append(job)
                
                # Calculate ETA
                if len(self.completed_jobs) > 0:
                    avg_time = sum(j.duration for j in self.completed_jobs 
                                 if j.duration) / len(self.completed_jobs)
                    remaining = sum(1 for j in self.jobs.values() 
                                  if j.status == 'processing')
                    eta_minutes = (remaining * avg_time) / 60 / self.max_parallel
                    
                    logger.info(f"[Worker {worker_id}] ✓ {patient_id} completed "
                              f"in {job.duration:.1f}s | ETA: ~{eta_minutes:.1f}min")
                else:
                    logger.info(f"[Worker {worker_id}] ✓ {patient_id} completed "
                              f"in {job.duration:.1f}s")
        
        except Exception as e:
            job.status = 'failed'
            job.error = str(e)
            job.end_time = datetime.now()
            job.duration = (job.end_time - job.start_time).total_seconds()
            
            with self.lock:
                self.failed_jobs.append(job)
                logger.error(f"[Worker {worker_id}] ✗ {patient_id} failed: {e}")
    
    def _print_summary(self, elapsed: float, total_processed: int):
        """Print processing summary."""
        logger.info(f"\n{'='*70}")
        logger.info("PARALLEL BATCH SUMMARY")
        logger.info(f"{'='*70}")
        logger.info(f"Total patients: {len(self.jobs)}")
        logger.info(f"  Completed: {len(self.completed_jobs)} "
                   f"({len(self.completed_jobs)/len(self.jobs)*100:.1f}%)")
        logger.info(f"  Failed: {len(self.failed_jobs)} "
                   f"({len(self.failed_jobs)/len(self.jobs)*100:.1f}%)")
        logger.info(f"\nTotal wall time: {elapsed/60:.1f} minutes")
        
        if self.completed_jobs:
            avg_time = sum(j.duration for j in self.completed_jobs 
                         if j.duration) / len(self.completed_jobs)
            logger.info(f"Average per patient: {avg_time:.1f}s")
            
            # Speedup calculation
            sequential_time = total_processed * avg_time
            speedup = sequential_time / elapsed if elapsed > 0 else 0
            logger.info(f"Effective speedup: {speedup:.1f}x "
                       f"(processed {self.max_parallel} simultaneously)")
        
        if self.failed_jobs:
            logger.info(f"\nFailed patients:")
            for job in self.failed_jobs[:10]:
                logger.info(f"  - {job.patient_id}: {job.error}")
            if len(self.failed_jobs) > 10:
                logger.info(f"  ... and {len(self.failed_jobs)-10} more")
        
        logger.info(f"\nResults: {self.output_dir}")
        logger.info(f"{'='*70}")
    
    def _save_results(self):
        """Save results to JSON."""
        results_file = self.log_dir / f"parallel_results_{self.run_id}.json"
        
        data = {
            'total': len(self.jobs),
            'completed': len(self.completed_jobs),
            'failed': len(self.failed_jobs),
            'max_parallel': self.max_parallel,
            'jobs': {
                pid: {
                    'status': job.status,
                    'task_id': job.task_id,
                    'duration': job.duration,
                    'error': job.error,
                }
                for pid, job in self.jobs.items()
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Results saved to: {results_file}")