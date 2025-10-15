"""Async batch segmentation pipeline for maximum throughput."""

import asyncio
import aiohttp
import aiofiles
import logging
from pathlib import Path
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
import json
from datetime import datetime
import time

logger = logging.getLogger(__name__)


@dataclass
class AsyncSegmentationJob:
    """Job record for async segmentation."""
    patient_id: str
    status: str  # 'pending', 'submitted', 'processing', 'completed', 'failed'
    task_id: Optional[str] = None
    submit_time: Optional[datetime] = None
    complete_time: Optional[datetime] = None
    duration: Optional[float] = None
    result_path: Optional[Path] = None
    error: Optional[str] = None
    progress: int = 0


class AsyncBatchSegmentationPipeline:
    """Async pipeline for maximum throughput batch segmentation.
    
    This pipeline:
    - Submits ALL tasks quickly to server queue
    - Monitors progress of all tasks in parallel
    - Downloads results as they complete
    
    Advantages:
    - Much faster than sequential processing
    - Server queue handles load balancing
    - Can monitor 100+ tasks simultaneously
    
    Usage:
        pipeline = AsyncBatchSegmentationPipeline(
            server_url="http://server:5000",
            data_dir=Path("data/raw/BraTS2021"),
            output_dir=Path("data/processed/segmentations")
        )
        
        results = await pipeline.run_async(max_concurrent_submits=10)
    """
    
    def __init__(
        self,
        server_url: str,
        data_dir: Path,
        output_dir: Path,
        model: str = "Unet+Folds",
        timeout: int = 600,
        poll_interval: int = 10,
    ):
        """Initialize async pipeline.
        
        Args:
            server_url: Base URL of segmentation server
            data_dir: Directory containing patient data
            output_dir: Directory to save results
            model: Model name to use
            timeout: Timeout per patient (seconds)
            poll_interval: Status polling interval (seconds)
        """
        self.server_url = server_url.rstrip('/')
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.model = model
        self.timeout = timeout
        self.poll_interval = poll_interval
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Job tracking
        self.jobs: Dict[str, AsyncSegmentationJob] = {}  # patient_id -> job
        self.task_to_patient: Dict[str, str] = {}  # task_id -> patient_id
        
        logger.info(f"Initialized AsyncBatchSegmentationPipeline")
        logger.info(f"  Server: {self.server_url}")
        logger.info(f"  Model: {self.model}")
    
    def discover_patients(self) -> List[Dict[str, Path]]:
        """Discover all patients in dataset.
        
        Returns:
            List of patient dictionaries with file paths
        """
        logger.info(f"Discovering patients in: {self.data_dir}")
        
        patients = []
        patient_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for patient_dir in sorted(patient_dirs):
            patient_id = patient_dir.name
            
            # Find modality files
            t1 = list(patient_dir.glob("*_t1.nii.gz"))
            t1c = list(patient_dir.glob("*_t1ce.nii.gz"))
            t2 = list(patient_dir.glob("*_t2.nii.gz"))
            flair = list(patient_dir.glob("*_flair.nii.gz"))
            gt = list(patient_dir.glob("*_seg.nii.gz"))
            
            if t1 and t1c and t2 and flair:
                patients.append({
                    'patient_id': patient_id,
                    't1': t1[0],
                    't1c': t1c[0],
                    't2': t2[0],
                    'flair': flair[0],
                    'gt': gt[0] if gt else None,
                })
        
        logger.info(f"Discovered {len(patients)} patients")
        return patients
    
    async def run_async(
        self,
        patients: Optional[List[Dict]] = None,
        max_patients: Optional[int] = None,
        max_concurrent_submits: int = 10,
        max_concurrent_monitors: int = 50,
        skip_existing: bool = True,
    ) -> List[AsyncSegmentationJob]:
        """Run async batch segmentation.
        
        Args:
            patients: List of patients (if None, discover automatically)
            max_patients: Limit number of patients
            max_concurrent_submits: Max concurrent task submissions
            max_concurrent_monitors: Max concurrent status monitors
            skip_existing: Skip patients with existing results
            
        Returns:
            List of completed jobs
        """
        # Discover patients
        if patients is None:
            patients = self.discover_patients()
        
        if max_patients:
            patients = patients[:max_patients]
        
        logger.info(f"\n{'='*70}")
        logger.info(f"ASYNC BATCH SEGMENTATION")
        logger.info(f"{'='*70}")
        logger.info(f"Total patients: {len(patients)}")
        logger.info(f"Max concurrent submits: {max_concurrent_submits}")
        logger.info(f"Max concurrent monitors: {max_concurrent_monitors}")
        logger.info(f"{'='*70}\n")
        
        start_time = time.time()
        
        # Filter patients to process
        to_process = []
        for patient in patients:
            patient_id = patient['patient_id']
            result_file = self.output_dir / f"{patient_id}_segmentation.nii.gz"
            
            if skip_existing and result_file.exists():
                logger.info(f"Skipping {patient_id} (already exists)")
                job = AsyncSegmentationJob(
                    patient_id=patient_id,
                    status='completed',
                    result_path=result_file,
                )
                self.jobs[patient_id] = job
            else:
                to_process.append(patient)
                self.jobs[patient_id] = AsyncSegmentationJob(
                    patient_id=patient_id,
                    status='pending',
                )
        
        logger.info(f"Need to process: {len(to_process)} patients")
        
        if not to_process:
            logger.info("All patients already processed!")
            return list(self.jobs.values())
        
        # Phase 1: Submit all tasks (with concurrency limit)
        logger.info(f"\nPhase 1: Submitting tasks...")
        await self._submit_all_tasks(to_process, max_concurrent_submits)
        
        # Phase 2: Monitor all tasks (with higher concurrency)
        logger.info(f"\nPhase 2: Monitoring {len(self.task_to_patient)} tasks...")
        await self._monitor_all_tasks(max_concurrent_monitors)
        
        # Final summary
        elapsed = time.time() - start_time
        self._print_summary(elapsed)
        self._save_results()
        
        return list(self.jobs.values())
    
    async def _submit_all_tasks(
        self,
        patients: List[Dict],
        max_concurrent: int
    ):
        """Submit all segmentation tasks with concurrency control."""
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def submit_one(patient):
            async with semaphore:
                await self._submit_task(patient)
        
        tasks = [submit_one(p) for p in patients]
        await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _submit_task(self, patient: Dict):
        """Submit a single segmentation task."""
        patient_id = patient['patient_id']
        
        try:
            logger.info(f"Submitting: {patient_id}")
            
            # Prepare form data
            data = aiohttp.FormData()
            
            # Add files
            async with aiofiles.open(patient['t1'], 'rb') as f:
                content = await f.read()
                data.add_field(f"{patient_id}_T1w.nii.gz",
                             content,
                             filename=f"{patient_id}_T1w.nii.gz",
                             content_type='application/gzip')
            
            async with aiofiles.open(patient['t1c'], 'rb') as f:
                content = await f.read()
                data.add_field(f"{patient_id}_ce-GAD_T1w.nii.gz",
                             content,
                             filename=f"{patient_id}_ce-GAD_T1w.nii.gz",
                             content_type='application/gzip')
            
            async with aiofiles.open(patient['t2'], 'rb') as f:
                content = await f.read()
                data.add_field(f"{patient_id}_T2w.nii.gz",
                             content,
                             filename=f"{patient_id}_T2w.nii.gz",
                             content_type='application/gzip')
            
            async with aiofiles.open(patient['flair'], 'rb') as f:
                content = await f.read()
                data.add_field(f"{patient_id}_FLAIR.nii.gz",
                             content,
                             filename=f"{patient_id}_FLAIR.nii.gz",
                             content_type='application/gzip')
            
            # Submit task
            url = f"{self.server_url}/v1/inference_async"
            params = {'net': self.model, 'client_id': patient_id}
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, data=data, params=params, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        task_id = result.get('task_id')
                        
                        if task_id:
                            self.jobs[patient_id].task_id = task_id
                            self.jobs[patient_id].status = 'submitted'
                            self.jobs[patient_id].submit_time = datetime.now()
                            self.task_to_patient[task_id] = patient_id
                            logger.info(f"  ✓ {patient_id}: task_id={task_id}")
                        else:
                            raise ValueError(f"No task_id in response: {result}")
                    else:
                        error_text = await resp.text()
                        raise RuntimeError(f"HTTP {resp.status}: {error_text}")
        
        except Exception as e:
            logger.error(f"  ✗ {patient_id}: {e}")
            self.jobs[patient_id].status = 'failed'
            self.jobs[patient_id].error = str(e)
    
    async def _monitor_all_tasks(self, max_concurrent: int):
        """Monitor all submitted tasks until completion."""
        semaphore = asyncio.Semaphore(max_concurrent)
        
        # Get all submitted task IDs
        task_ids = list(self.task_to_patient.keys())
        
        if not task_ids:
            logger.warning("No tasks to monitor!")
            return
        
        logger.info(f"Monitoring {len(task_ids)} tasks (max {max_concurrent} concurrent)")
        
        async def monitor_one(task_id):
            async with semaphore:
                await self._monitor_task(task_id)
        
        tasks = [monitor_one(tid) for tid in task_ids]
        await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _monitor_task(self, task_id: str):
        """Monitor a single task until completion."""
        patient_id = self.task_to_patient[task_id]
        url = f"{self.server_url}/get_status/{task_id}"
        
        start_time = time.time()
        
        async with aiohttp.ClientSession() as session:
            while True:
                elapsed = time.time() - start_time
                
                if elapsed > self.timeout:
                    self.jobs[patient_id].status = 'failed'
                    self.jobs[patient_id].error = f"Timeout after {self.timeout}s"
                    logger.error(f"Timeout: {patient_id}")
                    return
                
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            status = data.get('status')
                            progress = data.get('progress', 0)
                            
                            self.jobs[patient_id].progress = progress
                            
                            if status == 'completed':
                                # Download result
                                download_url = data.get('download_url')
                                if download_url:
                                    result_path = await self._download_result(
                                        download_url, patient_id
                                    )
                                    self.jobs[patient_id].result_path = result_path
                                
                                self.jobs[patient_id].status = 'completed'
                                self.jobs[patient_id].complete_time = datetime.now()
                                self.jobs[patient_id].duration = elapsed
                                logger.info(f"✓ {patient_id} completed ({elapsed:.1f}s)")
                                return
                            
                            elif status == 'failed':
                                error = data.get('error', 'Unknown error')
                                self.jobs[patient_id].status = 'failed'
                                self.jobs[patient_id].error = error
                                self.jobs[patient_id].complete_time = datetime.now()
                                logger.error(f"✗ {patient_id} failed: {error}")
                                return
                            
                            # Still processing - update progress
                            self.jobs[patient_id].status = 'processing'
                
                except Exception as e:
                    logger.warning(f"Monitor error for {patient_id}: {e}")
                
                # Wait before next poll
                await asyncio.sleep(self.poll_interval)
    
    async def _download_result(self, download_url: str, patient_id: str) -> Path:
        """Download segmentation result."""
        full_url = f"{self.server_url}{download_url}"
        output_file = self.output_dir / f"{patient_id}_segmentation.nii.gz"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(full_url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    async with aiofiles.open(output_file, 'wb') as f:
                        await f.write(await resp.read())
                    return output_file
                else:
                    raise RuntimeError(f"Download failed: HTTP {resp.status}")
    
    def _print_summary(self, elapsed: float):
        """Print processing summary."""
        completed = [j for j in self.jobs.values() if j.status == 'completed']
        failed = [j for j in self.jobs.values() if j.status == 'failed']
        
        logger.info(f"\n{'='*70}")
        logger.info("ASYNC BATCH SEGMENTATION SUMMARY")
        logger.info(f"{'='*70}")
        logger.info(f"Total patients: {len(self.jobs)}")
        logger.info(f"  Completed: {len(completed)} ({len(completed)/len(self.jobs)*100:.1f}%)")
        logger.info(f"  Failed: {len(failed)} ({len(failed)/len(self.jobs)*100:.1f}%)")
        logger.info(f"\nTotal wall time: {elapsed/60:.1f} minutes")
        
        if completed:
            # Calculate average processing time per patient
            avg_processing = sum(j.duration for j in completed if j.duration) / len(completed)
            logger.info(f"Average processing time: {avg_processing:.1f}s per patient")
            
            # Speedup calculation
            sequential_time = len(completed) * avg_processing
            speedup = sequential_time / elapsed if elapsed > 0 else 0
            logger.info(f"Effective speedup: {speedup:.1f}x")
        
        if failed:
            logger.info(f"\nFailed patients: {len(failed)}")
            for job in failed[:10]:  # Show first 10
                logger.info(f"  - {job.patient_id}: {job.error}")
            if len(failed) > 10:
                logger.info(f"  ... and {len(failed)-10} more")
    
    def _save_results(self):
        """Save results to JSON."""
        results_file = self.output_dir / "logs" / f"async_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'total': len(self.jobs),
            'completed': sum(1 for j in self.jobs.values() if j.status == 'completed'),
            'failed': sum(1 for j in self.jobs.values() if j.status == 'failed'),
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
        
        logger.info(f"\nResults saved to: {results_file}")