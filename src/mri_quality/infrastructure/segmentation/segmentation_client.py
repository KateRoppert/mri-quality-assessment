"""Client for interacting with the segmentation server API."""

import requests
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Result from segmentation request."""
    task_id: str
    status: str
    progress: int
    message: str
    result_file: Optional[str] = None
    download_url: Optional[str] = None
    error: Optional[str] = None
    
    def is_completed(self) -> bool:
        """Check if segmentation is completed."""
        return self.status == "completed"
    
    def is_failed(self) -> bool:
        """Check if segmentation failed."""
        return self.status == "failed"
    
    def is_processing(self) -> bool:
        """Check if segmentation is still processing."""
        return self.status in ["processing", "queued"]


class SegmentationClient:
    """Client for segmentation server API.
    
    This client handles:
    - Submitting segmentation tasks
    - Polling task status
    - Downloading results
    
    Usage:
        client = SegmentationClient("http://localhost:5000")
        result = client.segment_async(
            t1_path="path/to/t1.nii.gz",
            t1c_path="path/to/t1c.nii.gz",
            t2_path="path/to/t2.nii.gz",
            flair_path="path/to/flair.nii.gz",
            model="Unet+Folds"
        )
    """
    
    def __init__(
        self,
        server_url: str,
        timeout: int = 600,
        poll_interval: int = 5,
        max_retries: int = 3,
    ):
        """Initialize segmentation client.
        
        Args:
            server_url: Base URL of segmentation server (e.g., "http://localhost:5000")
            timeout: Maximum time to wait for segmentation (seconds)
            poll_interval: Interval between status checks (seconds)
            max_retries: Maximum number of retry attempts for failed requests
        """
        self.server_url = server_url.rstrip('/')
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_retries = max_retries
        
        logger.info(f"Initialized SegmentationClient with server: {self.server_url}")
    
    def segment_async(
        self,
        t1_path: Path,
        t1c_path: Path,
        t2_path: Path,
        flair_path: Path,
        model: str = "Unet+Folds",
        patient_id: str = "patient",
        output_dir: Optional[Path] = None,
    ) -> Tuple[SegmentationResult, Optional[Path]]:
        """Submit segmentation task and wait for completion.
        
        Args:
            t1_path: Path to T1 image
            t1c_path: Path to T1CE image
            t2_path: Path to T2 image
            flair_path: Path to FLAIR image
            model: Model name to use for segmentation
            patient_id: Patient identifier
            output_dir: Directory to save result (if None, result not downloaded)
            
        Returns:
            Tuple of (SegmentationResult, path to downloaded file or None)
            
        Raises:
            ValueError: If any required file is missing
            TimeoutError: If segmentation exceeds timeout
            RuntimeError: If segmentation fails
        """
        # Validate files
        for name, path in [("T1", t1_path), ("T1CE", t1c_path), 
                          ("T2", t2_path), ("FLAIR", flair_path)]:
            if not path.exists():
                raise ValueError(f"{name} file not found: {path}")
        
        # Submit task
        logger.info(f"Submitting segmentation task for patient: {patient_id}")
        task_id = self._submit_task(
            t1_path, t1c_path, t2_path, flair_path,
            model, patient_id
        )
        
        logger.info(f"Task submitted with ID: {task_id}")
        
        # Poll for completion
        result = self._poll_until_complete(task_id)
        
        # Download result if requested
        result_path = None
        if output_dir is not None and result.is_completed():
            result_path = self._download_result(result, output_dir, patient_id)
        
        return result, result_path
    
    def _submit_task(
        self,
        t1_path: Path,
        t1c_path: Path,
        t2_path: Path,
        flair_path: Path,
        model: str,
        patient_id: str,
    ) -> str:
        """Submit segmentation task to server.
        
        Returns:
            Task ID for tracking
        """
        url = f"{self.server_url}/v1/inference_async"
        
        # Request parameters
        params = {
            'net': model,
            'client_id': patient_id,
        }
        
        for attempt in range(self.max_retries):
            try:
                # Open files using context manager - they'll stay open during request
                with open(t1_path, 'rb') as f_t1, \
                     open(t1c_path, 'rb') as f_t1c, \
                     open(t2_path, 'rb') as f_t2, \
                     open(flair_path, 'rb') as f_flair:
                    
                    # Prepare files for upload with proper naming for server
                    files = {
                        f'{patient_id}_T1w.nii.gz': f_t1,
                        f'{patient_id}_ce-GAD_T1w.nii.gz': f_t1c,
                        f'{patient_id}_T2w.nii.gz': f_t2,
                        f'{patient_id}_FLAIR.nii.gz': f_flair,
                    }
                    
                    response = requests.post(
                        url,
                        files=files,
                        params=params,
                        timeout=30  # Short timeout for submission
                    )
                    
                    response.raise_for_status()
                    data = response.json()
                    
                    if 'task_id' not in data:
                        raise RuntimeError(f"Server response missing task_id: {data}")
                    
                    return data['task_id']
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"Failed to submit task after {self.max_retries} attempts: {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
    
    def _poll_until_complete(self, task_id: str) -> SegmentationResult:
        """Poll task status until completion or timeout.
        
        Args:
            task_id: Task identifier
            
        Returns:
            Final SegmentationResult
            
        Raises:
            TimeoutError: If task exceeds timeout
            RuntimeError: If task fails
        """
        url = f"{self.server_url}/get_status/{task_id}"
        start_time = time.time()
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > self.timeout:
                raise TimeoutError(
                    f"Segmentation timeout after {self.timeout}s for task {task_id}"
                )
            
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                result = SegmentationResult(
                    task_id=task_id,
                    status=data.get('status', 'unknown'),
                    progress=data.get('progress', 0),
                    message=data.get('message', ''),
                    result_file=data.get('result_file'),
                    download_url=data.get('download_url'),
                    error=data.get('error'),
                )
                
                if result.is_completed():
                    logger.info(f"Task {task_id} completed successfully")
                    return result
                
                if result.is_failed():
                    error_msg = result.error or "Unknown error"
                    raise RuntimeError(f"Segmentation failed for task {task_id}: {error_msg}")
                
                # Log progress
                logger.debug(
                    f"Task {task_id}: {result.status} - {result.progress}% - {result.message}"
                )
                
                # Wait before next poll
                time.sleep(self.poll_interval)
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"Error polling task status: {e}")
                time.sleep(self.poll_interval)
    
    def _download_result(
        self,
        result: SegmentationResult,
        output_dir: Path,
        patient_id: str,
    ) -> Path:
        """Download segmentation result.
        
        Args:
            result: Completed segmentation result
            output_dir: Directory to save file
            patient_id: Patient identifier
            
        Returns:
            Path to downloaded file
        """
        if not result.download_url:
            raise ValueError("No download URL in result")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Construct full URL
        download_url = f"{self.server_url}{result.download_url}"
        
        # Determine output filename
        output_filename = f"{patient_id}_segmentation.nii.gz"
        output_path = output_dir / output_filename
        
        logger.info(f"Downloading result to: {output_path}")
        
        for attempt in range(self.max_retries):
            try:
                response = requests.get(download_url, timeout=60, stream=True)
                response.raise_for_status()
                
                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                logger.info(f"Successfully downloaded: {output_path}")
                return output_path
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"Download attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"Failed to download result: {e}")
                time.sleep(2)
        
        raise RuntimeError("Failed to download result")
    
    def check_server_health(self) -> bool:
        """Check if server is accessible.
        
        Returns:
            True if server responds, False otherwise
        """
        try:
            response = requests.get(f"{self.server_url}/v1/models", timeout=5)
            response.raise_for_status()
            logger.info("Server is accessible")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Server not accessible: {e}")
            return False
    
    def get_available_models(self) -> list:
        """Get list of available models from server.
        
        Returns:
            List of model names
        """
        try:
            response = requests.get(f"{self.server_url}/v1/models", timeout=10)
            response.raise_for_status()
            models = response.json()
            return [m['name'] for m in models]
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get models: {e}")
            return []