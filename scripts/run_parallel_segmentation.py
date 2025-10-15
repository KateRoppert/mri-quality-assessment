"""Run parallel batch segmentation to utilize all GPUs."""

import sys
from pathlib import Path
import logging
import argparse

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from mri_quality.infrastructure.segmentation.segmentation_client import SegmentationClient
from mri_quality.infrastructure.segmentation.parallel_batch_segmentation import (
    ParallelBatchPipeline
)


def setup_logging(log_file: Path):
    """Setup logging configuration."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run parallel batch segmentation (3 jobs simultaneously)"
    )
    
    parser.add_argument(
        "--server-url",
        type=str,
        required=True,
        help="URL of segmentation server"
    )
    
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "raw" / "BraTS2021",
        help="Path to BraTS2021 dataset"
    )
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "segmentations",
        help="Output directory"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Unet+Folds",
        help="Segmentation model"
    )
    
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=3,
        help="Number of parallel jobs (should match GPU count)"
    )
    
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Limit number of patients (for testing)"
    )
    
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip existing results"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Timeout per patient (seconds)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = args.output_dir / "logs"
    log_file = log_dir / "parallel_segmentation.log"
    setup_logging(log_file)
    
    logger = logging.getLogger(__name__)
    
    logger.info("="*70)
    logger.info("PARALLEL BATCH SEGMENTATION")
    logger.info("="*70)
    logger.info(f"Server: {args.server_url}")
    logger.info(f"Data: {args.data_dir}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Parallel jobs: {args.max_parallel}")
    logger.info(f"Max patients: {args.max_patients or 'all'}")
    logger.info("="*70)
    
    # Initialize client
    client = SegmentationClient(
        server_url=args.server_url,
        timeout=args.timeout,
        poll_interval=5,
    )
    
    # Store model in client for worker threads
    client.model = args.model
    
    # Check server
    if not client.check_server_health():
        logger.error("Server not accessible!")
        return 1
    
    logger.info("✓ Server accessible\n")
    
    # Initialize pipeline
    pipeline = ParallelBatchPipeline(
        segmentation_client=client,
        output_dir=args.output_dir,
        max_parallel=args.max_parallel,
    )
    
    # Discover patients
    patients = pipeline.discover_patients(args.data_dir)
    
    if args.max_patients:
        patients = patients[:args.max_patients]
    
    try:
        # Run pipeline
        jobs = pipeline.run(
            patients=patients,
            skip_existing=args.skip_existing,
        )
        
        # Final stats
        completed = sum(1 for j in jobs if j.status == 'completed')
        failed = sum(1 for j in jobs if j.status == 'failed')
        
        logger.info("\n" + "="*70)
        logger.info("FINAL RESULTS")
        logger.info("="*70)
        logger.info(f"Total: {len(jobs)}")
        logger.info(f"Completed: {completed}")
        logger.info(f"Failed: {failed}")
        
        if failed > 0:
            logger.warning(f"\n⚠️  {failed} patients failed")
            return 1
        else:
            logger.info("\n✓ All completed successfully!")
            return 0
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Interrupted by user")
        return 130
    
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())