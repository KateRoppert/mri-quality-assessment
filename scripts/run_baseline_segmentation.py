"""Script to run baseline segmentation on BraTS2021 dataset."""

import sys
from pathlib import Path
import logging
import argparse

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from mri_quality.infrastructure.segmentation.segmentation_client import SegmentationClient
from mri_quality.infrastructure.segmentation.batch_segmentation_pipeline import (
    BatchSegmentationPipeline
)


def setup_logging(log_file: Path):
    """Setup logging configuration."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline segmentation on BraTS2021 dataset"
    )
    
    parser.add_argument(
        "--server-url",
        type=str,
        required=True,
        help="URL of segmentation server (e.g., http://localhost:5000)"
    )
    
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "raw" / "BraTS2021",
        help="Path to BraTS2021 dataset directory"
    )
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "segmentations",
        help="Output directory for segmentation results"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Unet+Folds",
        choices=["Unet", "Unet+Folds", "Unet+Folds+TTA"],
        help="Segmentation model to use"
    )
    
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Maximum number of patients to process (for testing)"
    )
    
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip patients with existing segmentation results"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,  # Увеличил с 600 до 900 (15 минут)
        help="Timeout per patient in seconds (default: 900)"
    )
    
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,  # Уменьшил с 1.0
        help="Delay between jobs in seconds (default: 0.5)"
    )
    
    parser.add_argument(
        "--start-from",
        type=int,
        default=0,
        help="Start from patient number N (useful for resuming, default: 0)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = args.output_dir / "logs"
    log_file = log_dir / f"segmentation_{Path.cwd().name}.log"
    setup_logging(log_file)
    
    logger = logging.getLogger(__name__)
    
    logger.info("="*70)
    logger.info("BASELINE SEGMENTATION - BraTS2021 Dataset")
    logger.info("="*70)
    logger.info(f"Configuration:")
    logger.info(f"  Server URL: {args.server_url}")
    logger.info(f"  Data directory: {args.data_dir}")
    logger.info(f"  Output directory: {args.output_dir}")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Max patients: {args.max_patients or 'unlimited'}")
    logger.info(f"  Skip existing: {args.skip_existing}")
    logger.info(f"  Timeout: {args.timeout}s")
    logger.info("="*70)
    
    # Validate directories
    if not args.data_dir.exists():
        logger.error(f"Data directory not found: {args.data_dir}")
        return 1
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize client
    logger.info("\nInitializing segmentation client...")
    client = SegmentationClient(
        server_url=args.server_url,
        timeout=args.timeout,
        poll_interval=5,
        max_retries=3,
    )
    
    # Check server health
    logger.info("Checking server health...")
    if not client.check_server_health():
        logger.error("❌ Server is not accessible!")
        logger.error(f"   Please check: {args.server_url}")
        return 1
    
    logger.info("✓ Server is accessible")
    
    # Get available models
    models = client.get_available_models()
    if models:
        logger.info(f"Available models: {', '.join(models)}")
        if args.model not in models:
            logger.warning(f"⚠️  Model '{args.model}' not in server's model list")
    
    # Initialize pipeline
    logger.info("\nInitializing batch segmentation pipeline...")
    pipeline = BatchSegmentationPipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        segmentation_client=client,
        model=args.model,
    )
    
    try:
        # Run pipeline
        logger.info("\nStarting batch segmentation...\n")
        jobs = pipeline.run(
            max_patients=args.max_patients,
            skip_existing=args.skip_existing,
            delay_between_jobs=args.delay,
            start_from=args.start_from,
        )
        
        # Final statistics
        completed = sum(1 for j in jobs if j.status == 'completed')
        failed = sum(1 for j in jobs if j.status == 'failed')
        
        logger.info("\n" + "="*70)
        logger.info("FINAL RESULTS")
        logger.info("="*70)
        logger.info(f"Total jobs: {len(jobs)}")
        logger.info(f"Completed: {completed}")
        logger.info(f"Failed: {failed}")
        
        if failed > 0:
            logger.warning(f"\n⚠️  {failed} patients failed segmentation")
            logger.warning(f"   Check logs for details: {log_file}")
            return 1
        else:
            logger.info("\n✓ All segmentations completed successfully!")
            return 0
        
    except KeyboardInterrupt:
        logger.warning("\n\n⚠️  Interrupted by user")
        logger.info("Progress saved to logs directory")
        return 130
    
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())