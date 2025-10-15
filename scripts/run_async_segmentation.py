"""Run async batch segmentation for maximum speed."""

import sys
from pathlib import Path
import logging
import argparse
import asyncio

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from mri_quality.infrastructure.segmentation.async_batch_segmentation import (
    AsyncBatchSegmentationPipeline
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


async def main_async(args):
    """Async main function."""
    logger = logging.getLogger(__name__)
    
    logger.info("="*70)
    logger.info("ASYNC BATCH SEGMENTATION - BraTS2021 Dataset")
    logger.info("="*70)
    logger.info(f"Configuration:")
    logger.info(f"  Server URL: {args.server_url}")
    logger.info(f"  Data directory: {args.data_dir}")
    logger.info(f"  Output directory: {args.output_dir}")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Max patients: {args.max_patients or 'unlimited'}")
    logger.info(f"  Max concurrent submits: {args.max_submits}")
    logger.info(f"  Max concurrent monitors: {args.max_monitors}")
    logger.info(f"  Skip existing: {args.skip_existing}")
    logger.info("="*70)
    
    # Initialize pipeline
    pipeline = AsyncBatchSegmentationPipeline(
        server_url=args.server_url,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model=args.model,
        timeout=args.timeout,
        poll_interval=args.poll_interval,
    )
    
    try:
        # Run async pipeline
        jobs = await pipeline.run_async(
            max_patients=args.max_patients,
            max_concurrent_submits=args.max_submits,
            max_concurrent_monitors=args.max_monitors,
            skip_existing=args.skip_existing,
        )
        
        # Count results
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
            logger.info("\n✓ All segmentations completed!")
            return 0
    
    except KeyboardInterrupt:
        logger.warning("\n\n⚠️  Interrupted by user")
        return 130
    
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Run async batch segmentation for maximum speed"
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
        choices=["Unet", "Unet+Folds", "Unet+Folds+TTA"],
        help="Segmentation model"
    )
    
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Maximum number of patients (for testing)"
    )
    
    parser.add_argument(
        "--max-submits",
        type=int,
        default=10,
        help="Max concurrent task submissions (default: 10)"
    )
    
    parser.add_argument(
        "--max-monitors",
        type=int,
        default=50,
        help="Max concurrent task monitors (default: 50)"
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
        default=600,
        help="Timeout per patient (seconds)"
    )
    
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=10,
        help="Status polling interval (seconds)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = args.output_dir / "logs"
    log_file = log_dir / "async_segmentation.log"
    setup_logging(log_file)
    
    # Run async main
    return_code = asyncio.run(main_async(args))
    sys.exit(return_code)


if __name__ == "__main__":
    main()