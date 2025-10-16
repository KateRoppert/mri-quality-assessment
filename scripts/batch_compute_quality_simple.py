"""
Simple batch script to compute MRI quality metrics using QualityAssessmentService.

This script leverages the existing quality assessment infrastructure to compute
metrics for all BraTS patients and modalities.
"""

import sys
from pathlib import Path
import pandas as pd
import logging
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mri_quality.application.services.quality_assessment_service import QualityAssessmentService
from mri_quality.domain.config.assessment_config import get_refined_config
from mri_quality.domain.models.quality_result import QualityAssessmentResultCollection


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_quality_metrics.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def find_patient_modalities(patient_folder: Path) -> dict:
    """
    Find all modality files for a patient.
    
    Args:
        patient_folder: Patient directory
        
    Returns:
        Dictionary mapping modality to file path
    """
    modalities = {}
    
    for modality in ['t1', 't1ce', 't2', 'flair']:
        files = list(patient_folder.glob(f"*_{modality}.nii.gz"))
        if files:
            modalities[modality.upper()] = files[0]
    
    return modalities


def load_existing_results(output_file: Path) -> pd.DataFrame:
    """Load existing results if file exists."""
    if output_file.exists():
        logger.info(f"Loading existing results from {output_file}")
        df = pd.read_csv(output_file)
        logger.info(f"Loaded {len(df)} existing results")
        return df
    return pd.DataFrame()


def main():
    """Main function to process entire BraTS dataset."""
    
    # Configuration
    PROJECT_ROOT = Path("/media/sshfs/datasets1/MGMT/mri-quality-assessment")
    BRATS_ROOT = PROJECT_ROOT / "data/raw/BraTS2021"
    OUTPUT_DIR = PROJECT_ROOT / "data/processed/quality_metrics"
    OUTPUT_FILE = OUTPUT_DIR / "mri_quality_metrics.csv"
    
    # Which modalities to process (all 4 used by segmentation)
    MODALITIES = ['T1', 'T1CE', 'T2', 'FLAIR']
    
    # Assessment mode
    MODE = 'refined'  # Use refined to get all metrics (express + refined)
    
    logger.info("=" * 70)
    logger.info("BATCH MRI QUALITY METRICS COMPUTATION")
    logger.info("=" * 70)
    logger.info(f"BraTS Data: {BRATS_ROOT}")
    logger.info(f"Output: {OUTPUT_FILE}")
    logger.info(f"Mode: {MODE}")
    logger.info(f"Modalities: {MODALITIES}")
    
    # Get list of patient folders
    patient_folders = sorted([f for f in BRATS_ROOT.iterdir() if f.is_dir()])
    total_patients = len(patient_folders)
    
    if total_patients == 0:
        logger.error(f"No patient folders found in {BRATS_ROOT}")
        return
    
    logger.info(f"Found {total_patients} patient folders")
    
    # Load existing results
    existing_df = load_existing_results(OUTPUT_FILE)
    
    # Track which patient-modality combinations are already processed
    processed_combinations = set()
    if not existing_df.empty and 'meta_patient_id' in existing_df.columns and 'modality' in existing_df.columns:
        for _, row in existing_df.iterrows():
            patient_id = row.get('meta_patient_id', '')
            modality = row.get('modality', '')
            if patient_id and modality:
                processed_combinations.add((patient_id, modality))
        logger.info(f"Found {len(processed_combinations)} already processed patient-modality combinations")
    
    # Initialize service
    logger.info(f"\nInitializing QualityAssessmentService in {MODE} mode...")
    
    # Create config with all metrics enabled
    config = get_refined_config()
    service = QualityAssessmentService(config=config)
    
    logger.info(service.summary())
    
    # Collect results
    collection = QualityAssessmentResultCollection()
    
    # Add existing results to collection if needed
    # (we'll merge at the end instead)
    
    successful = 0
    failed = 0
    skipped = len(processed_combinations)
    
    logger.info("\nStarting batch processing...")
    
    # Progress bar for patients
    pbar = tqdm(patient_folders, desc="Processing patients", unit="patient")
    
    for patient_folder in pbar:
        patient_id = patient_folder.name
        
        # Find modality files
        modality_files = find_patient_modalities(patient_folder)
        
        if not modality_files:
            logger.warning(f"No modalities found for {patient_id}")
            failed += 1
            continue
        
        # Process each modality
        for modality in MODALITIES:
            # Skip if already processed
            if (patient_id, modality) in processed_combinations:
                continue
            
            # Check if file exists
            if modality not in modality_files:
                logger.warning(f"Missing {modality} for {patient_id}")
                failed += 1
                continue
            
            file_path = modality_files[modality]
            
            # Update progress
            pbar.set_postfix({
                'patient': patient_id[:15],
                'modality': modality,
                'success': successful,
                'failed': failed
            })
            
            try:
                # Assess quality using service
                result = service.assess(
                    image=file_path,
                    modality=modality,
                    metadata={
                        'patient_id': patient_id,
                        'file_path': str(file_path)
                    }
                )
                
                collection.add(result)
                successful += 1
                
                # Save periodically (every 50 successful assessments)
                if successful % 50 == 0:
                    # Convert to DataFrame and merge with existing
                    new_df = collection.get_metrics_dataframe()
                    
                    if not existing_df.empty:
                        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    else:
                        combined_df = new_df
                    
                    # Save
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    combined_df.to_csv(OUTPUT_FILE, index=False)
                    logger.info(f"Checkpoint: Saved {len(combined_df)} total results")
                
            except Exception as e:
                logger.error(f"Error processing {patient_id} {modality}: {e}")
                failed += 1
    
    # Final save
    logger.info("\nSaving final results...")
    
    if len(collection) > 0:
        new_df = collection.get_metrics_dataframe()
        
        if not existing_df.empty:
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined_df = new_df
        
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(OUTPUT_FILE, index=False)
        
        logger.info(f"Saved {len(combined_df)} total results to {OUTPUT_FILE}")
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total patients: {total_patients}")
    logger.info(f"Total modalities per patient: {len(MODALITIES)}")
    logger.info(f"Expected total assessments: {total_patients * len(MODALITIES)}")
    logger.info(f"Successfully processed (new): {successful}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Skipped (already done): {skipped}")
    
    if len(collection) > 0:
        logger.info("\n" + collection.summary())
    
    logger.info("\n" + "=" * 70)
    logger.info(f"✅ Results saved to: {OUTPUT_FILE}")
    logger.info("=" * 70)
    
    # Show sample metrics
    if len(collection) > 0:
        logger.info("\nSample result:")
        logger.info(collection.results[0].summary())


if __name__ == "__main__":
    main()