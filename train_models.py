"""
Hirix Resume Screening System - Model Training Script
Trains XGBoost, Random Forest, Logistic Regression, and Stacking Ensemble models
using the postings dataset and resume PDFs.
"""

import os
import sys
import time
import argparse
import logging
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Add core to path
sys.path.insert(0, str(Path(__file__).parent))

from core.config import (
    RESUMES_DIR, POSTINGS_CSV, MODELS_DIR,
    RELEVANCE_THRESHOLD_DEFAULT, COARSE_FILTER_THRESHOLD
)
from core.text_extractor import PDFTextExtractor
from core.feature_extractor import ResumeFeatureExtractor
from core.jd_processor import JobDescriptionProcessor
from core.matcher import ResumeJDMatcher
from core.ensemble_models import EnsembleResumeScorer

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("hirix_trainer")

# Fallback templates in case postings.csv is empty, corrupted, or has no direct matches
FALLBACK_JDS = {
    'data science': {
        'title': 'Data Scientist',
        'description': 'Looking for a Data Scientist with 3+ years experience. Required Skills: Python, SQL, Machine Learning, Deep Learning, NLP, statistics, scikit-learn, TensorFlow, pandas, numpy. Master or PhD degree preferred.'
    },
    'python developer': {
        'title': 'Python Developer',
        'description': 'Seeking a Python Developer with experience in Django, Flask, APIs, PostgreSQL, AWS, Git. Docker and Kubernetes knowledge is a plus. Bachelor degree in CS or IT.'
    },
    'web designing': {
        'title': 'Web Designer',
        'description': 'Hiring Web Designer with HTML, CSS, JavaScript, Bootstrap, Tailwind, UI/UX, Figma, Adobe XD. Experience with responsive layout design is required.'
    },
    'javadeveloper': {
        'title': 'Java Developer',
        'description': 'Java Software Engineer. Experience with Spring Boot, Microservices, Hibernate, REST APIs, SQL, Git, docker. Bachelor degree required.'
    },
    'sales': {
        'title': 'Sales Executive',
        'description': 'Sales Executive. Communication, negotiation, customer relationship management, sales strategy, target achievement, lead generation, marketing skills required.'
    },
    'hr': {
        'title': 'HR Manager',
        'description': 'Human Resources Manager. Recruitment, onboarding, employee relations, policy formulation, talent acquisition, communication skills required.'
    }
}

GENERIC_DEVELOPER_JD = {
    'title': 'Software Engineer',
    'description': 'Looking for a Software Engineer with strong programming skills. Required Skills: HTML, CSS, JavaScript, SQL, Python, Git. Good problem-solving and communication.'
}


def find_job_description(category: str) -> Dict[str, str]:
    """Find a matching job description from postings.csv or fall back to high-quality template"""
    category_lower = category.lower()
    
    # 1. Search in postings.csv if available
    if os.path.exists(POSTINGS_CSV):
        try:
            logger.info(f"Searching postings.csv for jobs related to '{category}'...")
            chunksize = 2000
            for chunk in pd.read_csv(POSTINGS_CSV, chunksize=chunksize):
                # Simple keyword search
                matches = chunk[chunk['title'].str.contains(category, case=False, na=False)]
                if not matches.empty:
                    row = matches.iloc[0]
                    logger.info(f"Found matching job posting: '{row['title']}'")
                    return {
                        'title': str(row['title']),
                        'description': str(row['description'])
                    }
        except Exception as e:
            logger.warning(f"Error searching postings.csv: {e}")
            
    # 2. Match with our pre-defined high-quality fallbacks
    for key, template in FALLBACK_JDS.items():
        if key in category_lower or category_lower in key:
            logger.info(f"Using high-quality template JD for category '{category}'")
            return template
            
    # 3. Last resort generic developer JD
    logger.info(f"Using generic software developer JD for category '{category}'")
    return GENERIC_DEVELOPER_JD


def collect_resumes(resumes_dir: Path, limit_per_cat: int) -> Dict[str, List[Path]]:
    """Scan resumes directory and collect file paths grouped by category"""
    categories = {}
    if not resumes_dir.exists():
        logger.error(f"Resumes directory not found: {resumes_dir}")
        return categories

    logger.info("Scanning resumes directory for PDFs...")
    # Find all subdirectories which represent categories
    subdirs = [d for d in resumes_dir.iterdir() if d.is_dir() and d.name != "__pycache__"]
    
    for subdir in subdirs:
        category_name = subdir.name
        # Match resumes in this category
        pdfs = [p for p in subdir.glob("*.pdf")]
        if not pdfs:
            # Try recursive check just in case
            pdfs = [p for p in subdir.rglob("*.pdf")]
            
        if pdfs:
            # Clean and limit
            sampled_pdfs = pdfs[:limit_per_cat]
            categories[category_name] = sampled_pdfs
            logger.info(f"  Category '{category_name}': Found {len(pdfs)} PDFs (sampled {len(sampled_pdfs)})")
            
    return categories


def build_dataset(categories: Dict[str, List[Path]], limit_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build positive and negative training pairs and extract training features"""
    X_list = []
    y_list = []
    
    extractor = PDFTextExtractor()
    feature_extractor = ResumeFeatureExtractor()
    jd_processor = JobDescriptionProcessor()
    
    # Initialize matcher without ML to compute target rule-based + semantic score
    matcher = ResumeJDMatcher(use_semantic=True, use_ensemble_ml=False)
    # Scorer to extract numerical feature vectors
    scorer = EnsembleResumeScorer(model_type='ensemble')
    
    # Pre-extract resume texts and features to save time
    logger.info("\n=== Step 1: Pre-Extracting Resume Texts & Features ===")
    resume_cache = {}
    
    # Flatten all PDFs
    all_pdfs = []
    for cat_name, pdf_list in categories.items():
        for pdf_path in pdf_list:
            all_pdfs.append((cat_name, pdf_path))
            
    # Limit total resumes processed if specified
    if len(all_pdfs) > limit_samples:
        logger.info(f"Limiting resumes to process from {len(all_pdfs)} to {limit_samples} to speed up training")
        all_pdfs = random.sample(all_pdfs, limit_samples)
        
    for i, (cat_name, pdf_path) in enumerate(all_pdfs):
        logger.info(f"Processing resume {i+1}/{len(all_pdfs)}: {pdf_path.name}")
        
        # Extract Text
        ext_result = extractor.extract_text(str(pdf_path))
        if not ext_result['success']:
            logger.warning(f"Skipped {pdf_path.name}: extraction failed")
            continue
            
        # Extract Features
        res_features = feature_extractor.batch_extract(
            {str(pdf_path): ext_result['text']},
            {str(pdf_path): cat_name}
        )
        
        if str(pdf_path) in res_features:
            resume_cache[str(pdf_path)] = {
                'raw_text': ext_result['text'],
                'features': res_features[str(pdf_path)],
                'category': cat_name
            }
            
    logger.info(f"Successfully extracted {len(resume_cache)} resumes")
    
    logger.info("\n=== Step 2: Generating Balanced Training Pairs ===")
    
    # Unique categories that we have successfully parsed resumes for
    valid_categories = list(set(item['category'] for item in resume_cache.values()))
    
    if not valid_categories:
        raise ValueError("No resumes could be successfully parsed. Check Tesseract OCR and PDF files.")
        
    # Pre-extract Job Requirements for each category
    job_cache = {}
    for cat in valid_categories:
        jd_data = find_job_description(cat)
        job_reqs = jd_processor.process(jd_data['description'], jd_data['title'])
        job_cache[cat] = job_reqs
        
    # Build Pairs
    pair_count = 0
    for resume_path, res_data in resume_cache.items():
        res_cat = res_data['category']
        res_features_obj = res_data['features']
        
        # 1. POSITIVE PAIR: Match with its own category job
        job_reqs = job_cache[res_cat]
        
        # Calculate target rule-based + semantic score
        match_res = matcher.calculate_match(res_features_obj, job_reqs)
        target_score = match_res['total_score']
        
        # Prepare feature vector
        feat_vector = scorer.prepare_features(res_features_obj.to_dict(), job_reqs.to_dict())
        
        # Overwrite indices 7, 8, 9 with exact semantic similarity values
        tfidf = match_res.get('semantic_details', {}).get('details', {}).get('tfidf_cosine', 0.5)
        cosine = match_res.get('semantic_details', {}).get('details', {}).get('combined', 0.5)
        jaccard = match_res.get('semantic_details', {}).get('details', {}).get('jaccard', 0.5)
        
        feat_vector[0][7] = tfidf
        feat_vector[0][8] = cosine
        feat_vector[0][9] = jaccard
        
        X_list.append(feat_vector[0])
        y_list.append(target_score)
        pair_count += 1
        
        # 2. NEGATIVE PAIRS: Match with other category jobs to teach the model mismatches
        # Select up to 2 other categories randomly
        other_cats = [c for c in valid_categories if c != res_cat]
        if other_cats:
            neg_cats = random.sample(other_cats, min(len(other_cats), 2))
            for neg_cat in neg_cats:
                neg_job_reqs = job_cache[neg_cat]
                
                # Match
                neg_match_res = matcher.calculate_match(res_features_obj, neg_job_reqs)
                neg_target_score = neg_match_res['total_score']
                
                # Prepare features
                neg_feat_vector = scorer.prepare_features(res_features_obj.to_dict(), neg_job_reqs.to_dict())
                
                # Semantic overrides
                neg_tfidf = neg_match_res.get('semantic_details', {}).get('details', {}).get('tfidf_cosine', 0.1)
                neg_cosine = neg_match_res.get('semantic_details', {}).get('details', {}).get('combined', 0.1)
                neg_jaccard = neg_match_res.get('semantic_details', {}).get('details', {}).get('jaccard', 0.1)
                
                neg_feat_vector[0][7] = neg_tfidf
                neg_feat_vector[0][8] = neg_cosine
                neg_feat_vector[0][9] = neg_jaccard
                
                X_list.append(neg_feat_vector[0])
                y_list.append(neg_target_score)
                pair_count += 1
                
    logger.info(f"Generated {pair_count} training pairs (balanced positive/negative matches)")
    
    return np.array(X_list), np.array(y_list)


def main():
    parser = argparse.ArgumentParser(description="Hirix ML Model Active Training Script")
    parser.add_argument('--limit-resumes', type=int, default=120, help="Max resumes to parse (default: 120)")
    parser.add_argument('--limit-per-cat', type=int, default=6, help="Max resumes per category (default: 6)")
    parser.add_argument('--output-model', type=str, default=str(MODELS_DIR / "ensemble_models.pkl"), help="Output model path")
    args = parser.parse_args()
    
    start_time = time.time()
    
    logger.info("=" * 60)
    logger.info("HIRIX RESUME SCREENING SYSTEM - ML TRAINING SUITE")
    logger.info("=" * 60)
    logger.info(f"Resumes Directory: {RESUMES_DIR}")
    logger.info(f"Models Directory:  {MODELS_DIR}")
    logger.info(f"Postings CSV:      {POSTINGS_CSV}")
    
    # 1. Collect PDFs
    categories = collect_resumes(RESUMES_DIR, args.limit_per_cat)
    if not categories:
        logger.error("No resumes categories found in Resumes PDF dir. Aborting.")
        return
        
    # 2. Build Dataset
    X, y = build_dataset(categories, args.limit_resumes)
    
    logger.info(f"\nDataset built successfully:")
    logger.info(f"  Feature shape: {X.shape}")
    logger.info(f"  Target shape:  {y.shape}")
    logger.info(f"  Mean Score:    {np.mean(y):.3f} (Standard Dev: {np.std(y):.3f})")
    logger.info(f"  Score Range:   {np.min(y):.3f} to {np.max(y):.3f}")
    
    # 3. Train Models
    logger.info("\n=== Step 3: Training Ensemble ML Models ===")
    
    # Shuffle dataset
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    # Train/Validation split
    split_idx = int(X.shape[0] * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    logger.info(f"Training split:   {X_train.shape[0]} samples")
    logger.info(f"Validation split: {X_val.shape[0]} samples")
    
    # Train
    scorer = EnsembleResumeScorer(model_type='ensemble')
    results = scorer.train(X_train, y_train, X_val, y_val)
    
    # 4. Save Models
    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
    scorer.save_models(args.output_model)
    
    # 5. Display Evaluation
    logger.info("\n" + "=" * 60)
    logger.info("MODEL TRAINING COMPLETED SUCCESSFULY!")
    logger.info("=" * 60)
    
    # Print metrics
    for model_name, metrics in results.items():
        logger.info(f"Model: {model_name.upper()}")
        for metric_name, val in metrics.items():
            logger.info(f"  - {metric_name.upper()}: {val:.5f}")
            
    # Print feature importances
    logger.info("\n=== Feature Importance (Random Forest & XGBoost) ===")
    importance = scorer.get_feature_importance()
    
    rf_imp = sorted([(k, v) for k, v in importance.items() if 'rf_' in k], key=lambda x: x[1], reverse=True)
    xgb_imp = sorted([(k, v) for k, v in importance.items() if 'xgb_' in k], key=lambda x: x[1], reverse=True)
    
    logger.info("Random Forest Feature Importances:")
    for name, imp in rf_imp[:5]:
        clean_name = name.replace("rf_", "")
        logger.info(f"  {clean_name:<25}: {imp:.4f}")
        
    if xgb_imp:
        logger.info("\nXGBoost Feature Importances:")
        for name, imp in xgb_imp[:5]:
            clean_name = name.replace("xgb_", "")
            logger.info(f"  {clean_name:<25}: {imp:.4f}")
            
    total_time = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info(f"Trained file saved at: {args.output_model}")
    logger.info(f"Total processing time: {total_time:.2f} seconds")
    logger.info("=" * 60 + "\n")


if __name__ == "__main__":
    main()
