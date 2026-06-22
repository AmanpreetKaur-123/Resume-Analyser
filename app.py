"""
Hirix Resume Screening System - Main Application Orchestrator
Command-line interface for batch processing resumes against job descriptions
"""

import os
import sys
import time
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# Add core to path
sys.path.insert(0, str(Path(__file__).parent))

# Custom JSON encoder that handles numpy types
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, np.integer)):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.complexfloating):
            return {'real': obj.real, 'imag': obj.imag}
        if isinstance(obj, set):
            return list(obj)
        return super().default(obj)

from core.config import (
    RESUMES_DIR, POSTINGS_CSV, RELEVANCE_THRESHOLD_DEFAULT,
    COARSE_FILTER_THRESHOLD, COARSE_FILTER_ENABLED, MIN_RESUME_WORDS
)
from core.text_extractor import PDFTextExtractor
from core.feature_extractor import ResumeFeatureExtractor
from core.jd_processor import JobDescriptionProcessor
from core.matcher import ResumeJDMatcher
from core.ranker import ResumeRanker, QuickRelevanceFilter, RankedResume

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hirix.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class HirixScreeningSystem:
    """
    Main Hirix Resume Screening System
    Orchestrates the entire pipeline from text extraction to ranking
    """
    
    def __init__(self, use_semantic: bool = False, use_ocr: bool = True,
                 use_ensemble_ml: bool = False, ensemble_model_type: str = 'ensemble',
                 relevance_threshold: float = RELEVANCE_THRESHOLD_DEFAULT,
                 use_coarse_filter: bool = COARSE_FILTER_ENABLED,
                 coarse_filter_threshold: float = COARSE_FILTER_THRESHOLD):
        """
        Initialize Hirix system
        
        Args:
            use_semantic: Enable semantic similarity (slower but more accurate)
            use_ocr: Enable OCR fallback for scanned/image-based PDFs
            use_ensemble_ml: Enable ensemble ML models (XGBoost, RF, LR)
            ensemble_model_type: 'xgboost', 'random_forest', 'logistic_regression', or 'ensemble'
            relevance_threshold: Minimum score (0-1) for final relevance classification
            use_coarse_filter: Enable Stage 1 coarse pre-filter before feature extraction
            coarse_filter_threshold: Minimum coarse score (0-1) to pass to Stage 2
        """
        self.use_semantic = use_semantic
        self.use_ocr = use_ocr
        self.use_ensemble_ml = use_ensemble_ml
        self.ensemble_model_type = ensemble_model_type
        self.relevance_threshold = relevance_threshold
        self.use_coarse_filter = use_coarse_filter
        self.coarse_filter_threshold = coarse_filter_threshold
        
        # Initialize components
        logger.info("Initializing Hirix components...")
        self.text_extractor = PDFTextExtractor()
        self.feature_extractor = ResumeFeatureExtractor()
        self.jd_processor = JobDescriptionProcessor()
        self.matcher = ResumeJDMatcher(
            use_semantic=use_semantic,
            use_ensemble_ml=use_ensemble_ml,
            ensemble_model_type=ensemble_model_type
        )
        self.coarse_filter = QuickRelevanceFilter(
            threshold=coarse_filter_threshold,
            min_words=MIN_RESUME_WORDS
        ) if use_coarse_filter else None
        
        logger.info("Hirix system initialized successfully")
    
    def screen_resumes(self,
                       job_text: str,
                       resume_files: List[str],
                       job_title: str = "",
                       top_n: int = 50,
                       min_score: float = 0.1) -> Dict[str, Any]:
        """
        Two-stage screening pipeline:
          Stage 1 (Coarse): Quick keyword/skills check on RAW TEXT -> filters out obviously irrelevant resumes
          Stage 2 (Fine):   Detailed feature extraction + matching + classification on the subset
        
        Args:
            job_text: Job description text
            resume_files: List of PDF resume file paths
            job_title: Job title (optional)
            top_n: Number of top results to return
            min_score: Minimum score threshold
            
        Returns:
            dict: Ranked results with analytics and coarse-filter stats
        """
        start_time = time.time()
        logger.info(f"Starting two-stage screening pipeline for {len(resume_files)} resumes")
        
        # Step 1: Process Job Description
        logger.info("Processing job description...")
        job_requirements = self.jd_processor.process(job_text, job_title)
        logger.info(f"Extracted {len(job_requirements.required_skills)} required skills, "
                   f"{len(job_requirements.preferred_skills)} preferred skills")
        
        # Step 2: Extract text from resumes
        logger.info("Extracting text from resumes...")
        extraction_results = self._extract_resume_texts(resume_files)
        successful_extractions = {k: v for k, v in extraction_results.items() if v['success']}
        logger.info(f"Successfully extracted text from {len(successful_extractions)}/{len(resume_files)} resumes")
        
        # ─── Stage 1: Coarse Pre-Filter on RAW TEXT ───
        coarse_filtered = []   # Resumes that FAIL coarse filter (go straight to non-relevant)
        passed_coarse = {}     # Resumes that PASS coarse filter -> go to Stage 2
        
        if self.use_coarse_filter and self.coarse_filter:
            logger.info("Stage 1: Running coarse pre-filter on raw text...")
            for file_path, result in successful_extractions.items():
                coarse = self.coarse_filter.filter_resume(result['text'], job_requirements)
                if coarse['should_process']:
                    passed_coarse[file_path] = result
                else:
                    coarse_filtered.append({
                        'file_path': file_path,
                        'file_name': file_path.split('/')[-1].split('\\')[-1],
                        'coarse_score': coarse['coarse_score'],
                        'quick_reasons': coarse['quick_reasons'],
                        'word_count': coarse['word_count'],
                        'keyword_overlap': coarse.get('keyword_overlap', 0),
                        'skills_coverage': coarse.get('skills_coverage', 0)
                    })
            logger.info(
                f"Coarse filter: {len(passed_coarse)} passed, {len(coarse_filtered)} filtered out "
                f"(threshold={self.coarse_filter_threshold})"
            )
        else:
            passed_coarse = successful_extractions
            logger.info("Coarse filter disabled - all extracted resumes proceed to Stage 2")
        
        # Step 3: Extract features from PASSED resumes only (Stage 2)
        logger.info("Stage 2: Extracting detailed features from passed resumes...")
        resume_features = self._extract_resume_features(passed_coarse)
        logger.info(f"Extracted features from {len(resume_features)} resumes")
        
        # Step 4: Calculate matches on PASSED resumes
        logger.info("Calculating detailed match scores...")
        match_results = self._calculate_matches(resume_features, job_requirements)
        logger.info(f"Calculated scores for {len(match_results)} resumes")
        
        # Step 5: Rank and classify (fine-grained) on PASSED resumes
        logger.info("Ranking and classifying results...")
        ranker = ResumeRanker(
            top_n=top_n,
            min_score=min_score,
            relevance_threshold=self.relevance_threshold
        )
        ranked_results = ranker.rank_resumes(match_results, resume_features)
        logger.info(f"Top candidate score: {ranked_results[0].total_score:.3f}" if ranked_results else "No candidates found")
        
        # Build non-relevant list: coarse-filtered + fine-classified non-relevant
        coarse_non_relevant = self._build_coarse_non_relevant(coarse_filtered, len(ranked_results) + len(coarse_filtered))
        fine_non_relevant = ranker.get_non_relevant_results()
        all_non_relevant = coarse_non_relevant + fine_non_relevant
        
        # Combine for analytics: all classified resumes
        all_relevant = ranker.get_relevant_results()
        
        # Calculate processing time
        processing_time = time.time() - start_time
        logger.info(f"Screening completed in {processing_time:.2f} seconds")
        
        # Prepare output
        return {
            'results': [r.to_dict() for r in ranked_results],
            'relevant_resumes': [r.to_dict() for r in all_relevant],
            'non_relevant_resumes': [r.to_dict() for r in all_non_relevant],
            'coarse_filtered': coarse_filtered,
            'analytics': ranker.get_analytics(),
            'processing_stats': {
                'total_resumes': len(resume_files),
                'successful_extractions': len(successful_extractions),
                'failed_extractions': len(resume_files) - len(successful_extractions),
                'coarse_filtered_count': len(coarse_filtered),
                'stage2_processed_count': len(passed_coarse),
                'processing_time_seconds': round(processing_time, 2),
                'resumes_per_second': round(len(resume_files) / processing_time, 2) if processing_time > 0 else 0
            },
            'job_requirements': job_requirements.to_dict(),
            'classification_settings': {
                'relevance_threshold': self.relevance_threshold,
                'coarse_filter_enabled': self.use_coarse_filter,
                'coarse_filter_threshold': self.coarse_filter_threshold if self.use_coarse_filter else None,
                'total_classified': len(all_relevant) + len(all_non_relevant),
                'relevant_count': len(all_relevant),
                'non_relevant_count': len(all_non_relevant),
                'coarse_filtered_count': len(coarse_filtered)
            }
        }
    
    def _build_coarse_non_relevant(self, coarse_filtered: List[Dict], start_rank: int) -> List[RankedResume]:
        """Convert coarse-filtered rejects into RankedResume objects for unified output"""
        results = []
        for i, item in enumerate(coarse_filtered):
            rr = RankedResume(
                file_path=item['file_path'],
                file_name=item['file_name'],
                category="Unknown",
                rank=start_rank + i,
                total_score=item['coarse_score'],
                relevance_percentage=round(item['coarse_score'] * 100, 1),
                skills_score=0.0,
                experience_score=0.0,
                education_score=0.0,
                semantic_score=0.0,
                matched_skills=[],
                missing_skills=[],
                is_relevant=False,
                relevance_label="Not Relevant",
                rejection_reasons=[
                    "[Stage 1 - Coarse Filter] " + r for r in item['quick_reasons']
                ] + [f"Coarse score: {item['coarse_score']:.2f}"]
            )
            results.append(rr)
        return results
    
    def _extract_resume_texts(self, resume_files: List[str]) -> Dict[str, Dict[str, Any]]:
        """Extract text from all resume PDFs"""
        results = {}
        
        for i, file_path in enumerate(resume_files):
            if i % 100 == 0:
                logger.info(f"Extracted {i}/{len(resume_files)} resumes...")
            
            result = self.text_extractor.extract_text(file_path)
            results[file_path] = result
            
            if not result['success']:
                logger.warning(f"Failed to extract text from {file_path}: {result.get('error', 'Unknown error')}")
        
        return results
    
    def _extract_resume_features(self, extraction_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Extract features from resume texts"""
        texts = {}
        categories = {}
        
        for file_path, result in extraction_results.items():
            texts[file_path] = result['text']
            
            # Extract category from directory path
            parts = file_path.split(os.sep)
            if len(parts) > 1:
                categories[file_path] = parts[-2]  # Parent directory name
            else:
                categories[file_path] = "Unknown"
        
        return self.feature_extractor.batch_extract(texts, categories)
    
    def _calculate_matches(self, 
                          resume_features: Dict[str, Any], 
                          job_requirements: Any) -> Dict[str, Dict[str, Any]]:
        """Calculate match scores for all resumes"""
        results = {}
        
        for i, (file_path, features) in enumerate(resume_features.items()):
            if i % 100 == 0:
                logger.info(f"Processed {i}/{len(resume_features)} matches...")
            
            match_result = self.matcher.calculate_match(features, job_requirements)
            results[file_path] = match_result
        
        return results
    
    def screen_from_dataset(self,
                           job_text: str,
                           categories: Optional[List[str]] = None,
                           max_resumes: int = 1000,
                           job_title: str = "",
                           top_n: int = 50,
                           min_score: float = 0.1) -> Dict[str, Any]:
        """
        Screen resumes from the existing dataset
        
        Args:
            job_text: Job description text
            categories: Specific categories to include (None = all)
            max_resumes: Maximum number of resumes to process
            job_title: Job title
            top_n: Number of top results
            min_score: Minimum score threshold
            
        Returns:
            dict: Ranked results with analytics
        """
        # Collect resume files from dataset
        resume_files = []
        
        if categories:
            for category in categories:
                category_path = os.path.join(RESUMES_DIR, category)
                if os.path.exists(category_path):
                    for root, _, files in os.walk(category_path):
                        for file in files:
                            if file.lower().endswith('.pdf'):
                                resume_files.append(os.path.join(root, file))
        else:
            for root, _, files in os.walk(RESUMES_DIR):
                for file in files:
                    if file.lower().endswith('.pdf'):
                        resume_files.append(os.path.join(root, file))
        
        # Limit to max_resumes
        if len(resume_files) > max_resumes:
            logger.info(f"Limiting from {len(resume_files)} to {max_resumes} resumes")
            resume_files = resume_files[:max_resumes]
        
        logger.info(f"Found {len(resume_files)} resumes to screen")
        
        return self.screen_resumes(job_text, resume_files, job_title, top_n, min_score)


def create_sample_jd() -> str:
    """Create a sample job description for testing"""
    return """
    Senior Data Scientist - Machine Learning
    
    About the Role:
    We are seeking an experienced Data Scientist with strong machine learning and programming skills 
    to join our growing AI team. You will work on cutting-edge projects involving predictive modeling, 
    NLP, and deep learning.
    
    Requirements:
    - Bachelor's or Master's degree in Computer Science, Statistics, Mathematics, or related field
    - 5+ years of experience in data science or machine learning
    - Strong programming skills in Python and R
    - Experience with machine learning frameworks: TensorFlow, PyTorch, scikit-learn
    - Proficiency in SQL and NoSQL databases
    - Experience with cloud platforms (AWS, GCP, or Azure)
    - Knowledge of NLP, computer vision, or recommender systems
    - Experience with big data tools: Spark, Hadoop, Kafka
    - Strong problem-solving and analytical skills
    - Excellent communication and presentation skills
    
    Preferred:
    - PhD in Machine Learning or related field
    - Experience with MLOps and model deployment
    - Knowledge of Docker and Kubernetes
    - Publications in top-tier ML conferences
    
    Responsibilities:
    - Develop and deploy machine learning models
    - Design and implement data pipelines
    - Collaborate with engineering and product teams
    - Mentor junior data scientists
    - Present findings to stakeholders
    
    Location: San Francisco, CA (Hybrid)
    Salary: $150,000 - $220,000 per year
    """


def main():
    """Main entry point with command-line interface"""
    parser = argparse.ArgumentParser(description='Hirix AI Resume Screening System')
    parser.add_argument('--job-text', type=str, help='Job description text or file path')
    parser.add_argument('--resumes-dir', type=str, help='Directory containing resume PDFs')
    parser.add_argument('--categories', type=str, nargs='+', help='Specific resume categories to include')
    parser.add_argument('--max-resumes', type=int, default=1000, help='Maximum number of resumes to process')
    parser.add_argument('--top-n', type=int, default=50, help='Number of top results to return')
    parser.add_argument('--min-score', type=float, default=0.1, help='Minimum score threshold')
    parser.add_argument('--use-semantic', action='store_true', help='Enable semantic similarity')
    parser.add_argument('--use-ensemble-ml', action='store_true', help='Enable AI/ML ensemble models')
    parser.add_argument('--ml-model', type=str, default='ensemble',
                       choices=['ensemble', 'xgboost', 'random_forest', 'logistic_regression'],
                       help='ML model type for ensemble scoring')
    parser.add_argument('--output', type=str, default='screening_results.json', help='Output file path')
    parser.add_argument('--sample', action='store_true', help='Use sample job description for testing')
    parser.add_argument('--relevance-threshold', type=float, default=RELEVANCE_THRESHOLD_DEFAULT,
                       help='Minimum score (0-1) for a resume to be classified as relevant (default: 0.50)')
    parser.add_argument('--disable-coarse-filter', action='store_true',
                       help='Disable Stage 1 coarse pre-filter (process all resumes through full pipeline)')
    parser.add_argument('--coarse-filter-threshold', type=float, default=COARSE_FILTER_THRESHOLD,
                       help='Stage 1 coarse filter threshold (default: 0.15). Lower = more resumes pass to Stage 2')
    
    args = parser.parse_args()
    
    # Initialize system with AI/ML + two-stage options
    hirix = HirixScreeningSystem(
        use_semantic=args.use_semantic,
        use_ensemble_ml=args.use_ensemble_ml,
        ensemble_model_type=args.ml_model,
        relevance_threshold=args.relevance_threshold,
        use_coarse_filter=not args.disable_coarse_filter,
        coarse_filter_threshold=args.coarse_filter_threshold
    )
    
    # Get job description
    if args.sample:
        job_text = create_sample_jd()
        job_title = "Senior Data Scientist"
        print("Using sample job description for testing...")
    elif args.job_text:
        if os.path.exists(args.job_text):
            with open(args.job_text, 'r') as f:
                job_text = f.read()
        else:
            job_text = args.job_text
        job_title = ""
    else:
        print("Please provide --job-text or use --sample for testing")
        return
    
    # Run screening
    print(f"\n{'='*60}")
    print("HirIX AI RESUME SCREENING SYSTEM")
    print(f"{'='*60}\n")
    
    if args.resumes_dir:
        # Process specific directory
        resume_files = []
        for root, _, files in os.walk(args.resumes_dir):
            for file in files:
                if file.lower().endswith('.pdf'):
                    resume_files.append(os.path.join(root, file))
        
        results = hirix.screen_resumes(
            job_text=job_text,
            resume_files=resume_files[:args.max_resumes],
            job_title=job_title,
            top_n=args.top_n,
            min_score=args.min_score
        )
    else:
        # Process from dataset
        results = hirix.screen_from_dataset(
            job_text=job_text,
            categories=args.categories,
            max_resumes=args.max_resumes,
            job_title=job_title,
            top_n=args.top_n,
            min_score=args.min_score
        )
    
    # Display results
    print(f"\n{'='*60}")
    print("SCREENING RESULTS")
    print(f"{'='*60}\n")
    
    analytics = results['analytics']
    stats = results['processing_stats']
    classification = results['classification_settings']
    
    print(f"Total Resumes Processed: {stats['total_resumes']}")
    print(f"Successful Extractions: {stats['successful_extractions']}")
    print(f"Processing Time: {stats['processing_time_seconds']:.2f} seconds")
    print(f"Speed: {stats['resumes_per_second']:.1f} resumes/second")
    print(f"\nTop Candidate Score: {analytics.get('highest_score', 0):.1%}")
    print(f"Average Score: {analytics.get('average_score', 0):.1%}")
    
    # Two-stage pipeline summary
    print(f"\n{'='*60}")
    print("TWO-STAGE PIPELINE SUMMARY")
    print(f"{'='*60}")
    coarse_enabled = classification.get('coarse_filter_enabled', False)
    if coarse_enabled:
        coarse_count = stats.get('coarse_filtered_count', 0)
        stage2_count = stats.get('stage2_processed_count', 0)
        print(f"Stage 1 (Coarse Filter):  {coarse_count} resumes filtered out (skipped feature extraction)")
        print(f"Stage 2 (Fine Pipeline):  {stage2_count} resumes processed with full NLP + matching")
        print(f"  -> Time saved by skipping detailed extraction on {coarse_count} resumes")
    else:
        print("Stage 1 (Coarse Filter):  DISABLED")
        print(f"All {stats['successful_extractions']} resumes processed through full pipeline")
    
    # Relevance Classification Summary
    print(f"\n{'='*60}")
    print("RELEVANCE CLASSIFICATION")
    print(f"{'='*60}")
    print(f"Relevance Threshold: {classification['relevance_threshold']:.0%}")
    print(f"  Relevant Resumes:    {classification['relevant_count']} ({classification['relevant_count']/max(classification['total_classified'],1)*100:.1f}%)")
    print(f"  Non-Relevant Resumes: {classification['non_relevant_count']} ({classification['non_relevant_count']/max(classification['total_classified'],1)*100:.1f}%)")
    
    # Relevant Resumes
    print(f"\n{'='*60}")
    print(f"RELEVANT RESUMES (Score >= {classification['relevance_threshold']:.0%})")
    print(f"{'='*60}")
    
    relevant = results['relevant_resumes']
    if relevant:
        for i, result in enumerate(relevant[:10]):
            label_icon = "[HIGH]" if result['relevance_label'] == "Highly Relevant" else "[REL] "
            print(f"\n{label_icon} #{result['rank']} - {result['file_name']}")
            print(f"   Score: {result['relevance_percentage']}% | Label: {result['relevance_label']}")
            print(f"   Skills: {result['skills_score']:.1%} | Exp: {result['experience_score']:.1%} | Edu: {result['education_score']:.1%}")
            print(f"   Matched: {', '.join(result['matched_skills'][:5])}")
        if len(relevant) > 10:
            print(f"\n... and {len(relevant) - 10} more relevant resumes")
    else:
        print("\nNo resumes met the relevance threshold.")
    
    # Non-Relevant Resumes
    print(f"\n{'='*60}")
    print(f"NON-RELEVANT RESUMES (Score < {classification['relevance_threshold']:.0%})")
    print(f"{'='*60}")
    
    non_relevant = results['non_relevant_resumes']
    if non_relevant:
        for i, result in enumerate(non_relevant[:10]):
            label_icon = "[LOW] " if result['relevance_label'] == "Not Relevant" else "[PART] "
            print(f"\n{label_icon} #{result['rank']} - {result['file_name']}")
            print(f"   Score: {result['relevance_percentage']}% | Label: {result['relevance_label']}")
            if result.get('rejection_reasons'):
                for reason in result['rejection_reasons'][:2]:
                    print(f"   [!] {reason}")
        if len(non_relevant) > 10:
            print(f"\n... and {len(non_relevant) - 10} more non-relevant resumes")
    else:
        print("\nAll resumes met the relevance threshold.")
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyJSONEncoder)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {args.output}")
    print(f"  - relevant_resumes: {len(relevant)} entries")
    print(f"  - non_relevant_resumes: {len(non_relevant)} entries")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
