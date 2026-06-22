"""
Hirix Resume Screening System - AI/ML Matching & Scoring Algorithm
Integrates ensemble ML models (XGBoost, Random Forest, Logistic Regression)
with semantic similarity (TF-IDF Cosine, BERT embeddings) for resume scoring
"""

import re
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter
import logging

from rapidfuzz import fuzz

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import (
    SKILLS_WEIGHT,
    EXPERIENCE_WEIGHT,
    EDUCATION_WEIGHT,
    SEMANTIC_WEIGHT,
    EXPERIENCE_LEVELS,
    MODELS_DIR
)
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobRequirements
from core.preprocessor import TextPreprocessor
from core.ensemble_models import EnsembleResumeScorer, SemanticSimilarityCalculator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResumeJDMatcher:
    """
    AI/ML Resume-JD Matcher with Ensemble Learning and Semantic Similarity
    Uses multiple ML models and semantic techniques for robust scoring
    """
    
    def __init__(self, 
                 use_semantic: bool = True,
                 use_ensemble_ml: bool = False,
                 ensemble_model_type: str = 'ensemble'):
        """
        Initialize matcher with ML and semantic capabilities
        
        Args:
            use_semantic: Enable semantic similarity (TF-IDF + BERT)
            use_ensemble_ml: Enable ensemble ML models (XGBoost, RF, LR)
            ensemble_model_type: 'xgboost', 'random_forest', 'logistic_regression', or 'ensemble'
        """
        self.use_semantic = use_semantic
        self.use_ensemble_ml = use_ensemble_ml
        self.ensemble_model_type = ensemble_model_type
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.semantic_calculator = SemanticSimilarityCalculator(use_bert=use_semantic)
        
        # Ensemble ML scorer (only initialized if enabled)
        self.ensemble_scorer = None
        if use_ensemble_ml:
            try:
                self.ensemble_scorer = EnsembleResumeScorer(model_type=ensemble_model_type)
                model_path = MODELS_DIR / "ensemble_models.pkl"
                if model_path.exists():
                    self.ensemble_scorer.load_models(str(model_path))
                    logger.info(f"Loaded trained ensemble ML models from {model_path}")
                else:
                    logger.warning(f"Trained ML models not found at {model_path}. ML scoring will use fallback heuristic.")
            except Exception as e:
                logger.warning(f"Failed to initialize/load ensemble scorer: {e}")
                self.use_ensemble_ml = False
        
        # TF-IDF for traditional semantic similarity
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True
        )
        
        # BERT model (optional)
        self.bert_model = None
        if use_semantic:
            self._init_bert_model()
    
    def _init_bert_model(self):
        """Initialize BERT model for semantic similarity"""
        try:
            from sentence_transformers import SentenceTransformer
            self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded BERT semantic similarity model")
        except (ImportError, OSError) as e:
            logger.warning(f"sentence-transformers not available ({type(e).__name__}), using TF-IDF only")
    
    def calculate_match(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """
        Calculate comprehensive match score using AI/ML ensemble + semantic similarity
        
        Returns:
            dict: {
                'total_score': float (0-1),
                'skills_score': float (0-1),
                'experience_score': float (0-1),
                'education_score': float (0-1),
                'semantic_score': float (0-1),
                'ml_score': float (0-1),        # ML ensemble score
                'matched_skills': list,
                'missing_skills': list,
                'semantic_details': dict,
                'ml_predictions': dict,
                'relevance_percentage': float
            }
        """
        # 1. Calculate individual component scores
        skills_result = self._calculate_skills_match(resume, job)
        experience_result = self._calculate_experience_match(resume, job)
        education_result = self._calculate_education_match(resume, job)
        semantic_result = self._calculate_semantic_similarity(resume, job)
        
        # 2. ML Ensemble Score (if enabled)
        ml_result = self._calculate_ml_score(resume, job)
        
        # 3. Combine scores
        # If ML ensemble is available, blend with rule-based scores
        if ml_result['score'] > 0:
            # Weighted combination: 60% rule-based + 40% ML ensemble
            rule_based_score = (
                skills_result['score'] * SKILLS_WEIGHT +
                experience_result['score'] * EXPERIENCE_WEIGHT +
                education_result['score'] * EDUCATION_WEIGHT +
                semantic_result['score'] * SEMANTIC_WEIGHT
            )
            total_score = (rule_based_score * 0.6) + (ml_result['score'] * 0.4)
        else:
            # Use rule-based scoring only
            total_score = (
                skills_result['score'] * SKILLS_WEIGHT +
                experience_result['score'] * EXPERIENCE_WEIGHT +
                education_result['score'] * EDUCATION_WEIGHT +
                semantic_result['score'] * SEMANTIC_WEIGHT
            )
        
        return {
            'total_score': round(total_score, 4),
            'skills_score': round(skills_result['score'], 4),
            'experience_score': round(experience_result['score'], 4),
            'education_score': round(education_result['score'], 4),
            'semantic_score': round(semantic_result['score'], 4),
            'ml_score': round(ml_result['score'], 4),
            'matched_skills': skills_result['matched'],
            'missing_skills': skills_result['missing'],
            'experience_details': experience_result,
            'education_details': education_result,
            'semantic_details': semantic_result,
            'ml_predictions': ml_result.get('predictions', {}),
            'relevance_percentage': round(total_score * 100, 1)
        }
    
    def _calculate_ml_score(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """
        Calculate ML ensemble score
        """
        if not self.use_ensemble_ml or self.ensemble_scorer is None:
            return {'score': 0.0, 'predictions': {}}
        
        try:
            # Prepare features for ML models
            resume_dict = resume.to_dict()
            job_dict = job.to_dict()
            
            feature_vector = self.ensemble_scorer.prepare_features(resume_dict, job_dict)
            
            # Add semantic features
            semantic_scores = self.semantic_calculator.calculate_similarity(
                resume.raw_text, job.raw_text
            )
            
            # Fill semantic features in feature vector
            # Indices 7, 8, 9 are for semantic features based on prepare_features
            if feature_vector.shape[1] > 9:
                feature_vector[0][7] = semantic_scores.get('tfidf_cosine', 0.5)
                feature_vector[0][8] = semantic_scores.get('cosine_similarity', 0.5)
                feature_vector[0][9] = semantic_scores.get('jaccard', 0.5)
            
            # Predict using ensemble
            predictions = self.ensemble_scorer.predict(feature_vector)
            
            # Use ensemble or best model score
            if 'ensemble' in predictions:
                ml_score = predictions['ensemble']['score']
            elif 'meta_ensemble' in predictions:
                ml_score = predictions['meta_ensemble']['score']
            else:
                # Average available predictions
                scores = [p['score'] for p in predictions.values()]
                ml_score = np.mean(scores) if scores else 0.0
            
            return {
                'score': round(float(ml_score), 4),
                'predictions': predictions
            }
        
        except Exception as e:
            logger.warning(f"ML scoring failed: {e}")
            return {'score': 0.0, 'predictions': {}}
    
    def _fuzzy_skill_match(self, skill: str, resume_skills: set, raw_text: str = "", threshold: int = 80) -> bool:
        """Check if a skill is fuzzily present in the resume skills, or present exactly in raw text"""
        skill_lower = skill.lower()
        for r_skill in resume_skills:
            # Use ratio instead of partial_ratio to prevent substring false positives
            # (e.g. 'c' having 100% partial_ratio with 'object oriented programming')
            if fuzz.ratio(skill_lower, r_skill) >= threshold:
                return True
        # Fallback to exact match in raw text for dynamic skills not in the dictionary
        if raw_text and re.search(r'\b' + re.escape(skill_lower) + r'\b', raw_text.lower()):
            return True
        return False

    def _calculate_skills_match(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """Calculate skills match with enhanced weighting and balanced missing skills tracking, using fuzzy matching"""
        resume_skills = set(s.lower() for s in resume.all_skills)
        required_skills = set(s.lower() for s in job.required_skills)
        preferred_skills = set(s.lower() for s in job.preferred_skills)
        
        if not required_skills and not preferred_skills:
            return {'score': 1.0, 'matched': [], 'missing': [], 'coverage': 1.0}
        
        # Match required skills (fuzzy)
        matched_required = set()
        missing_required = set()
        for skill in required_skills:
            if self._fuzzy_skill_match(skill, resume_skills, resume.raw_text):
                matched_required.add(skill)
            else:
                missing_required.add(skill)
        
        required_score = len(matched_required) / len(required_skills) if required_skills else 1.0
        
        # Match preferred skills (bonus, fuzzy)
        matched_preferred = set()
        missing_preferred = set()
        for skill in preferred_skills:
            if self._fuzzy_skill_match(skill, resume_skills, resume.raw_text):
                matched_preferred.add(skill)
            else:
                missing_preferred.add(skill)
                
        preferred_score = len(matched_preferred) / len(preferred_skills) if preferred_skills else 1.0
        
        # Total coverage bonus (rewards candidates with more overall matched skills)
        total_job_skills_count = len(required_skills) + len(preferred_skills)
        total_matched_count = len(matched_required) + len(matched_preferred)
        total_coverage = total_matched_count / total_job_skills_count if total_job_skills_count else 1.0
        
        # Weighted score: 50% required, 30% preferred, 20% total coverage
        # Higher total coverage weight rewards candidates with more overall matched skills
        # (e.g., a candidate with React+Python preferred skills can outscore one missing Bootstrap)
        final_score = (required_score * 0.5) + (preferred_score * 0.3) + (total_coverage * 0.2)
        # Cap at 1.0 but don't penalize too harshly for missing non-critical skills
        final_score = min(1.0, final_score)
        
        all_matched = sorted(list(matched_required | matched_preferred))
        # Show both required and preferred missing skills so user can see full picture
        all_missing = sorted(list(missing_required | missing_preferred))
        
        total_job_skills = required_skills | preferred_skills
        matched_total = matched_required | matched_preferred
        coverage = len(matched_total) / len(total_job_skills) if total_job_skills else 1.0
        
        return {
            'score': final_score,
            'matched': all_matched,
            'missing': all_missing,
            'required_matched': len(matched_required),
            'required_total': len(required_skills),
            'preferred_matched': len(matched_preferred),
            'preferred_total': len(preferred_skills),
            'preferred_missing': sorted(list(missing_preferred)),
            'coverage': round(coverage, 4)
        }
    
    def _calculate_experience_match(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """Calculate experience match"""
        scores = []
        details = {}
        
        resume_years = resume.total_experience_years
        min_required = job.min_experience_years
        max_required = job.max_experience_years
        has_actual_experience = resume_years > 0 or any(t for t in (resume.job_titles or []) if t.strip())
        
        # Years match
        if resume_years == 0:
            years_score = 0.05  # No experience detected = very low score
        elif min_required > 0 or max_required < 50:
            if resume_years >= min_required:
                if max_required < 50 and resume_years > max_required:
                    years_score = 0.8
                else:
                    years_score = 1.0
            else:
                years_score = max(0, resume_years / min_required) if min_required > 0 else 0.5
        else:
            years_score = 0.5  # Job doesn't specify, resume has some → neutral
        
        scores.append(years_score)
        details['years_score'] = round(years_score, 4)
        details['resume_years'] = resume_years
        details['required_years'] = f"{min_required}-{max_required}"
        
        # Experience level match
        resume_level = resume.experience_level
        job_level = job.experience_level
        
        if not has_actual_experience:
            level_score = 0.05  # No experience = very low level score
        elif job_level != "any" and resume_level != "unknown":
            level_mapping = {"entry": 1, "mid": 2, "senior": 3, "expert": 4}
            resume_level_num = level_mapping.get(resume_level, 0)
            job_level_num = level_mapping.get(job_level, 0)
            
            if resume_level_num >= job_level_num:
                level_score = 1.0
            else:
                level_score = max(0.3, resume_level_num / job_level_num)
        else:
            level_score = 0.5  # Neutral when job says "any" or level unknown
        
        scores.append(level_score)
        details['level_score'] = round(level_score, 4)
        details['resume_level'] = resume_level
        details['job_level'] = job_level
        
        # Job title relevance
        resume_titles = [t.lower() for t in (resume.job_titles or []) if t.strip()]
        job_title = job.title.lower()
        title_score = self._calculate_title_relevance(resume_titles, job_title)
        if not resume_titles:
            title_score = 0.05  # No job titles in resume = very low score
        scores.append(title_score)
        details['title_score'] = round(title_score, 4)
        
        final_score = np.mean(scores)
        details['score'] = round(final_score, 4)
        
        return details
    
    def _calculate_title_relevance(self, resume_titles: List[str], job_title: str) -> float:
        """Calculate job title relevance"""
        if not resume_titles or not job_title:
            return 0.5
        
        job_words = set(job_title.split())
        max_overlap = 0
        
        for title in resume_titles:
            title_words = set(title.split())
            overlap = len(job_words & title_words) / len(job_words | title_words) if (job_words | title_words) else 0
            max_overlap = max(max_overlap, overlap)
        
        return max_overlap
    
    def _calculate_education_match(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """Calculate education match with robust degree detection"""
        scores = []
        details = {}
        
        # Degree level - expanded hierarchy with synonyms/abbreviations
        DEGREE_PATTERNS = {
            4: ["phd", "doctorate", "doctoral", "d.phil", "ph.d"],
            3: ["master", "masters", "m.s", "m.s.", "m.a", "m.a.", "mba", "m.tech", "m.e", "pg"],
            2: ["bachelor", "bachelors", "b.s", "b.s.", "b.a", "b.a.", "b.tech", "b.e", "b.e.", "b.sc", "bsc", "undergraduate", "graduation", "b.e(disp", "btech", "be "],
            1: ["associate", "associates", "diploma", "a.a", "a.s"]
        }
        
        resume_degrees = [d.lower() for d in resume.degrees]
        required_degree = job.required_degree.lower()
        
        def get_degree_level(deg_list):
            """Get highest degree level from list of degree strings"""
            max_level = 0
            for deg in deg_list:
                for level, patterns in DEGREE_PATTERNS.items():
                    for pattern in patterns:
                        # Use word-boundary-aware matching to avoid false positives
                        if pattern in deg or (len(pattern) > 2 and pattern in deg.replace(".", "").replace(" ", "")):
                            max_level = max(max_level, level)
                            break
            return max_level
        
        if required_degree:
            resume_max_level = get_degree_level(resume_degrees)
            
            # Map required degree string to level
            required_level = 2  # default bachelors
            for level, patterns in DEGREE_PATTERNS.items():
                if any(p in required_degree for p in patterns):
                    required_level = level
                    break
            
            if resume_max_level >= required_level:
                degree_score = 1.0
            else:
                degree_score = max(0.3, resume_max_level / required_level) if required_level > 0 else 1.0
        else:
            degree_score = 1.0
        
        scores.append(degree_score)
        details['degree_score'] = round(degree_score, 4)
        details['resume_degrees'] = resume_degrees
        details['required_degree'] = required_degree
        
        # Field of study - be lenient when JD lists multiple acceptable fields (CS OR IT OR related)
        resume_fields = set(f.lower() for f in resume.fields_of_study)
        job_fields = set(f.lower() for f in job.fields_of_study)
        
        if job_fields:
            overlap = resume_fields & job_fields
            if overlap:
                # If resume matches any listed field, give high score (not penalized for not matching ALL)
                # JDs often list alternatives: "CS, IT, or related field"
                field_score = 0.9 if len(overlap) >= len(job_fields) else 0.85
            else:
                field_score = self._check_related_fields(resume_fields, job_fields)
        else:
            field_score = 1.0
        
        scores.append(field_score)
        details['field_score'] = round(field_score, 4)
        details['matched_fields'] = list(resume_fields & job_fields)
        
        final_score = np.mean(scores)
        details['score'] = round(final_score, 4)
        
        return details
    
    def _check_related_fields(self, resume_fields: set, job_fields: set) -> float:
        """Check related fields"""
        related_pairs = {
            "computer science": ["software engineering", "information technology", "data science", "engineering"],
            "software engineering": ["computer science", "information technology", "engineering"],
            "data science": ["computer science", "statistics", "mathematics", "engineering"],
            "engineering": ["computer science", "software engineering", "electrical engineering"]
        }
        
        for rfield in resume_fields:
            for jfield in job_fields:
                if rfield in related_pairs.get(jfield, []):
                    return 0.7
                if jfield in related_pairs.get(rfield, []):
                    return 0.7
        
        return 0.3
    
    def _calculate_semantic_similarity(self, resume: ResumeFeatures, job: JobRequirements) -> Dict[str, Any]:
        """
        Calculate semantic similarity using multiple techniques:
        - TF-IDF Cosine Similarity
        - BERT Embeddings (if available)
        - Jaccard Similarity
        - N-gram Overlap
        """
        if not resume.raw_text or not job.raw_text:
            return {'score': 0.0, 'method': 'none'}
        
        try:
            # Use the semantic calculator for comprehensive similarity
            similarities = self.semantic_calculator.calculate_similarity(
                resume.raw_text, job.raw_text
            )
            
            # Return combined score
            return {
                'score': round(similarities.get('combined', 0.0), 4),
                'method': 'multi-technique',
                'details': similarities
            }
        
        except Exception as e:
            logger.error(f"Semantic similarity calculation failed: {e}")
            return {'score': 0.0, 'method': 'error'}
    
    def _clean_text(self, text: str) -> str:
        """Clean text for vectorization"""
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.lower().strip()


# Test function
if __name__ == "__main__":
    from core.feature_extractor import ResumeFeatures
    from core.jd_processor import JobRequirements
    
    # Create test data
    resume = ResumeFeatures()
    resume.all_skills = ["python", "tensorflow", "aws", "docker", "machine learning", "leadership"]
    resume.total_experience_years = 7
    resume.experience_level = "senior"
    resume.job_titles = ["senior software engineer", "ml engineer"]
    resume.degrees = ["master of science"]
    resume.fields_of_study = ["computer science"]
    resume.raw_text = "Experienced software engineer with expertise in ML and cloud computing. " \
                      "Built scalable ML pipelines using Python, TensorFlow, and AWS."
    
    job = JobRequirements()
    job.required_skills = ["python", "tensorflow", "machine learning", "aws"]
    job.preferred_skills = ["docker", "kubernetes"]
    job.min_experience_years = 5
    job.max_experience_years = 10
    job.experience_level = "senior"
    job.required_degree = "bachelors"
    job.fields_of_study = ["computer science", "data science"]
    job.title = "Senior ML Engineer"
    job.raw_text = "Looking for senior ML engineer with Python and TensorFlow experience. " \
                   "Must have AWS and machine learning expertise."
    job.responsibilities = ["Build ML models", "Deploy to cloud", "Optimize pipelines"]
    
    # Test with semantic + rule-based (no ML ensemble)
    matcher = ResumeJDMatcher(use_semantic=True, use_ensemble_ml=False)
    result = matcher.calculate_match(resume, job)
    
    import json
    print("=== AI/ML Resume Matcher Results ===")
    print(json.dumps({k: v for k, v in result.items() if k != 'semantic_details'}, indent=2))
    print("\nSemantic Details:")
    print(json.dumps(result.get('semantic_details', {}), indent=2))
