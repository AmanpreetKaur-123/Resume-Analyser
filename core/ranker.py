"""
Hirix Resume Screening System - Ranking & Results Module
Ranks and aggregates resume matching results
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass
from collections import defaultdict
import json
import logging

from core.config import (
    TOP_RESULTS_DEFAULT, MIN_SCORE_THRESHOLD,
    RELEVANCE_THRESHOLD_DEFAULT, RELEVANCE_LABELS,
    COARSE_FILTER_THRESHOLD, COARSE_FILTER_ENABLED, MIN_RESUME_WORDS
)
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobRequirements
from core.matcher import ResumeJDMatcher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RankedResume:
    """Represents a ranked resume with all match details and relevance classification"""
    file_path: str
    file_name: str
    category: str
    rank: int
    total_score: float
    relevance_percentage: float
    skills_score: float
    experience_score: float
    education_score: float
    semantic_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    ml_score: float = 0.0
    resume_features: Optional[ResumeFeatures] = None
    match_details: Optional[Dict[str, Any]] = None
    is_relevant: bool = False
    relevance_label: str = "Unknown"
    rejection_reasons: List[str] = None
    
    def __post_init__(self):
        if self.rejection_reasons is None:
            self.rejection_reasons = []
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'file_path': self.file_path,
            'file_name': self.file_name,
            'category': self.category,
            'rank': self.rank,
            'total_score': self.total_score,
            'relevance_percentage': self.relevance_percentage,
            'skills_score': self.skills_score,
            'experience_score': self.experience_score,
            'education_score': self.education_score,
            'semantic_score': self.semantic_score,
            'ml_score': self.ml_score,
            'matched_skills': self.matched_skills,
            'missing_skills': self.missing_skills,
            'is_relevant': self.is_relevant,
            'relevance_label': self.relevance_label,
            'rejection_reasons': self.rejection_reasons,
            'summary': self._generate_summary()
        }
    
    def _generate_summary(self) -> str:
        """Generate a human-readable summary"""
        if self.relevance_percentage >= 90:
            return f"Excellent match - {self.relevance_percentage}% relevant"
        elif self.relevance_percentage >= 70:
            return f"Strong match - {self.relevance_percentage}% relevant"
        elif self.relevance_percentage >= 50:
            return f"Good match - {self.relevance_percentage}% relevant"
        elif self.relevance_percentage >= 30:
            return f"Partial match - {self.relevance_percentage}% relevant"
        else:
            return f"Weak match - {self.relevance_percentage}% relevant"


class QuickRelevanceFilter:
    """
    Stage 1 — Coarse pre-filter on RAW TEXT before expensive feature extraction.
    Uses lightweight keyword overlap + semantic checks to skip obviously irrelevant resumes.
    """
    
    def __init__(self, threshold: float = 0.15, min_words: int = 80):
        self.threshold = threshold
        self.min_words = min_words
        
    def has_required_sections(self, resume_text: str) -> bool:
        """Quick regex scan for required sections before processing."""
        import re
        sections = ['skills', 'experience', 'education']
        return all(re.search(section, resume_text, re.IGNORECASE) for section in sections)
        
    def extract_years_experience(self, resume_text: str) -> float:
        """Extract years of experience using regex and filter obvious mismatches."""
        import re
        # Look for patterns like "5 years", "5+ years", "5 years of experience"
        pattern = r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience)?'
        matches = re.findall(pattern, resume_text, re.IGNORECASE)
        return max(map(int, matches)) if matches else 0.0
    
    def filter_resume(self, resume_text: str, job_requirements: Any) -> Dict[str, Any]:
        """
        Quick coarse relevance check on raw text.
        
        Returns:
            dict: {
                'coarse_score': float (0-1),
                'should_process': bool,
                'quick_reasons': list[str],
                'method': 'keyword_overlap'
            }
        """
        if not resume_text or not resume_text.strip():
            return {
                'coarse_score': 0.0,
                'should_process': False,
                'quick_reasons': ["Empty or unreadable resume"],
                'method': 'keyword_overlap'
            }
        
        resume_lower = resume_text.lower()
        words = resume_text.split()
        
        quick_reasons = []
        
        # 1. Word count check
        if len(words) < self.min_words:
            quick_reasons.append(f"Resume too short ({len(words)} words < {self.min_words} minimum)")
        
        # 2. Keyword overlap with JD
        jd_keywords = self._extract_keywords(job_requirements.raw_text)
        resume_keywords = set(words)
        
        if jd_keywords:
            overlap = len(jd_keywords & resume_keywords) / len(jd_keywords)
        else:
            overlap = 0.0
        
        # 3. Required skills presence
        required_skills = set(s.lower() for s in job_requirements.required_skills)
        matched_skills = sum(1 for skill in required_skills if skill in resume_lower)
        skills_coverage = matched_skills / len(required_skills) if required_skills else 0.5
        
        # 4. Check for required sections
        has_sections = self.has_required_sections(resume_text)
        if not has_sections:
            quick_reasons.append("Missing one or more required sections (Skills, Experience, Education)")
            
        # 5. Check for obvious experience mismatch
        extracted_years = self.extract_years_experience(resume_text)
        min_required_years = job_requirements.min_experience_years
        experience_mismatch = False
        if min_required_years > 0 and extracted_years < min_required_years:
            quick_reasons.append(f"Insufficient experience (Found {extracted_years} yrs, required {min_required_years} yrs)")
            experience_mismatch = True
        
        # 6. Combine into coarse score (weighted)
        # Overlap 40%, skills coverage 60%
        coarse_score = (overlap * 0.4) + (skills_coverage * 0.6)
        
        # Adjust for very short resumes
        if len(words) < self.min_words:
            coarse_score *= 0.3
            
        # Penalize if missing sections or experience mismatch
        if not has_sections:
            coarse_score *= 0.5
        if experience_mismatch:
            coarse_score *= 0.5
        
        if skills_coverage < 0.1 and required_skills:
            quick_reasons.append(f"None of {len(required_skills)} required skills found in resume")
        
        if overlap < 0.05:
            quick_reasons.append("Very low keyword overlap with job description")
        
        should_process = coarse_score >= self.threshold
        
        if not should_process and not quick_reasons:
            quick_reasons.append(f"Coarse score {coarse_score:.2f} below threshold {self.threshold:.2f}")
        
        return {
            'coarse_score': round(coarse_score, 4),
            'should_process': should_process,
            'quick_reasons': quick_reasons,
            'method': 'keyword_overlap',
            'keyword_overlap': round(overlap, 4),
            'skills_coverage': round(skills_coverage, 4),
            'word_count': len(words)
        }
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract meaningful keywords from text (lightweight, no NLP)"""
        import re
        # Remove punctuation, keep alphabetic words > 2 chars
        words = re.findall(r'[a-zA-Z]{3,}', text.lower())
        # Filter out common stop words
        stop = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one',
            'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old',
            'see', 'two', 'who', 'boy', 'did', 'she', 'use', 'her', 'way', 'many', 'oil', 'sit', 'set',
            'run', 'eat', 'far', 'sea', 'eye', 'ago', 'off', 'too', 'any', 'say', 'man', 'try', 'ask',
            'end', 'why', 'let', 'put', 'say', 'she', 'try', 'way', 'own', 'say', 'too', 'old', 'tell',
            'very', 'when', 'much', 'would', 'there', 'their', 'what', 'said', 'each', 'which', 'will',
            'about', 'could', 'other', 'after', 'first', 'never', 'these', 'think', 'where', 'being',
            'every', 'great', 'might', 'shall', 'still', 'those', 'while', 'this', 'that', 'with',
            'from', 'they', 'know', 'want', 'been', 'good', 'come', 'make', 'well', 'work', 'time',
            'year', 'look', 'more', 'find', 'here', 'back', 'only', 'than', 'over', 'also', 'into',
            'just', 'like', 'have', 'were', 'said', 'each', 'have', 'what', 'your', 'said', 'them'
        }
        return set(w for w in words if w not in stop)


class RelevanceClassifier:
    
    def __init__(self, threshold: float = RELEVANCE_THRESHOLD_DEFAULT):
        self.threshold = threshold
    
    def classify(self, ranked_resume: RankedResume) -> RankedResume:
        """
        Classify a single ranked resume and attach label + rejection reasons.
        """
        score = ranked_resume.total_score
        pct = ranked_resume.relevance_percentage
        
        # Determine label
        label = "Unknown"
        for key, (low, high, name) in RELEVANCE_LABELS.items():
            if low <= score <= high:
                label = name
                break
        
        ranked_resume.relevance_label = label
        ranked_resume.is_relevant = score >= self.threshold
        
        # Build rejection reasons for non-relevant resumes
        if not ranked_resume.is_relevant:
            reasons = []
            if ranked_resume.skills_score < 0.3:
                reasons.append(f"Low skills match ({ranked_resume.skills_score:.0%}) - missing key required skills")
            if ranked_resume.experience_score < 0.3:
                reasons.append(f"Insufficient experience ({ranked_resume.experience_score:.0%}) - does not meet years/level requirements")
            if ranked_resume.education_score < 0.3:
                reasons.append(f"Education mismatch ({ranked_resume.education_score:.0%}) - degree/field not aligned")
            if ranked_resume.semantic_score < 0.2:
                reasons.append(f"Low semantic similarity ({ranked_resume.semantic_score:.0%}) - overall content misaligned with JD")
            if not reasons:
                reasons.append(f"Overall score {pct:.1f}% is below the relevance threshold of {self.threshold:.0%}")
            
            ranked_resume.rejection_reasons = reasons
        
        return ranked_resume
    
    def classify_all(self, ranked_resumes: List[RankedResume]) -> List[RankedResume]:
        """Classify a list of ranked resumes."""
        return [self.classify(r) for r in ranked_resumes]


class ResumeRanker:
    """
    Ranks resumes based on match scores and provides analytics
    """
    
    def __init__(self, top_n: int = TOP_RESULTS_DEFAULT, 
                 min_score: float = MIN_SCORE_THRESHOLD,
                 relevance_threshold: float = RELEVANCE_THRESHOLD_DEFAULT):
        self.top_n = top_n
        self.min_score = min_score
        self.relevance_threshold = relevance_threshold
        self.classifier = RelevanceClassifier(threshold=relevance_threshold)
        self.results = []
        self.relevant_results = []
        self.non_relevant_results = []
        self.analytics = {}
    
    def rank_resumes(self, match_results: Dict[str, Dict[str, Any]], 
                     resume_features: Dict[str, ResumeFeatures]) -> List[RankedResume]:
        """
        Rank resumes based on match results
        
        Args:
            match_results: Dict of {file_path: match_result_dict}
            resume_features: Dict of {file_path: ResumeFeatures}
            
        Returns:
            List of RankedResume sorted by score
        """
        ranked_list = []
        
        for file_path, match_result in match_results.items():
            # Process ALL resumes — classification happens after full ranking
            features = resume_features.get(file_path)
            file_name = file_path.split('/')[-1].split('\\')[-1]
            category = features.category if features else "Unknown"
            
            ranked = RankedResume(
                file_path=file_path,
                file_name=file_name,
                category=category,
                rank=0,  # Will be set after sorting
                total_score=match_result['total_score'],
                relevance_percentage=match_result['relevance_percentage'],
                skills_score=match_result['skills_score'],
                experience_score=match_result['experience_score'],
                education_score=match_result['education_score'],
                semantic_score=match_result['semantic_score'],
                ml_score=match_result.get('ml_score', 0.0),
                matched_skills=match_result['matched_skills'],
                missing_skills=match_result['missing_skills'],
                resume_features=features,
                match_details=match_result
            )
            ranked_list.append(ranked)
        
        # Sort by total score (descending)
        ranked_list.sort(key=lambda x: x.total_score, reverse=True)
        
        # Assign ranks
        for i, resume in enumerate(ranked_list):
            resume.rank = i + 1
        
        # Classify all ranked resumes into relevant / non-relevant
        classified = self.classifier.classify_all(ranked_list)
        self.relevant_results = [r for r in classified if r.is_relevant]
        self.non_relevant_results = [r for r in classified if not r.is_relevant]
        
        # Return top N for display (all resumes still classified above)
        self.results = classified[:self.top_n]
        
        # Calculate analytics
        self._calculate_analytics()
        
        logger.info(
            f"Classification complete: {len(self.relevant_results)} relevant, "
            f"{len(self.non_relevant_results)} non-relevant (threshold={self.relevance_threshold:.0%})"
        )
        
        return self.results
    
    def _calculate_analytics(self):
        """Calculate overall analytics for the ranking results"""
        if not self.results:
            self.analytics = {}
            return
        
        scores = [r.total_score for r in self.results]
        
        # Relevance analytics
        all_classified = self.relevant_results + self.non_relevant_results
        relevance_dist = self._calculate_relevance_distribution(all_classified)
        
        self.analytics = {
            'total_candidates': len(self.results),
            'average_score': round(np.mean(scores), 4),
            'median_score': round(np.median(scores), 4),
            'score_std': round(np.std(scores), 4),
            'highest_score': round(max(scores), 4),
            'lowest_score': round(min(scores), 4),
            'score_distribution': self._calculate_score_distribution(scores),
            'top_skills': self._get_top_skills(),
            'category_distribution': self._get_category_distribution(),
            'experience_distribution': self._get_experience_distribution(),
            'relevance_threshold': self.relevance_threshold,
            'relevant_count': len(self.relevant_results),
            'non_relevant_count': len(self.non_relevant_results),
            'relevance_percentage': round(
                len(self.relevant_results) / max(len(all_classified), 1) * 100, 1
            ),
            'relevance_distribution': relevance_dist
        }
    
    def _calculate_score_distribution(self, scores: List[float]) -> Dict[str, int]:
        """Calculate score distribution across ranges"""
        distribution = {
            'Excellent (90-100%)': 0,
            'Strong (70-89%)': 0,
            'Good (50-69%)': 0,
            'Partial (30-49%)': 0,
            'Weak (0-29%)': 0
        }
        
        for score in scores:
            pct = score * 100
            if pct >= 90:
                distribution['Excellent (90-100%)'] += 1
            elif pct >= 70:
                distribution['Strong (70-89%)'] += 1
            elif pct >= 50:
                distribution['Good (50-69%)'] += 1
            elif pct >= 30:
                distribution['Partial (30-49%)'] += 1
            else:
                distribution['Weak (0-29%)'] += 1
        
        return distribution
    
    def _get_top_skills(self, top_n: int = 20) -> List[Dict[str, Any]]:
        """Get most common matched skills"""
        skill_counts = defaultdict(int)
        for result in self.results:
            for skill in result.matched_skills:
                skill_counts[skill] += 1
        
        sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)
        return [{'skill': skill, 'count': count, 'percentage': round(count/len(self.results)*100, 1)} 
                for skill, count in sorted_skills[:top_n]]
    
    def _get_category_distribution(self) -> Dict[str, int]:
        """Get distribution of resume categories"""
        categories = defaultdict(int)
        for result in self.results:
            categories[result.category] += 1
        return dict(sorted(categories.items(), key=lambda x: x[1], reverse=True))
    
    def _get_experience_distribution(self) -> Dict[str, int]:
        """Get experience level distribution"""
        levels = defaultdict(int)
        for result in self.results:
            if result.resume_features:
                levels[result.resume_features.experience_level] += 1
        return dict(levels)
    
    def _calculate_relevance_distribution(self, all_classified: List[RankedResume]) -> Dict[str, int]:
        """Calculate distribution of relevance labels"""
        distribution = defaultdict(int)
        for r in all_classified:
            distribution[r.relevance_label] += 1
        return dict(distribution)
    
    def get_relevant_results(self) -> List[RankedResume]:
        """Get resumes classified as relevant"""
        return self.relevant_results
    
    def get_non_relevant_results(self) -> List[RankedResume]:
        """Get resumes classified as not relevant, with rejection reasons"""
        return self.non_relevant_results
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Get results as pandas DataFrame"""
        if not self.results:
            return pd.DataFrame()
        
        data = []
        for result in self.results:
            data.append({
                'Rank': result.rank,
                'File Name': result.file_name,
                'Category': result.category,
                'Total Score': result.total_score,
                'Relevance %': result.relevance_percentage,
                'Relevance Label': result.relevance_label,
                'Is Relevant': result.is_relevant,
                'Skills Score': result.skills_score,
                'Experience Score': result.experience_score,
                'Education Score': result.education_score,
                'Semantic Score': result.semantic_score,
                'ML Score': result.ml_score,
                'Matched Skills': ', '.join(result.matched_skills[:10]),
                'Missing Skills': ', '.join(result.missing_skills[:10]),
                'Rejection Reasons': '; '.join(result.rejection_reasons) if result.rejection_reasons else '',
                'Summary': result._generate_summary()
            })
        
        return pd.DataFrame(data)
    
    def get_relevant_dataframe(self) -> pd.DataFrame:
        """Get relevant resumes as DataFrame"""
        if not self.relevant_results:
            return pd.DataFrame()
        data = []
        for r in self.relevant_results:
            data.append({
                'Rank': r.rank,
                'File Name': r.file_name,
                'Category': r.category,
                'Relevance %': r.relevance_percentage,
                'Relevance Label': r.relevance_label,
                'Skills Score': r.skills_score,
                'Experience Score': r.experience_score,
                'Education Score': r.education_score,
                'Matched Skills': ', '.join(r.matched_skills[:10]),
                'Missing Skills': ', '.join(r.missing_skills[:10])
            })
        return pd.DataFrame(data)
    
    def get_non_relevant_dataframe(self) -> pd.DataFrame:
        """Get non-relevant resumes as DataFrame with rejection reasons"""
        if not self.non_relevant_results:
            return pd.DataFrame()
        data = []
        for r in self.non_relevant_results:
            data.append({
                'Rank': r.rank,
                'File Name': r.file_name,
                'Category': r.category,
                'Relevance %': r.relevance_percentage,
                'Relevance Label': r.relevance_label,
                'Skills Score': r.skills_score,
                'Experience Score': r.experience_score,
                'Education Score': r.education_score,
                'Rejection Reasons': '; '.join(r.rejection_reasons),
                'Matched Skills': ', '.join(r.matched_skills[:10]),
                'Missing Skills': ', '.join(r.missing_skills[:10])
            })
        return pd.DataFrame(data)
    
    def get_analytics(self) -> Dict[str, Any]:
        """Get analytics dictionary"""
        return self.analytics
    
    def export_results(self, output_path: str, format: str = 'csv'):
        """
        Export results to file
        
        Args:
            output_path: Path to save results
            format: 'csv', 'json', or 'excel'
        """
        df = self.get_results_dataframe()
        
        if format.lower() == 'csv':
            df.to_csv(output_path, index=False)
        elif format.lower() == 'excel':
            df.to_excel(output_path, index=False, engine='openpyxl')
        elif format.lower() == 'json':
            results = [r.to_dict() for r in self.results]
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Results exported to {output_path}")
    
    def export_classified_results(self, output_dir: str, format: str = 'csv'):
        """
        Export relevant and non-relevant results to separate files
        
        Args:
            output_dir: Directory to save files
            format: 'csv', 'json', or 'excel'
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Export relevant
        rel_df = self.get_relevant_dataframe()
        if not rel_df.empty:
            rel_path = os.path.join(output_dir, f"relevant_resumes.{format}")
            if format.lower() == 'csv':
                rel_df.to_csv(rel_path, index=False)
            elif format.lower() == 'excel':
                rel_path = os.path.join(output_dir, "relevant_resumes.xlsx")
                rel_df.to_excel(rel_path, index=False, engine='openpyxl')
            elif format.lower() == 'json':
                with open(rel_path.replace(f'.{format}', '.json'), 'w') as f:
                    json.dump([r.to_dict() for r in self.relevant_results], f, indent=2)
        
        # Export non-relevant
        non_rel_df = self.get_non_relevant_dataframe()
        if not non_rel_df.empty:
            non_rel_path = os.path.join(output_dir, f"non_relevant_resumes.{format}")
            if format.lower() == 'csv':
                non_rel_df.to_csv(non_rel_path, index=False)
            elif format.lower() == 'excel':
                non_rel_path = os.path.join(output_dir, "non_relevant_resumes.xlsx")
                non_rel_df.to_excel(non_rel_path, index=False, engine='openpyxl')
            elif format.lower() == 'json':
                with open(non_rel_path.replace(f'.{format}', '.json'), 'w') as f:
                    json.dump([r.to_dict() for r in self.non_relevant_results], f, indent=2)
        
        # Export combined
        all_path = os.path.join(output_dir, f"all_resumes.{format}")
        self.export_results(all_path, format)
        
        logger.info(f"Classified results exported to {output_dir}")
    
    def get_top_candidates(self, n: int = 10) -> List[RankedResume]:
        """Get top N candidates"""
        return self.results[:n]
    
    def filter_by_score(self, min_score: float = 0.0, max_score: float = 1.0) -> List[RankedResume]:
        """Filter results by score range"""
        return [r for r in self.results if min_score <= r.total_score <= max_score]
    
    def filter_by_category(self, category: str) -> List[RankedResume]:
        """Filter results by category"""
        return [r for r in self.results if r.category.lower() == category.lower()]
    
    def get_skill_gap_analysis(self) -> Dict[str, Any]:
        """
        Analyze skill gaps across all candidates
        Returns most common missing skills
        """
        missing_skill_counts = defaultdict(int)
        for result in self.results:
            for skill in result.missing_skills:
                missing_skill_counts[skill] += 1
        
        sorted_missing = sorted(missing_skill_counts.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'total_missing_mentions': sum(missing_skill_counts.values()),
            'unique_missing_skills': len(missing_skill_counts),
            'top_missing_skills': [
                {'skill': skill, 'count': count, 'percentage': round(count/len(self.results)*100, 1)}
                for skill, count in sorted_missing[:20]
            ]
        }


# Test function
if __name__ == "__main__":
    ranker = ResumeRanker(top_n=50)
    
    # Create mock results
    mock_results = {}
    mock_features = {}
    
    for i in range(10):
        path = f"resume_{i}.pdf"
        mock_results[path] = {
            'total_score': 0.95 - (i * 0.05),
            'relevance_percentage': (0.95 - (i * 0.05)) * 100,
            'skills_score': 0.9,
            'experience_score': 0.8,
            'education_score': 0.7,
            'semantic_score': 0.6,
            'matched_skills': ['python', 'aws'],
            'missing_skills': ['kubernetes']
        }
        
        features = ResumeFeatures()
        features.category = "Data Science" if i % 2 == 0 else "Software Engineer"
        mock_features[path] = features
    
    ranked = ranker.rank_resumes(mock_results, mock_features)
    
    print("Top 5 Results:")
    for r in ranked[:5]:
        print(f"  #{r.rank}: {r.file_name} - Score: {r.total_score:.3f} - {r._generate_summary()}")
    
    print("\nAnalytics:")
    print(json.dumps(ranker.get_analytics(), indent=2))
