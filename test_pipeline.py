"""
Hirix Pipeline Test - Quick end-to-end validation
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from core.matcher import ResumeJDMatcher
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobRequirements

# Test data
resume = ResumeFeatures()
resume.raw_text = 'Python developer with machine learning and AWS experience'
resume.all_skills = ['python', 'machine learning', 'aws', 'tensorflow']
resume.total_experience_years = 5
resume.experience_level = 'mid'
resume.degrees = ['bachelors']
resume.fields_of_study = ['computer science']
resume.job_titles = ['software engineer']

job = JobRequirements()
job.raw_text = 'Looking for Python ML engineer with AWS'
job.required_skills = ['python', 'machine learning', 'aws']
job.preferred_skills = ['tensorflow']
job.min_experience_years = 3
job.max_experience_years = 8
job.experience_level = 'mid'
job.required_degree = 'bachelors'
job.title = 'ML Engineer'
job.responsibilities = ['Build ML models', 'Deploy to cloud']

print("Testing Rule-based + Semantic Scoring...")
matcher = ResumeJDMatcher(use_semantic=True, use_ensemble_ml=False)
result = matcher.calculate_match(resume, job)

print("=== Test Result ===")
print(f"Total Score: {result['total_score']}")
print(f"Skills Score: {result['skills_score']}")
print(f"Experience Score: {result['experience_score']}")
print(f"Education Score: {result['education_score']}")
print(f"Semantic Score: {result['semantic_score']}")
print(f"Relevance: {result['relevance_percentage']}%")
print(f"Matched Skills: {result['matched_skills']}")
print(f"Missing Skills: {result['missing_skills']}")

# Test semantic details
if 'semantic_details' in result and 'details' in result['semantic_details']:
    sem = result['semantic_details']['details']
    print(f"\nSemantic Similarity Details:")
    for k, v in sem.items():
        print(f"  {k}: {v:.4f}")

print("\nTest PASSED!")
