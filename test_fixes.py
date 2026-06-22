"""
Test script to verify fixes for reported issues:
1. Semantic similarity not returning 0
2. Education degree detection (B.Tech, Bachelor)
3. Preferred missing skills tracking
4. Entry-level experience scoring for freshers
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from core.matcher import ResumeJDMatcher
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobRequirements
from core.ensemble_models import SemanticSimilarityCalculator

print("=" * 60)
print("TEST 1: Semantic Similarity")
print("=" * 60)
calc = SemanticSimilarityCalculator(use_bert=False)
resume_text = "Web designer with HTML CSS JavaScript skills. B.Tech in Computer Science. Projects in Bootstrap and SQL."
job_text = "Looking for Web Designer with SQL Database Knowledge. HTML CSS JavaScript required. Bootstrap preferred. React good to have."
result = calc.calculate_similarity(resume_text, job_text)
print(f"Combined:     {result['combined']:.4f}")
print(f"TF-IDF:     {result['tfidf_cosine']:.4f}")
print(f"Jaccard:    {result['jaccard']:.4f}")
print(f"Word Overlap:{result['word_overlap']:.4f}")
print(f"N-gram:     {result['ngram']:.4f}")
assert result['combined'] > 0, "Semantic similarity should not be 0!"
print("PASSED: Semantic similarity is working")

print("\n" + "=" * 60)
print("TEST 2: Degree Detection")
print("=" * 60)
matcher = ResumeJDMatcher(use_semantic=False, use_ensemble_ml=False)
resume = ResumeFeatures()
resume.raw_text = "B.Tech in Computer Science from XYZ University"
resume.all_skills = ["html", "css", "javascript", "sql"]
resume.total_experience_years = 0
resume.experience_level = "entry"
resume.degrees = ["B.Tech in Computer Science"]  # As feature extractor would produce
resume.fields_of_study = ["computer science"]
resume.job_titles = []

job = JobRequirements()
job.raw_text = "Web Designer with SQL. 0-3 Years. Bachelor's degree in CS, IT, or related field. HTML CSS JavaScript required. Bootstrap preferred. React good to have."
job.required_skills = ["html", "css", "javascript", "sql"]
job.preferred_skills = ["bootstrap", "react", "git", "figma"]
job.min_experience_years = 0
job.max_experience_years = 3
job.experience_level = "entry"
job.required_degree = "bachelors"
job.title = "Web Designer"
job.responsibilities = ["Design web pages", "Work with databases"]

result = matcher.calculate_match(resume, job)
print(f"Education Score: {result['education_score']:.4f}")
assert result['education_score'] >= 0.9, f"Education should be ~100% for matching B.Tech vs Bachelor's! Got {result['education_score']}"
print("PASSED: Degree detection recognizes B.Tech")

print("\n" + "=" * 60)
print("TEST 3: Preferred Missing Skills")
print("=" * 60)
print(f"Matched Skills: {result['matched_skills']}")
print(f"Missing Skills: {result['missing_skills']}")
assert "react" in result['missing_skills'], "React (preferred) should appear in missing skills for resume without it"
print("PASSED: Preferred missing skills are tracked")

print("\n" + "=" * 60)
print("TEST 4: Entry-Level Experience Scoring")
print("=" * 60)
print(f"Experience Score: {result['experience_score']:.4f}")
print(f"Details: {result['experience_details']}")
assert result['experience_score'] >= 0.8, f"Fresher with 0 years should score well for 0-3 year entry-level role! Got {result['experience_score']}"
print("PASSED: Entry-level experience scoring is reasonable")

print("\n" + "=" * 60)
print("TEST 5: Overall Score Reasonableness")
print("=" * 60)
print(f"Skills Score:     {result['skills_score']:.4f}")
print(f"Experience Score: {result['experience_score']:.4f}")
print(f"Education Score:  {result['education_score']:.4f}")
print(f"Semantic Score:   {result['semantic_score']:.4f}")
print(f"Total Score:      {result['total_score']:.4f}")
print(f"Relevance:        {result['relevance_percentage']}%")
print("=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)
