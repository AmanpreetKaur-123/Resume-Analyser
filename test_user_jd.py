"""
End-to-end test with user's actual Web Designer JD and simulated resume data
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from core.matcher import ResumeJDMatcher
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobDescriptionProcessor

jd_text = """Job Title: Web Designer with SQL / Database Knowledge
Location: Remote / On-site
Experience: 0–3 Years

Job Summary
We are looking for a creative and detail-oriented Web Designer who also has a basic understanding of SQL and databases.

Key Responsibilities
* Design responsive and visually appealing web pages using HTML, CSS, and JavaScript
* Create UI/UX layouts, wireframes, and prototypes
* Integrate frontend designs with backend systems and databases
* Write and optimize SQL queries for data retrieval and storage
* Work with developers to connect APIs and databases to web interfaces
* Ensure website performance, speed, and scalability
* Maintain and update existing websites
* Handle cross-browser compatibility and mobile responsiveness

Required Skills
* Strong knowledge of HTML, CSS, JavaScript
* Basic to intermediate knowledge of SQL (MySQL / PostgreSQL)
* Understanding of database concepts (tables, joins, queries)
* Familiarity with responsive design frameworks (Bootstrap, Tailwind, etc.)
* Basic knowledge of APIs and backend integration
* Good understanding of UI/UX principles

Preferred Skills (Good to Have)
* Experience with frontend frameworks (React / Angular / Vue)
* Knowledge of version control tools (Git)
* Familiarity with backend technologies (Node.js / Python / PHP)
* Experience with tools like Figma / Adobe XD

Education
* Bachelor's degree in Computer Science, IT, or related field (or equivalent experience)
"""

# Process JD
jd_processor = JobDescriptionProcessor()
job = jd_processor.process(jd_text, title="Web Designer with SQL / Database Knowledge")

print("=== JD Extraction ===")
print(f"Required Skills: {job.required_skills}")
print(f"Preferred Skills: {job.preferred_skills}")
print(f"Min Experience: {job.min_experience_years}, Max: {job.max_experience_years}")
print(f"Experience Level: {job.experience_level}")
print(f"Required Degree: {job.required_degree}")

# Simulate Resume 1 (has bootstrap, missing react)
resume1 = ResumeFeatures()
resume1.raw_text = "B.Tech in Computer Science. Skills: HTML, CSS, JavaScript, Python, Bootstrap. Projects: Web design project with database."
resume1.all_skills = ["html", "css", "javascript", "python", "bootstrap"]
resume1.total_experience_years = 0
resume1.experience_level = "entry"
resume1.degrees = ["Bachelor of Technology"]
resume1.fields_of_study = ["computer science"]
resume1.job_titles = []

# Simulate Resume 2 (has react, missing bootstrap)
resume2 = ResumeFeatures()
resume2.raw_text = "B.Tech in Information Technology. Skills: HTML, CSS, JavaScript, JS, Python, React. Projects: Frontend app with API."
resume2.all_skills = ["html", "css", "javascript", "js", "python", "react"]
resume2.total_experience_years = 0
resume2.experience_level = "entry"
resume2.degrees = ["B.Tech in Information Technology"]
resume2.fields_of_study = ["information technology"]
resume2.job_titles = []

matcher = ResumeJDMatcher(use_semantic=True, use_ensemble_ml=False)

r1 = matcher.calculate_match(resume1, job)
r2 = matcher.calculate_match(resume2, job)

print("\n=== Resume 1 Results ===")
print(f"Skills: {r1['skills_score']:.1%} | Exp: {r1['experience_score']:.1%} | Edu: {r1['education_score']:.1%} | Semantic: {r1['semantic_score']:.1%}")
print(f"Total: {r1['relevance_percentage']}%")
print(f"Matched: {r1['matched_skills']}")
print(f"Missing: {r1['missing_skills']}")

print("\n=== Resume 2 Results ===")
print(f"Skills: {r2['skills_score']:.1%} | Exp: {r2['experience_score']:.1%} | Edu: {r2['education_score']:.1%} | Semantic: {r2['semantic_score']:.1%}")
print(f"Total: {r2['relevance_percentage']}%")
print(f"Matched: {r2['matched_skills']}")
print(f"Missing: {r2['missing_skills']}")

print(f"\nResume 1 Total: {r1['relevance_percentage']}%, Resume 2 Total: {r2['relevance_percentage']}%")

# Analysis
print("\n=== Analysis ===")
if r2['skills_score'] > r1['skills_score']:
    print("Resume 2 has higher skills score (React bonus correctly applied)")
else:
    print(f"Resume 1 skills: {r1['skills_score']:.1%}, Resume 2 skills: {r2['skills_score']:.1%}")

if r1['education_score'] >= 0.9 and r2['education_score'] >= 0.9:
    print("Education correctly detected for both resumes (B.Tech = Bachelor's)")

if r1['experience_score'] >= 0.8 and r2['experience_score'] >= 0.8:
    print("Experience score reasonable for freshers in entry-level role")

if r1['semantic_score'] > 0 and r2['semantic_score'] > 0:
    print(f"Semantic similarity working: R1={r1['semantic_score']:.3f}, R2={r2['semantic_score']:.3f}")

print("\n=== Full Details ===")
print(f"R1 Matched ({len(r1['matched_skills'])}): {r1['matched_skills']}")
print(f"R1 Missing ({len(r1['missing_skills'])}): {r1['missing_skills']}")
print(f"R2 Matched ({len(r2['matched_skills'])}): {r2['matched_skills']}")
print(f"R2 Missing ({len(r2['missing_skills'])}): {r2['missing_skills']}")
