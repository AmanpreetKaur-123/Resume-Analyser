import sys
sys.path.insert(0, '.')
from core.matcher import ResumeJDMatcher
from core.feature_extractor import ResumeFeatures
from core.jd_processor import JobDescriptionProcessor

jd_text = '''Job Title: Web Designer with SQL / Database Knowledge
Experience: 0-3 Years
Required Skills: HTML, CSS, JavaScript, SQL, MySQL, PostgreSQL, Database, Bootstrap
Preferred Skills: React, Angular, Vue, Git, Node.js, Python, PHP, Figma, Adobe XD
Education: Bachelor's degree in Computer Science, IT, or related field'''

jd = JobDescriptionProcessor().process(jd_text, title='Web Designer')
matcher = ResumeJDMatcher(use_semantic=False, use_ensemble_ml=False)

r1 = ResumeFeatures()
r1.raw_text='test'
r1.all_skills=['html','css','javascript','python','bootstrap']
r1.total_experience_years=0
r1.experience_level='entry'
r1.degrees=['B.Tech']
r1.fields_of_study=['computer science']
r1.job_titles=[]

r2 = ResumeFeatures()
r2.raw_text='test'
r2.all_skills=['html','css','javascript','js','python','react']
r2.total_experience_years=0
r2.experience_level='entry'
r2.degrees=['B.Tech']
r2.fields_of_study=['information technology']
r2.job_titles=[]

res1 = matcher.calculate_match(r1, jd)
res2 = matcher.calculate_match(r2, jd)

print("Resume 1 (Bootstrap, no React):")
print("  skills=" + str(round(res1['skills_score'],3)) + " exp=" + str(round(res1['experience_score'],3)) + " edu=" + str(round(res1['education_score'],3)) + " total=" + str(res1['relevance_percentage']) + "%")
print("  matched=" + str(len(res1['matched_skills'])) + " missing=" + str(len(res1['missing_skills'])))

print("Resume 2 (React, no Bootstrap):")
print("  skills=" + str(round(res2['skills_score'],3)) + " exp=" + str(round(res2['experience_score'],3)) + " edu=" + str(round(res2['education_score'],3)) + " total=" + str(res2['relevance_percentage']) + "%")
print("  matched=" + str(len(res2['matched_skills'])) + " missing=" + str(len(res2['missing_skills'])))

if res2['skills_score'] > res1['skills_score']:
    print("\nGOOD: Resume 2 scores higher on skills (more total matched)")
else:
    print("\nNOTE: Resume 1 still higher. Adjust weights further if needed.")
