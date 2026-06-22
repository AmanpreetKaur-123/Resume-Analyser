"""
Hirix Resume Screening System - Job Description Processing Module
Extracts structured requirements from job descriptions
"""

import re
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
import logging

from core.config import EXPERIENCE_LEVELS
from core.preprocessor import expand_short_forms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class JobRequirements:
    """Structured job requirements extracted from JD"""
    raw_text: str = ""
    title: str = ""
    company: str = ""
    
    # Requirements
    required_skills: List[str] = None
    preferred_skills: List[str] = None
    all_skills: List[str] = None
    
    # Experience
    min_experience_years: float = 0.0
    max_experience_years: float = 50.0
    experience_level: str = "any"
    
    # Education
    required_degree: str = ""
    preferred_degrees: List[str] = None
    fields_of_study: List[str] = None
    
    # Other
    responsibilities: List[str] = None
    location: str = ""
    remote_allowed: bool = False
    salary_range: Dict[str, float] = None
    job_type: str = ""
    
    def __post_init__(self):
        if self.required_skills is None:
            self.required_skills = []
        if self.preferred_skills is None:
            self.preferred_skills = []
        if self.all_skills is None:
            self.all_skills = []
        if self.preferred_degrees is None:
            self.preferred_degrees = []
        if self.fields_of_study is None:
            self.fields_of_study = []
        if self.responsibilities is None:
            self.responsibilities = []
        if self.salary_range is None:
            self.salary_range = {"min": 0.0, "max": 0.0, "currency": "USD"}
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class JobDescriptionProcessor:
    """
    Processes job descriptions and extracts structured requirements
    """
    
    def __init__(self):
        # Same skills dictionaries as feature extractor
        self.tech_skills = self._load_tech_skills()
        self.soft_skills = self._load_soft_skills()
        self.degree_patterns = self._load_degree_patterns()
        self.experience_patterns = self._load_experience_patterns()
    
    def _load_tech_skills(self) -> Set[str]:
        """Load technical skills dictionary"""
        return {
            "python", "java", "javascript", "js", "typescript", "c++", "c#", "c",
            "r", "sql", "scala", "go", "golang", "rust", "kotlin", "swift",
            "php", "ruby", "perl", "matlab", "sas", "vba", "dart", "julia",
            "html", "css", "sass", "less", "react", "angular", "vue", "node.js",
            "nodejs", "express", "django", "flask", "spring", "bootstrap",
            "jquery", "ajax", "rest api", "graphql", "soap", "json", "xml",
            "mysql", "postgresql", "mongodb", "sqlite", "redis", "cassandra",
            "dynamodb", "neo4j", "elasticsearch", "oracle", "mssql", "firebase",
            "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
            "jenkins", "git", "github", "gitlab", "terraform", "ansible",
            "ci/cd", "microservices", "serverless", "lambda", "ec2", "s3",
            "machine learning", "deep learning", "tensorflow", "pytorch", "keras",
            "scikit-learn", "pandas", "numpy", "scipy", "matplotlib", "seaborn",
            "plotly", "opencv", "nltk", "spacy", "hugging face", "transformers",
            "nlp", "computer vision", "reinforcement learning", "xgboost",
            "lightgbm", "catboost", "statsmodels", "jupyter", "tableau", "power bi",
            "hadoop", "spark", "kafka", "airflow", "dbt", "etl", "data pipeline",
            "data warehouse", "data lake", "streaming", "batch processing",
            "android", "ios", "react native", "flutter", "xamarin", "cordova",
            "selenium", "pytest", "junit", "cypress", "jest", "mocha", "cucumber",
            "unit testing", "integration testing", "automation testing",
            "linux", "unix", "bash", "shell scripting", "powershell", "vim",
            "intellij", "vscode", "pycharm", "eclipse", "postman", "jira",
            "confluence", "slack", "trello", "figma", "sketch", "adobe xd",
            "photoshop", "illustrator", "premiere", "after effects",
            "excel", "powerpoint", "word", "outlook", "sap", "salesforce",
            "crm", "erp", "quickbooks", "looker", "qlikview", "ssis", "ssrs",
            "api", "database", "cloud", "agile", "scrum", "devops", "data science",
            "artificial intelligence", "ai", "ml", "big data", "data analytics",
            "business intelligence", "web services", "saas", "paas", "iaas",
            "object oriented programming", "oop"
        }
    
    def _load_soft_skills(self) -> Set[str]:
        """Load soft skills dictionary"""
        return {
            "communication", "leadership", "teamwork", "collaboration", 
            "problem solving", "critical thinking", "time management", 
            "project management", "agile", "scrum", "adaptability", 
            "creativity", "analytical", "attention to detail", "multitasking",
            "negotiation", "presentation", "mentoring", "conflict resolution",
            "decision making", "strategic thinking", "interpersonal skills",
            "customer service", "stakeholder management", "cross-functional"
        }
    
    def _load_degree_patterns(self) -> List[str]:
        """Load degree requirement patterns"""
        return [
            r"(?:bachelor'?s?|b\.?s\.?|b\.?a\.?|b\.?e\.?|b\.?tech|undergraduate)\s+(?:degree|in)?",
            r"(?:master'?s?|m\.?s\.?|m\.?a\.?|m\.?b\.?a\.?|graduate)\s+(?:degree|in)?",
            r"(?:ph\.?d\.?|doctorate|doctoral)\s+(?:degree|in)?",
            r"(?:associate'?s?|a\.?a\.?|diploma)\s+(?:degree|in)?"
        ]
    
    def _load_experience_patterns(self) -> List[str]:
        """Load experience requirement patterns - supports hyphens, en-dash, em-dash"""
        return [
            r"(\d+)\+?\s*(?:to|[-–—])\s*(\d+)\+?\s*years?",  # 0-3 years, 0–3 years
            r"(\d+)\+?\s*years?\s+(?:of\s+)?(?:experience|exp)",
            r"minimum\s+(?:of\s+)?(\d+)\+?\s*years?",
            r"at\s+least\s+(\d+)\+?\s*years?",
            r"(\d+)\+?\s*years?\s+(?:in\s+|of\s+)?(?:software|industry|professional|work|related)",
        ]
    
    def process(self, job_text: str, title: str = "", company: str = "") -> JobRequirements:
        """
        Process a job description and extract structured requirements
        
        Args:
            job_text: Raw job description text
            title: Job title (optional)
            company: Company name (optional)
            
        Returns:
            JobRequirements: Structured job requirements
        """
        # Expand short forms to ensure uniformity before processing
        processed_text = expand_short_forms(job_text)
        
        requirements = JobRequirements(
            raw_text=processed_text,
            title=title,
            company=company
        )
        
        # Extract sections
        sections = self._extract_sections(processed_text)
        
        # Extract requirements
        requirements.required_skills = self._extract_required_skills(processed_text)
        requirements.preferred_skills = self._extract_preferred_skills(processed_text)
        requirements.all_skills = list(set(
            requirements.required_skills + requirements.preferred_skills
        ))
        
        # Extract experience requirements
        min_years, max_years = self._extract_experience_requirements(processed_text)
        requirements.min_experience_years = min_years
        requirements.max_experience_years = max_years
        requirements.experience_level = self._determine_experience_level(min_years, max_years)
        
        # Extract education requirements
        requirements.required_degree = self._extract_required_degree(processed_text)
        requirements.preferred_degrees = self._extract_preferred_degrees(processed_text)
        requirements.fields_of_study = self._extract_fields_of_study(processed_text)
        
        # Extract other info
        requirements.responsibilities = self._extract_responsibilities(sections)
        requirements.location = self._extract_location(processed_text)
        requirements.remote_allowed = self._check_remote_allowed(processed_text)
        requirements.salary_range = self._extract_salary(processed_text)
        requirements.job_type = self._extract_job_type(processed_text)
        
        return requirements
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """Extract different sections from JD"""
        sections = {}
        section_patterns = {
            "requirements": r"(?:requirements|qualifications|what you need|must have).*?(?=\n\n|\Z)",
            "responsibilities": r"(?:responsibilities|what you.ll do|duties|role).*?(?=\n\n|\Z)",
            "preferred": r"(?:preferred|nice to have|bonus|plus).*?(?=\n\n|\Z)",
            "benefits": r"(?:benefits|perks|we offer).*?(?=\n\n|\Z)"
        }
        
        text_lower = text.lower()
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text_lower, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section_name] = match.group(0)
        
        return sections
    
    def _extract_required_skills(self, text: str) -> List[str]:
        """Extract required skills from JD"""
        text_lower = text.lower()
        required = []
        
        # Look in requirements section first
        req_section = re.search(
            r"(?:requirements|qualifications|must have|required).*?(?:preferred|nice to have|benefits|$)",
            text_lower, 
            re.DOTALL
        )
        
        search_text = req_section.group(0) if req_section else text_lower
        
        for skill in self.tech_skills:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, search_text):
                required.append(skill)
        
        for skill in self.soft_skills:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, search_text):
                required.append(skill)
                
        # 2. Dynamic extraction from "Skills" or "Required Skills" sections
        pattern = r'(?:^|\n)(?:required\s+)?skills?[:\s]*(?:\n)+(.*?)(?=\n[A-Z][a-zA-Z\s&/,]+(?:\n|:)|$)'
        matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL)
        for m in matches:
            content = m.group(1)
            # Skip if this is actually the preferred skills section
            if re.search(r'preferred|nice to have', m.group(0), re.IGNORECASE) and not re.search(r'required', m.group(0), re.IGNORECASE):
                continue
                
            items = re.split(r'[,\n•\-\*|;]', content)
            for item in items:
                cleaned = item.strip(' \t\n\r.')
                if 2 <= len(cleaned) <= 40 and len(cleaned.split()) <= 5:
                    if cleaned.lower() not in required:
                        required.append(cleaned.lower())
        
        return sorted(list(set(required)))
    
    def _extract_preferred_skills(self, text: str) -> List[str]:
        """Extract preferred/nice-to-have skills"""
        text_lower = text.lower()
        preferred = []
        
        # Look in preferred section
        pref_section = re.search(
            r"(?:preferred|nice to have|bonus|plus).*?(?:benefits|apply|$)",
            text_lower,
            re.DOTALL
        )
        
        if pref_section:
            search_text = pref_section.group(0)
            for skill in self.tech_skills:
                pattern = r'\b' + re.escape(skill) + r'\b'
                if re.search(pattern, search_text):
                    preferred.append(skill)
                    
        # 2. Dynamic extraction from "Preferred Skills" sections
        pattern = r'(?:^|\n)(?:preferred\s+|nice\s+to\s+have\s+)skills?[:\s]*(?:\n)+(.*?)(?=\n[A-Z][a-zA-Z\s&/,]+(?:\n|:)|$)'
        matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL)
        for m in matches:
            content = m.group(1)
            items = re.split(r'[,\n•\-\*|;]', content)
            for item in items:
                cleaned = item.strip(' \t\n\r.')
                if 2 <= len(cleaned) <= 40 and len(cleaned.split()) <= 5:
                    if cleaned.lower() not in preferred:
                        preferred.append(cleaned.lower())
        
        return sorted(list(set(preferred)))
    
    def _extract_experience_requirements(self, text: str) -> Tuple[float, float]:
        """Extract experience requirements (min, max)"""
        text_lower = text.lower()
        min_years = 0.0
        max_years = 50.0
        
        for pattern in self.experience_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                if isinstance(match, tuple):
                    # Range pattern (e.g., "3-5 years")
                    try:
                        min_years = float(match[0])
                        max_years = float(match[1])
                    except (ValueError, IndexError):
                        continue
                else:
                    # Single value
                    try:
                        years = float(match)
                        if min_years == 0 or years < min_years:
                            min_years = years
                        if years > max_years:
                            max_years = years
                    except ValueError:
                        continue
        
        # Detect explicit entry-level / fresher language
        fresher_patterns = [
            r'\b0\s*years?\s*(?:of\s*)?experience\b',
            r'\bfreshers?\b',
            r'\bentry\s*[-–—]?\s*level\b',
            r'\bno\s+experience\s+(?:required|needed)?\b',
            r'\b0[-–—]3\s*years?\b',
            r'\b0\s*to\s*3\s*years?\b',
        ]
        text_lower = text.lower()
        for pattern in fresher_patterns:
            if re.search(pattern, text_lower):
                min_years = 0.0
                if max_years > 3 or max_years == 50.0:
                    max_years = 3.0
                break
        
        # Sanity checks
        min_years = max(0, min(min_years, 30))
        max_years = max(min_years, min(max_years, 50))
        
        return min_years, max_years
    
    def _determine_experience_level(self, min_years: float, max_years: float) -> str:
        """Determine experience level from requirements"""
        avg_years = (min_years + max_years) / 2
        
        for level, (min_exp, max_exp) in EXPERIENCE_LEVELS.items():
            if min_exp <= avg_years < max_exp:
                return level
        
        return "any"
    
    def _extract_required_degree(self, text: str) -> str:
        """Extract required degree level with word-boundary-safe regex"""
        text_lower = text.lower()
        
        degree_hierarchy = {
            "phd": [r"\bph\.?d\b", r"\bdoctorate\b", r"\bdoctoral\b"],
            "masters": [r"\bmaster'?s?\b", r"\bm\.?s\.?\b(?!ql)", r"\bm\.?a\.?\b", r"\bmba\b", r"\bgraduate degree\b"],
            "bachelors": [r"\bbachelor'?s?\b", r"\bb\.?s\.?\b", r"\bb\.?a\.?\b", r"\bb\.?e\.?\b", r"\bb\.?tech\b", r"\bundergraduate\b", r"\bcollege degree\b"],
            "associates": [r"\bassociate'?s?\b", r"\ba\.?a\.?\b", r"\bdiploma\b"]
        }
        
        found_degrees = []
        for degree_type, patterns in degree_hierarchy.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    found_degrees.append(degree_type)
                    break
        
        # Return highest degree found
        if "phd" in found_degrees:
            return "phd"
        elif "masters" in found_degrees:
            return "masters"
        elif "bachelors" in found_degrees:
            return "bachelors"
        elif "associates" in found_degrees:
            return "associates"
        
        return ""
    
    def _extract_preferred_degrees(self, text: str) -> List[str]:
        """Extract preferred degrees"""
        # Similar to required but from preferred section
        pref_section = re.search(
            r"(?:preferred|nice to have).*?(?:benefits|apply|$)",
            text.lower(),
            re.DOTALL
        )
        
        if pref_section:
            degrees = []
            degree_patterns = ["master", "bachelor", "phd", "mba"]
            for deg in degree_patterns:
                if deg in pref_section.group(0):
                    degrees.append(deg)
            return degrees
        return []
    
    def _extract_fields_of_study(self, text: str) -> List[str]:
        """Extract required fields of study with synonym mapping"""
        fields = [
            "computer science", "engineering", "mathematics", "statistics",
            "physics", "economics", "business", "finance", "accounting",
            "marketing", "psychology", "biology", "chemistry", "data science",
            "information technology", "software engineering", "electrical engineering",
            "mechanical engineering", "civil engineering", "management"
        ]
        
        # Synonym mapping: abbreviations -> full field names
        synonym_map = {
            r'\bit\b': 'information technology',
            r'\bcs\b': 'computer science',
            r'\bse\b': 'software engineering',
            r'\bee\b': 'electrical engineering',
            r'\bme\b': 'mechanical engineering',
            r'\bce\b': 'civil engineering',
        }
        
        found = []
        text_lower = text.lower()
        
        # Check full field names
        for field in fields:
            # Use word boundary for multi-word fields, simple check for single words
            if ' ' in field:
                if field in text_lower:
                    found.append(field)
            else:
                if re.search(r'\b' + re.escape(field) + r'\b', text_lower):
                    found.append(field)
        
        # Check abbreviations and map to full names
        for pattern, full_name in synonym_map.items():
            if re.search(pattern, text_lower) and full_name not in found:
                found.append(full_name)
        
        return found
    
    def _extract_responsibilities(self, sections: Dict[str, str]) -> List[str]:
        """Extract job responsibilities"""
        resp_text = sections.get("responsibilities", "")
        if not resp_text:
            return []
        
        # Split by bullet points or newlines
        responsibilities = re.split(r'[•\-\*]\s+', resp_text)
        responsibilities = [r.strip() for r in responsibilities if len(r.strip()) > 10]
        return responsibilities[:20]  # Limit to 20
    
    def _extract_location(self, text: str) -> str:
        """Extract job location"""
        patterns = [
            r"(?:location|based in|office in)[:\s]+([A-Za-z\s,]+)",
            r"([A-Za-z\s]+(?:Remote|Hybrid|On-site|Onsite))",
            r"([A-Za-z\s,]+\d{5})"  # City, State ZIP
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return ""
    
    def _check_remote_allowed(self, text: str) -> bool:
        """Check if remote work is allowed"""
        remote_patterns = [
            r"\bremote\b", r"\bwork from home\b", r"\bwfh\b",
            r"\bhybrid\b", r"\bflexible location\b"
        ]
        
        text_lower = text.lower()
        return any(re.search(p, text_lower) for p in remote_patterns)
    
    def _extract_salary(self, text: str) -> Dict[str, Any]:
        """Extract salary information"""
        salary_range = {"min": 0.0, "max": 0.0, "currency": "USD"}
        
        # Look for salary patterns
        patterns = [
            r"\$?\s*(\d{2,3})[,\s]*(?:k|000)\s*(?:to|-)\s*\$?\s*(\d{2,3})[,\s]*(?:k|000)",
            r"\$?\s*(\d{1,3}(?:,\d{3})*)\s*(?:to|-)\s*\$?\s*(\d{1,3}(?:,\d{3})*)",
            r"(?:salary|pay)[:\s]+\$?\s*(\d+)(?:k|000)?",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    groups = match.groups()
                    if len(groups) == 2:
                        min_sal = float(groups[0].replace(',', ''))
                        max_sal = float(groups[1].replace(',', ''))
                        
                        # Handle K notation
                        if 'k' in match.group(0).lower() or min_sal < 1000:
                            min_sal *= 1000
                            max_sal *= 1000
                        
                        salary_range["min"] = min_sal
                        salary_range["max"] = max_sal
                except (ValueError, IndexError):
                    continue
                break
        
        # Detect currency
        if re.search(r'€', text):
            salary_range["currency"] = "EUR"
        elif re.search(r'£', text):
            salary_range["currency"] = "GBP"
        elif re.search(r'₹|INR|Rs', text):
            salary_range["currency"] = "INR"
        
        return salary_range
    
    def _extract_job_type(self, text: str) -> str:
        """Extract job type (full-time, part-time, contract, etc.)"""
        types = {
            "full-time": ["full.time", "fulltime", "permanent"],
            "part-time": ["part.time", "parttime"],
            "contract": ["contract", "temporary", "freelance", "consultant"],
            "internship": ["internship", "intern", "co-op"]
        }
        
        text_lower = text.lower()
        for job_type, patterns in types.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return job_type
        return "full-time"  # Default
    
    def process_from_postings_csv(self, row: Dict[str, Any]) -> JobRequirements:
        """
        Process a job from the postings.csv row
        
        Args:
            row: Dictionary containing job posting data
            
        Returns:
            JobRequirements
        """
        # Combine description, skills_desc, and other relevant fields
        job_text = f"""
        Title: {row.get('title', '')}
        Company: {row.get('company_name', '')}
        Description: {row.get('description', '')}
        Skills: {row.get('skills_desc', '')}
        Experience: {row.get('formatted_experience_level', '')}
        Work Type: {row.get('formatted_work_type', '')}
        Location: {row.get('location', '')}
        """
        
        requirements = self.process(
            job_text=job_text,
            title=row.get('title', ''),
            company=row.get('company_name', '')
        )
        
        # Add additional metadata from CSV
        requirements.remote_allowed = bool(row.get('remote_allowed', False))
        requirements.location = row.get('location', requirements.location)
        requirements.job_type = row.get('formatted_work_type', requirements.job_type).lower()
        
        # Handle salary
        if row.get('normalized_salary'):
            try:
                salary = float(row['normalized_salary'])
                requirements.salary_range = {
                    "min": salary,
                    "max": salary,
                    "currency": row.get('currency', 'USD')
                }
            except (ValueError, TypeError):
                pass
        
        return requirements


# Test function
if __name__ == "__main__":
    processor = JobDescriptionProcessor()
    
    test_jd = """
    Senior Software Engineer - Machine Learning
    
    About the Role:
    We are looking for an experienced Software Engineer with expertise in Machine Learning 
    and Data Science to join our AI team.
    
    Requirements:
    - Bachelor's degree in Computer Science, Engineering, or related field
    - 5-7 years of experience in software development
    - Strong programming skills in Python and Java
    - Experience with TensorFlow, PyTorch, and scikit-learn
    - Knowledge of cloud platforms (AWS, GCP)
    - Experience with Docker and Kubernetes
    - Strong problem solving and analytical skills
    - Excellent communication and teamwork abilities
    
    Preferred:
    - Master's or PhD in Machine Learning or related field
    - Experience with NLP and Computer Vision
    - Knowledge of MLOps and model deployment
    - Familiarity with Apache Spark and Hadoop
    
    Responsibilities:
    - Design and implement machine learning models
    - Build scalable data pipelines
    - Collaborate with cross-functional teams
    - Mentor junior engineers
    
    Location: San Francisco, CA (Hybrid)
    Salary: $150,000 - $200,000 per year
    """
    
    requirements = processor.process(test_jd, "Senior ML Engineer", "TechCorp")
    import json
    print(json.dumps(requirements.to_dict(), indent=2))
