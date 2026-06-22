"""
Hirix Resume Screening System - Feature Extraction Module
Extracts structured features from resume text using NLP and pattern matching
"""

import re
import json
import os
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import logging

try:
    import spacy
    from spacy.matcher import Matcher
    SPACY_AVAILABLE = True
except Exception as e:
    logging.warning(f"spacy not available (likely torch DLL issue): {e}")
    spacy = None
    Matcher = None
    SPACY_AVAILABLE = False

import nltk
import numpy as np

from core.config import (
    SKILLS_KEYWORDS_FILE, 
    STOPWORDS_CUSTOM,
    EXPERIENCE_LEVELS
)
from core.preprocessor import expand_short_forms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download and force-load required NLTK data (fixes LazyCorpusLoader bug in Streamlit)
def _load_stopwords() -> set:
    """Download and eagerly load NLTK stopwords, with a hardcoded fallback."""
    _fallback = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
        'your', 'yours', 'he', 'him', 'his', 'she', 'her', 'hers', 'it',
        'its', 'they', 'them', 'their', 'what', 'which', 'who', 'this',
        'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'shall', 'can', 'need',
        'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'of',
        'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into',
        'through', 'during', 'before', 'after', 'above', 'below', 'to',
        'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under',
        'again', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
        'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other',
        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
        'than', 'too', 'very', 's', 't', 'just', 'don', 'now', 'd', 'll',
        'm', 'o', 're', 've', 'y', 'ain', 'aren', 'couldn', 'didn',
        'doesn', 'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn',
        'needn', 'shan', 'shouldn', 'wasn', 'weren', 'won', 'wouldn'
    }
    try:
        nltk.download('stopwords', quiet=True)
        # Force eager load by calling words() immediately — bypasses LazyCorpusLoader
        from nltk.corpus import stopwords as _sw
        words = set(_sw.words('english'))
        return words
    except Exception as e:
        logger.warning(f"NLTK stopwords load failed ({e}), using fallback list")
        return _fallback

_NLTK_STOPWORDS = _load_stopwords()


@dataclass
class ResumeFeatures:
    """Structured features extracted from a resume"""
    raw_text: str = ""
    name: str = ""
    email: str = ""
    phone: str = ""
    linkedin: str = ""
    github: str = ""
    
    # Skills
    technical_skills: List[str] = None
    soft_skills: List[str] = None
    tools_technologies: List[str] = None
    all_skills: List[str] = None
    
    # Experience
    total_experience_years: float = 0.0
    experience_level: str = "unknown"
    job_titles: List[str] = None
    companies: List[str] = None
    industries: List[str] = None
    
    # Education
    degrees: List[str] = None
    fields_of_study: List[str] = None
    institutions: List[str] = None
    certifications: List[str] = None
    
    # Projects & Achievements
    projects: List[str] = None
    achievements: List[str] = None
    publications: List[str] = None
    
    # Metadata
    word_count: int = 0
    language: str = "en"
    file_path: str = ""
    category: str = ""
    
    def __post_init__(self):
        if self.technical_skills is None:
            self.technical_skills = []
        if self.soft_skills is None:
            self.soft_skills = []
        if self.tools_technologies is None:
            self.tools_technologies = []
        if self.all_skills is None:
            self.all_skills = []
        if self.job_titles is None:
            self.job_titles = []
        if self.companies is None:
            self.companies = []
        if self.industries is None:
            self.industries = []
        if self.degrees is None:
            self.degrees = []
        if self.fields_of_study is None:
            self.fields_of_study = []
        if self.institutions is None:
            self.institutions = []
        if self.certifications is None:
            self.certifications = []
        if self.projects is None:
            self.projects = []
        if self.achievements is None:
            self.achievements = []
        if self.publications is None:
            self.publications = []
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ResumeFeatureExtractor:
    """
    Extracts structured features from resume text using NLP
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = None
        self.spacy_model_name = spacy_model
        self.matcher = None
        self.stop_words = _NLTK_STOPWORDS | set(STOPWORDS_CUSTOM)
        
        # Load skill dictionaries
        self.tech_skills_dict = self._load_tech_skills()
        self.soft_skills_dict = self._load_soft_skills()
        self.education_dict = self._load_education_patterns()
        self.job_title_patterns = self._load_job_title_patterns()
        
        # Initialize spaCy (lazy loading)
        self._init_nlp()
    
    def _init_nlp(self):
        """Initialize spaCy model"""
        if spacy is None:
            logger.warning("spaCy not available — NLP features disabled")
            self.nlp = None
            self.matcher = None
            return
        try:
            self.nlp = spacy.load(self.spacy_model_name)
            self.matcher = Matcher(self.nlp.vocab)
            self._add_patterns()
            logger.info(f"Loaded spaCy model: {self.spacy_model_name}")
        except (OSError, ImportError, AttributeError) as e:
            logger.warning(f"spaCy model {self.spacy_model_name} not available: {e}")
            self.nlp = None
            self.matcher = None
    
    def _load_tech_skills(self) -> Set[str]:
        """Load comprehensive technical skills dictionary"""
        skills = {
            # Programming Languages
            "python", "java", "javascript", "js", "typescript", "c++", "c#", "c",
            "r", "sql", "scala", "go", "golang", "rust", "kotlin", "swift",
            "php", "ruby", "perl", "matlab", "sas", "vba", "dart", "julia",
            
            # Web Technologies
            "html", "css", "sass", "less", "react", "angular", "vue", "node.js",
            "nodejs", "express", "django", "flask", "spring", "bootstrap",
            "jquery", "ajax", "rest api", "graphql", "soap", "json", "xml",
            
            # Databases
            "mysql", "postgresql", "mongodb", "sqlite", "redis", "cassandra",
            "dynamodb", "neo4j", "elasticsearch", "oracle", "mssql", "firebase",
            "aws rds", "bigquery", "snowflake", "hadoop", "spark", "hive",
            
            # Cloud & DevOps
            "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
            "jenkins", "git", "github", "gitlab", "terraform", "ansible",
            "ci/cd", "microservices", "serverless", "lambda", "ec2", "s3",
            
            # AI/ML/Data Science
            "machine learning", "deep learning", "tensorflow", "pytorch", "keras",
            "scikit-learn", "pandas", "numpy", "scipy", "matplotlib", "seaborn",
            "plotly", "opencv", "nltk", "spacy", "hugging face", "transformers",
            "nlp", "computer vision", "reinforcement learning", "xgboost",
            "lightgbm", "catboost", "statsmodels", "jupyter", "tableau", "power bi",
            
            # Big Data
            "hadoop", "spark", "kafka", "airflow", "dbt", "etl", "data pipeline",
            "data warehouse", "data lake", "streaming", "batch processing",
            
            # Mobile
            "android", "ios", "react native", "flutter", "xamarin", "cordova",
            
            # Testing
            "selenium", "pytest", "junit", "cypress", "jest", "mocha", "cucumber",
            "unit testing", "integration testing", "automation testing",
            
            # Other Tools
            "linux", "unix", "bash", "shell scripting", "powershell", "vim",
            "intellij", "vscode", "pycharm", "eclipse", "postman", "jira",
            "confluence", "slack", "trello", "figma", "sketch", "adobe xd",
            "photoshop", "illustrator", "premiere", "after effects",
            
            # Business Intelligence
            "excel", "powerpoint", "word", "outlook", "sap", "salesforce",
            "crm", "erp", "quickbooks", "looker", "qlikview", "ssis", "ssrs",
            
            # Paradigms
            "object oriented programming", "oop"
        }
        return skills
    
    def _load_soft_skills(self) -> Set[str]:
        """Load soft skills dictionary"""
        skills = {
            "communication", "leadership", "teamwork", "collaboration", "problem solving",
            "critical thinking", "time management", "project management", "agile", "scrum",
            "adaptability", "creativity", "analytical", "attention to detail", "multitasking",
            "negotiation", "presentation", "mentoring", "conflict resolution",
            "decision making", "strategic thinking", "interpersonal skills",
            "customer service", "stakeholder management", "cross-functional"
        }
        return skills
    
    def _load_education_patterns(self) -> Dict[str, List[str]]:
        """Load education detection patterns"""
        return {
            "degrees": [
                r"ph\.?d\.?", r"doctorate", r"master'?s", r"m\.?s\.?", r"m\.?a\.?",
                r"m\.?b\.?a\.?", r"bachelor'?s", r"b\.?s\.?", r"b\.?a\.?",
                r"b\.?e\.?", r"b\.?tech", r"associate'?s", r"a\.?a\.?",
                r"diploma", r"certificate", r"certification"
            ],
            "fields": [
                "computer science", "engineering", "mathematics", "statistics",
                "physics", "economics", "business", "finance", "accounting",
                "marketing", "psychology", "biology", "chemistry", "data science",
                "information technology", "software engineering", "electrical engineering",
                "mechanical engineering", "civil engineering"
            ]
        }
    
    def _load_job_title_patterns(self) -> List[str]:
        """Load common job title patterns"""
        return [
            r"(?:senior|junior|lead|principal|staff)\s+[\w\s]+(?:engineer|developer|analyst|manager|architect)",
            r"(?:data|software|web|mobile|cloud|devops|ml|ai)\s+(?:engineer|scientist|analyst|developer|architect)",
            r"(?:product|project|program)\s+manager",
            r"(?:business|systems|database|network|security)\s+analyst",
            r"(?:frontend|backend|full.?stack)\s+developer",
            r"(?:ux|ui|graphic|web)\s+designer",
            r"(?:qa|test|quality)\s+engineer",
            r"(?:hr|human resources|recruiting)\s+(?:manager|specialist|coordinator)"
        ]
    
    def _add_patterns(self):
        """Add custom patterns to spaCy matcher"""
        if self.nlp is None:
            return
        
        # Email pattern
        email_pattern = [{"LIKE_EMAIL": True}]
        self.matcher.add("EMAIL", [email_pattern])
        
        # Phone pattern (simplified)
        phone_patterns = [
            [{"SHAPE": "ddd"}, {"ORTH": "-"}, {"SHAPE": "ddd"}, {"ORTH": "-"}, {"SHAPE": "dddd"}],
            [{"SHAPE": "(ddd)"}, {"SHAPE": "ddd-dddd"}]
        ]
        self.matcher.add("PHONE", phone_patterns)
    
    def extract_features(self, text: str, file_path: str = "", category: str = "") -> ResumeFeatures:
        """
        Extract all features from resume text
        
        Args:
            text: Raw resume text
            file_path: Source file path
            category: Resume category/folder name
            
        Returns:
            ResumeFeatures: Structured features
        """
        # Expand short forms to ensure uniformity before processing
        processed_text = expand_short_forms(text)
        
        features = ResumeFeatures(
            raw_text=processed_text,
            file_path=file_path,
            category=category,
            word_count=len(processed_text.split())
        )
        
        # Extract contact info
        features.email = self._extract_email(processed_text)
        features.phone = self._extract_phone(processed_text)
        features.linkedin = self._extract_linkedin(processed_text)
        features.github = self._extract_github(processed_text)
        features.name = self._extract_name(processed_text)
        
        # Extract skills
        features.technical_skills = self._extract_technical_skills(processed_text)
        features.soft_skills = self._extract_soft_skills(processed_text)
        features.tools_technologies = self._extract_tools(processed_text)
        features.all_skills = list(set(
            features.technical_skills + 
            features.soft_skills + 
            features.tools_technologies
        ))
        
        # Extract experience
        features.total_experience_years = self._extract_experience_years(processed_text)
        features.experience_level = self._determine_experience_level(
            features.total_experience_years
        )
        features.job_titles = self._extract_job_titles(processed_text)
        features.companies = self._extract_companies(processed_text)
        
        # Extract education
        features.degrees = self._extract_degrees(processed_text)
        features.fields_of_study = self._extract_fields_of_study(processed_text)
        features.institutions = self._extract_institutions(processed_text)
        features.certifications = self._extract_certifications(processed_text)
        
        # Extract projects & achievements
        features.projects = self._extract_projects(processed_text)
        features.achievements = self._extract_achievements(processed_text)
        
        return features
    
    def _extract_email(self, text: str) -> str:
        """Extract email address"""
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        match = re.search(pattern, text)
        return match.group(0) if match else ""
    
    def _extract_phone(self, text: str) -> str:
        """Extract phone number"""
        patterns = [
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            r'\(\d{3}\)\s*\d{3}[-.]?\d{4}',
            r'\+\d{1,3}\s?\d{3}[-.]?\d{3}[-.]?\d{4}'
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(0)
        return ""
    
    def _extract_linkedin(self, text: str) -> str:
        """Extract LinkedIn URL"""
        pattern = r'linkedin\.com/in/[\w-]+'
        match = re.search(pattern, text)
        return match.group(0) if match else ""
    
    def _extract_github(self, text: str) -> str:
        """Extract GitHub URL"""
        pattern = r'github\.com/[\w-]+'
        match = re.search(pattern, text)
        return match.group(0) if match else ""
    
    def _extract_name(self, text: str) -> str:
        """Extract candidate name (first line or capitalized words)"""
        lines = text.strip().split('\n')
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            # Skip common non-name headers
            if any(skip in line.lower() for skip in ['resume', 'cv', 'curriculum', 'vitae', 'contact']):
                continue
            # Look for 2-3 capitalized words
            words = line.split()
            if len(words) >= 2 and all(w[0].isupper() for w in words[:3] if w.isalpha()):
                return ' '.join(words[:3])
        return ""
    
    def _extract_technical_skills(self, text: str) -> List[str]:
        """Extract technical skills from text"""
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.tech_skills_dict:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.append(skill)
        
        return sorted(list(set(found_skills)))
    
    def _extract_soft_skills(self, text: str) -> List[str]:
        """Extract soft skills from text"""
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.soft_skills_dict:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.append(skill)
        
        return sorted(list(set(found_skills)))
    
    def _extract_tools(self, text: str) -> List[str]:
        """Extract tools and technologies"""
        # Tools are often mentioned alongside skills
        # Look for version numbers and specific tools
        tool_patterns = [
            r'\b(\w+)\s+(?:version|v)?\s*\d+\.\d+\b',
            r'\b(?:using|with|via|on)\s+(\w+(?:\s+\w+){0,2})\b'
        ]
        
        tools = []
        for pattern in tool_patterns:
            matches = re.findall(pattern, text.lower())
            tools.extend(matches)
        
        # Filter to only known tools
        known_tools = {"git", "jenkins", "jira", "confluence", "docker", "kubernetes", 
                      "vscode", "pycharm", "intellij", "eclipse", "postman", "swagger",
                      "npm", "pip", "maven", "gradle", "webpack", "babel", "eslint"}
        
        return sorted(list(set([t for t in tools if t in known_tools])))
    
    def _extract_experience_years(self, text: str) -> float:
        """Extract total years of experience"""
        patterns = [
            r'(\d+(?:\.\d+)?)\+?\s*years?\s+(?:of\s+)?experience',
            r'experience\s*[:-]?\s*(\d+(?:\.\d+)?)\+?\s*years?',
            r'(\d+(?:\.\d+)?)\+?\s*years?\s+(?:in\s+|of\s+)?(?:software|industry|professional|work)',
        ]
        
        years_list = []
        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            for match in matches:
                try:
                    years = float(match)
                    if 0 < years < 50:  # Sanity check
                        years_list.append(years)
                except ValueError:
                    continue
        
        if years_list:
            return max(years_list)  # Use maximum mentioned experience
        return 0.0
    
    def _determine_experience_level(self, years: float) -> str:
        """Determine experience level from years"""
        for level, (min_y, max_y) in EXPERIENCE_LEVELS.items():
            if min_y <= years < max_y:
                return level
        return "unknown"
    
    def _extract_job_titles(self, text: str) -> List[str]:
        """Extract job titles from text"""
        titles = []
        for pattern in self.job_title_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            titles.extend(matches)
        return sorted(list(set(titles)))
    
    def _extract_companies(self, text: str) -> List[str]:
        """Extract company names (simplified - looks for capitalized words near dates)"""
        # This is a simplified version - in production, use NER or a company database
        company_pattern = r'(?:at|with|for)\s+([A-Z][A-Za-z0-9\s&]+)(?:,|\.|;|\n|$)'
        matches = re.findall(company_pattern, text)
        return sorted(list(set([m.strip() for m in matches if len(m.strip()) > 2])))
    
    def _extract_degrees(self, text: str) -> List[str]:
        """Extract educational degrees"""
        degrees = []
        for pattern in self.education_dict["degrees"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            degrees.extend(matches)
        return sorted(list(set(degrees)))
    
    def _extract_fields_of_study(self, text: str) -> List[str]:
        """Extract fields of study"""
        fields = []
        text_lower = text.lower()
        for field in self.education_dict["fields"]:
            if field in text_lower:
                fields.append(field)
        return fields
    
    def _extract_institutions(self, text: str) -> List[str]:
        """Extract educational institutions (simplified)"""
        # Look for capitalized words ending with University, College, Institute, etc.
        pattern = r'([A-Z][\w\s&]+(?:University|College|Institute|School|Academy))'
        matches = re.findall(pattern, text)
        return sorted(list(set(matches)))
    
    def _extract_certifications(self, text: str) -> List[str]:
        """Extract certifications"""
        cert_patterns = [
            r'(?:certified|certification)\s+(?:in\s+)?([A-Z][\w\s]+)',
            r'([A-Z]{2,}(?:\s+[A-Z]{2,})*)\s+(?:certified|certification|certificate)',
            r'AWS\s+(?:Certified|Solutions|Developer|Architect)',
            r'PMP|CISSP|CCNA|CCNP|MCSE|Azure|GCP\s+(?:Certified|Professional)'
        ]
        
        certs = []
        for pattern in cert_patterns:
            matches = re.findall(pattern, text)
            certs.extend(matches)
        return sorted(list(set(certs)))
    
    def _extract_projects(self, text: str) -> List[str]:
        """Extract project mentions"""
        project_patterns = [
            r'(?:project|projects)[:\s-]+([\w\s&]+)(?:\n|$|,)',
            r'(?:developed|built|created|implemented)\s+([\w\s&]+)(?:system|app|application|platform|tool)'
        ]
        
        projects = []
        for pattern in project_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            projects.extend(matches)
        return sorted(list(set(projects)))
    
    def _extract_achievements(self, text: str) -> List[str]:
        """Extract achievements and accomplishments"""
        achievement_patterns = [
            r'(?:achieved|increased|improved|reduced|optimized|enhanced)\s+([\w\s%$]+?)(?:\.|,|;|$)',
            r'(?:award|awarded|recognized|honored|selected)\s+(?:for|as)?\s*([\w\s]+?)(?:\.|,|;|$)'
        ]
        
        achievements = []
        for pattern in achievement_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            achievements.extend(matches)
        return sorted(list(set(achievements)))
    
    def batch_extract(self, texts: Dict[str, str], categories: Dict[str, str] = None) -> Dict[str, ResumeFeatures]:
        """
        Extract features from multiple resumes
        
        Args:
            texts: Dict of {file_path: resume_text}
            categories: Dict of {file_path: category_name}
            
        Returns:
            Dict of {file_path: ResumeFeatures}
        """
        results = {}
        categories = categories or {}
        
        for file_path, text in texts.items():
            category = categories.get(file_path, "")
            results[file_path] = self.extract_features(text, file_path, category)
        
        return results


# Test function
if __name__ == "__main__":
    extractor = ResumeFeatureExtractor()
    
    test_resume = """
    John Doe
    john.doe@email.com | (555) 123-4567 | linkedin.com/in/johndoe | github.com/johndoe
    
    EXPERIENCE
    Senior Software Engineer at TechCorp (2020 - Present)
    - Developed machine learning models using Python, TensorFlow, and scikit-learn
    - Built REST APIs with Flask and deployed on AWS using Docker and Kubernetes
    - 5 years of experience in software development
    
    Software Developer at StartupXYZ (2018 - 2020)
    - Created React applications with Node.js backend
    - Managed PostgreSQL and MongoDB databases
    
    EDUCATION
    Master of Science in Computer Science, Stanford University (2018)
    Bachelor of Engineering in Software Engineering, MIT (2016)
    
    SKILLS
    Python, JavaScript, React, Node.js, AWS, Docker, Kubernetes, TensorFlow, PyTorch,
    Machine Learning, Deep Learning, SQL, MongoDB, Git, CI/CD, Agile, Leadership
    
    CERTIFICATIONS
    AWS Certified Solutions Architect, PMP
    
    PROJECTS
    - Developed an AI-powered recommendation system
    - Built real-time data pipeline using Kafka and Spark
    """
    
    features = extractor.extract_features(test_resume, "test.pdf", "Software Engineer")
    print(json.dumps(features.to_dict(), indent=2))
