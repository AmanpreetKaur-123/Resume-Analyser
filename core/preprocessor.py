"""
Hirix Resume Screening System - Text Preprocessing Module
Advanced NLP preprocessing for resume and job description text
"""

import re
import string
from typing import List, Dict, Any
import logging

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
import numpy as np
import json

from core.config import SHORT_FORMS_FILE

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except (LookupError, OSError):
    nltk.download('punkt', quiet=True)

# NLTK 3.8.14+ requires punkt_tab instead of punkt on Python 3.12+
try:
    nltk.data.find('tokenizers/punkt_tab')
except (LookupError, OSError):
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except (LookupError, OSError):
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except (LookupError, OSError):
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except (LookupError, OSError):
    nltk.download('averaged_perceptron_tagger', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


_SHORT_FORMS_MAPPING = None

def load_short_forms() -> Dict[str, str]:
    """Load short forms mapping from JSON configuration"""
    global _SHORT_FORMS_MAPPING
    if _SHORT_FORMS_MAPPING is not None:
        return _SHORT_FORMS_MAPPING
        
    mapping = {}
    try:
        if SHORT_FORMS_FILE.exists():
            with open(SHORT_FORMS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Flatten the categorical JSON into a single dictionary
                for category, category_mapping in data.items():
                    mapping.update(category_mapping)
        else:
            logger.warning(f"Short forms file not found at {SHORT_FORMS_FILE}")
    except Exception as e:
        logger.error(f"Failed to load short forms: {e}")
        
    _SHORT_FORMS_MAPPING = mapping
    return mapping

def expand_short_forms(text: str) -> str:
    """
    Expand all known short forms in the text into their full forms.
    This acts as a uniform preprocessing step across the entire pipeline.
    """
    if not text:
        return text
        
    mapping = load_short_forms()
    if not mapping:
        return text
        
    # Sort keys by length descending to replace longer abbreviations first
    sorted_keys = sorted(mapping.keys(), key=len, reverse=True)
    
    # We use re.sub with word boundaries
    text_lower = text.lower()  # Perform replacement case-insensitively but output might be lowercased
    # Actually, replacing all text to lower might be destructive if case matters later, 
    # but for features it's usually fine. However, let's keep original casing where possible
    # or just lowercase the whole text since downstream mostly uses lowercased text.
    
    # Building a single regex pattern is much faster than looping
    # Create pattern: \b(js|py|node)\b
    escaped_keys = [re.escape(k) for k in sorted_keys]
    pattern = re.compile(r'\b(' + '|'.join(escaped_keys) + r')\b', re.IGNORECASE)
    
    def repl(match):
        return mapping[match.group(1).lower()]
        
    return pattern.sub(repl, text)

class TextPreprocessor:
    """
    Advanced text preprocessing for resumes and job descriptions
    Implements multiple NLP techniques for text cleaning and normalization
    """
    
    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Custom stopwords for resume domain
        self.custom_stopwords = {
            'resume', 'cv', 'curriculum', 'vitae', 'page', 'email', 'phone',
            'address', 'linkedin', 'github', 'portfolio', 'contact', 'reference',
            'available', 'upon', 'request', 'date', 'signature'
        }
        self.stop_words.update(self.custom_stopwords)
    
    def preprocess(self, text: str, deep_clean: bool = True) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline
        
        Returns:
            dict: {
                'clean_text': str,
                'tokens': list,
                'sentences': list,
                'skills_candidates': list,
                'entities': list,
                'word_count': int
            }
        """
        if not text or not isinstance(text, str):
            return {
                'clean_text': '',
                'tokens': [],
                'sentences': [],
                'skills_candidates': [],
                'entities': [],
                'word_count': 0
            }
        
        # Step 1: Basic cleaning
        text = self.basic_clean(text)
        
        # Step 2: Remove special characters and normalize
        text = self.remove_special_chars(text)
        
        # Step 3: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        # Step 4: Tokenization
        tokens = self.tokenize(text)
        sentences = sent_tokenize(text)
        
        # Step 5: Remove stopwords
        if self.remove_stopwords:
            tokens = self.remove_stopwords_func(tokens)
        
        # Step 6: Lemmatization
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        # Step 7: Extract skill candidates
        skills_candidates = self.extract_skill_candidates(tokens)
        
        # Step 8: Deep cleaning (optional)
        if deep_clean:
            text = self.deep_clean(text)
        
        return {
            'clean_text': text,
            'tokens': tokens,
            'sentences': sentences,
            'skills_candidates': skills_candidates,
            'word_count': len(tokens)
        }
    
    def basic_clean(self, text: str) -> str:
        """Basic text cleaning"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://\S+', ' ', text)
        text = re.sub(r'www\.\S+', ' ', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', ' ', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def remove_special_chars(self, text: str) -> str:
        """Remove special characters while preserving important ones"""
        # Keep alphanumeric, spaces, and important punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\+\#\.\-]', ' ', text)
        
        # Remove extra dots
        text = re.sub(r'\.{2,}', ' ', text)
        
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace characters"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        tokens = word_tokenize(text)
        return [t for t in tokens if len(t) > 1]
    
    def remove_stopwords_func(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from tokens"""
        return [t for t in tokens if t.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens to base form"""
        return [self.lemmatizer.lemmatize(t) for t in tokens]
    
    def extract_skill_candidates(self, tokens: List[str]) -> List[str]:
        """Extract potential skill candidates using POS tagging"""
        if not tokens:
            return []
        
        # Tag tokens
        tagged = pos_tag(tokens)
        
        # Extract nouns and compound nouns as skill candidates
        skills = []
        current_skill = []
        
        for word, tag in tagged:
            if tag.startswith('NN'):  # Noun
                current_skill.append(word)
            else:
                if len(current_skill) >= 1:
                    skill = ' '.join(current_skill)
                    if len(skill) > 2:
                        skills.append(skill)
                    current_skill = []
        
        # Add last skill if exists
        if len(current_skill) >= 1:
            skill = ' '.join(current_skill)
            if len(skill) > 2:
                skills.append(skill)
        
        return list(set(skills))
    
    def deep_clean(self, text: str) -> str:
        """Deep cleaning for better matching"""
        # Fix common OCR errors
        text = self.fix_ocr_errors(text)
        
        # Normalize technical terms
        text = self.normalize_tech_terms(text)
        
        # Expand abbreviations
        text = self.expand_abbreviations(text)
        
        return text
    
    def fix_ocr_errors(self, text: str) -> str:
        """Fix common OCR errors"""
        ocr_fixes = {
            '0': 'o',  # Zero to letter o in words
            '1': 'l',  # One to letter l
            '5': 's',  # Five to letter s
        }
        
        # Apply fixes in word context only
        words = text.split()
        fixed_words = []
        
        for word in words:
            # Don't fix numbers that are actual numbers
            if word.isdigit():
                fixed_words.append(word)
                continue
            
            # Fix within words
            fixed = word
            for error, correction in ocr_fixes.items():
                fixed = fixed.replace(error, correction)
            
            fixed_words.append(fixed)
        
        return ' '.join(fixed_words)
    
    def normalize_tech_terms(self, text: str) -> str:
        """Normalize technical terms for better matching using uniform short forms"""
        return expand_short_forms(text)
    
    def expand_abbreviations(self, text: str) -> str:
        """Expand common abbreviations"""
        abbreviations = {
            'sr.': 'senior',
            'jr.': 'junior',
            'mgr.': 'manager',
            'eng.': 'engineer',
            'dev.': 'developer',
            'exp.': 'experience',
            'yrs.': 'years',
            'yr.': 'year',
            'mo.': 'months',
            'jan.': 'january',
            'feb.': 'february',
            'mar.': 'march',
            'apr.': 'april',
            'jun.': 'june',
            'jul.': 'july',
            'aug.': 'august',
            'sep.': 'september',
            'oct.': 'october',
            'nov.': 'november',
            'dec.': 'december',
        }
        
        for abbr, full in abbreviations.items():
            text = re.sub(r'\b' + re.escape(abbr) + r'\b', full, text, flags=re.IGNORECASE)
        
        return text
    
    def extract_ngrams(self, text: str, n: int = 2) -> List[str]:
        """Extract n-grams from text"""
        tokens = self.tokenize(self.basic_clean(text))
        tokens = [t for t in tokens if t not in self.stop_words]
        
        if len(tokens) < n:
            return []
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            ngrams.append(ngram)
        
        return ngrams
    
    def calculate_text_stats(self, text: str) -> Dict[str, Any]:
        """Calculate various text statistics"""
        tokens = word_tokenize(text)
        sentences = sent_tokenize(text)
        
        return {
            'char_count': len(text),
            'word_count': len(tokens),
            'sentence_count': len(sentences),
            'avg_word_length': np.mean([len(w) for w in tokens]) if tokens else 0,
            'avg_sentence_length': len(tokens) / len(sentences) if sentences else 0,
            'unique_words': len(set(tokens)),
            'vocabulary_richness': len(set(tokens)) / len(tokens) if tokens else 0
        }


class FeatureVectorizer:
    """
    Convert preprocessed text into feature vectors for ML models
    """
    
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
    
    def fit_tfidf(self, texts: List[str]):
        """Fit TF-IDF vectorizer on corpus"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            min_df=2,
            max_df=0.95
        )
        self.tfidf_vectorizer.fit(texts)
        logger.info(f"TF-IDF vectorizer fitted on {len(texts)} documents")
    
    def transform_tfidf(self, texts: List[str]) -> np.ndarray:
        """Transform texts to TF-IDF vectors"""
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit_tfidf first.")
        return self.tfidf_vectorizer.transform(texts)
    
    def fit_transform_tfidf(self, texts: List[str]) -> np.ndarray:
        """Fit and transform TF-IDF in one step"""
        self.fit_tfidf(texts)
        return self.transform_tfidf(texts)


# Test function
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    test_text = """
    Senior Software Engineer with 5+ years of experience in Python, JavaScript, and AWS.
    Expertise in building REST APIs and microservices using Docker and Kubernetes.
    Bachelor's degree in Computer Science from Stanford University.
    Email: john.doe@email.com | Phone: (555) 123-4567
    """
    
    result = preprocessor.preprocess(test_text)
    
    print("=== Preprocessing Results ===")
    print(f"Clean Text: {result['clean_text'][:100]}...")
    print(f"Tokens: {result['tokens'][:10]}...")
    print(f"Sentences: {len(result['sentences'])}")
    print(f"Skill Candidates: {result['skills_candidates'][:10]}...")
    print(f"Word Count: {result['word_count']}")
    
    # Stats
    stats = preprocessor.calculate_text_stats(test_text)
    print(f"\n=== Text Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
