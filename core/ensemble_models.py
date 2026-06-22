"""
Hirix Resume Screening System - Ensemble ML Pipeline
Implements XGBoost, Random Forest, and Logistic Regression for resume scoring
"""

import os
import json
import pickle
import logging
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, mean_squared_error, r2_score
import joblib

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Install with: pip install xgboost")

from core.config import MODELS_DIR
from core.preprocessor import TextPreprocessor, FeatureVectorizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelPrediction:
    """Prediction result from ensemble model"""
    model_name: str
    score: float
    confidence: float
    features_used: List[str]
    

class EnsembleResumeScorer:
    """
    Ensemble learning pipeline for resume scoring
    Combines XGBoost, Random Forest, and Logistic Regression
    """
    
    def __init__(self, model_type: str = 'ensemble'):
        """
        Initialize ensemble scorer
        
        Args:
            model_type: 'xgboost', 'random_forest', 'logistic_regression', or 'ensemble'
        """
        self.model_type = model_type
        self.preprocessor = TextPreprocessor()
        self.vectorizer = FeatureVectorizer()
        self.scaler = StandardScaler()
        
        # Models
        self.xgboost_model = None
        self.rf_model = None
        self.lr_model = None
        self.meta_model = None  # For stacking ensemble
        
        # Feature names
        self.feature_names = []
        self.is_fitted = False
        
        # Model weights for ensemble
        self.model_weights = {
            'xgboost': 0.4,
            'random_forest': 0.35,
            'logistic_regression': 0.25
        }
    
    def prepare_features(self, 
                        resume_features: Dict[str, Any],
                        job_features: Dict[str, Any]) -> np.ndarray:
        """
        Extract numerical features for ML models
        
        Args:
            resume_features: Extracted resume features
            job_features: Extracted job features
            
        Returns:
            np.ndarray: Feature vector
        """
        features = []
        feature_names = []
        
        # 1. Skills matching features
        resume_skills = set(s.lower() for s in resume_features.get('all_skills', []))
        job_skills = set(s.lower() for s in job_features.get('all_skills', []))
        
        if job_skills:
            matched_skills = resume_skills & job_skills
            missing_skills = job_skills - resume_skills
            
            features.append(len(matched_skills) / len(job_skills))
            features.append(len(missing_skills) / len(job_skills))
        else:
            features.extend([1.0, 0.0])
        
        feature_names.extend(['skills_match_ratio', 'skills_missing_ratio'])
        
        # 2. Experience features
        resume_years = resume_features.get('total_experience_years', 0)
        job_min_years = job_features.get('min_experience_years', 0)
        job_max_years = job_features.get('max_experience_years', 50)
        
        features.append(min(resume_years / 10.0, 1.0))  # Normalize to 0-1
        features.append(1.0 if resume_years >= job_min_years else max(0, resume_years / job_min_years) if job_min_years > 0 else 1.0)
        features.append(1.0 if job_max_years >= 50 or resume_years <= job_max_years else 0.8)
        
        feature_names.extend(['experience_normalized', 'meets_min_experience', 'within_max_experience'])
        
        # 3. Education features
        resume_degrees = [d.lower() for d in resume_features.get('degrees', [])]
        job_degree = job_features.get('required_degree', '').lower()
        
        # Robust degree level detection with synonyms/abbreviations
        DEGREE_PATTERNS = {
            4: ["phd", "doctorate", "doctoral", "d.phil", "ph.d"],
            3: ["master", "masters", "m.s", "m.s.", "m.a", "m.a.", "mba", "m.tech", "m.e", "pg"],
            2: ["bachelor", "bachelors", "b.s", "b.s.", "b.a", "b.a.", "b.tech", "b.e", "b.e.", "b.sc", "bsc", "undergraduate", "graduation", "btech", "be "],
            1: ["associate", "associates", "diploma", "a.a", "a.s"]
        }
        resume_max_level = 0
        for deg in resume_degrees:
            for level, patterns in DEGREE_PATTERNS.items():
                for pattern in patterns:
                    if pattern in deg or (len(pattern) > 2 and pattern in deg.replace(".", "").replace(" ", "")):
                        resume_max_level = max(resume_max_level, level)
                        break
        
        required_level = 2  # default bachelors
        for level, patterns in DEGREE_PATTERNS.items():
            if any(p in job_degree for p in patterns):
                required_level = level
                break
        
        features.append(resume_max_level / 4.0)
        features.append(1.0 if resume_max_level >= required_level else resume_max_level / required_level if required_level > 0 else 1.0)
        
        feature_names.extend(['degree_level', 'meets_degree_requirement'])
        
        # 4. Semantic features (placeholder for similarity scores)
        features.append(0.5)  # Will be filled during prediction
        features.append(0.5)
        features.append(0.5)
        
        feature_names.extend(['tfidf_similarity', 'cosine_similarity', 'jaccard_similarity'])
        
        # 5. Text statistics
        word_count = resume_features.get('word_count', 0)
        features.append(min(word_count / 1000, 1.0))
        
        feature_names.append('resume_length')
        
        # 6. Category match
        resume_category = resume_features.get('category', '').lower()
        job_title = job_features.get('title', '').lower()
        
        category_match = 1.0 if any(cat in job_title for cat in resume_category.split()) else 0.0
        features.append(category_match)
        
        feature_names.append('category_match')
        
        self.feature_names = feature_names
        return np.array(features).reshape(1, -1)
    
    def calculate_similarity_features(self,
                                     resume_text: str,
                                     job_text: str) -> Dict[str, float]:
        """
        Calculate various similarity metrics between resume and job
        
        Returns:
            dict: Similarity scores
        """
        # Preprocess texts
        resume_processed = self.preprocessor.preprocess(resume_text)
        job_processed = self.preprocessor.preprocess(job_text)
        
        resume_tokens = set(resume_processed['tokens'])
        job_tokens = set(job_processed['tokens'])
        
        # Jaccard similarity
        intersection = resume_tokens & job_tokens
        union = resume_tokens | job_tokens
        jaccard = len(intersection) / len(union) if union else 0.0
        
        # TF-IDF Cosine similarity
        tfidf_sim = self._calculate_tfidf_similarity(resume_text, job_text)
        
        # Word overlap ratio
        overlap_ratio = len(intersection) / len(job_tokens) if job_tokens else 0.0
        
        return {
            'jaccard_similarity': jaccard,
            'tfidf_similarity': tfidf_sim,
            'cosine_similarity': tfidf_sim,  # Same as TF-IDF cosine
            'word_overlap_ratio': overlap_ratio,
            'unique_matches': len(intersection)
        }
    
    def _calculate_tfidf_similarity(self, text1: str, text2: str) -> float:
        """Calculate TF-IDF cosine similarity between two texts"""
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(similarity)
        except Exception as e:
            logger.warning(f"TF-IDF similarity calculation failed: {e}")
            return 0.0
    
    def train(self, 
             X_train: np.ndarray,
             y_train: np.ndarray,
             X_val: Optional[np.ndarray] = None,
             y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Train ensemble models
        
        Args:
            X_train: Training features
            y_train: Training labels (0-1 scores)
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            dict: Training results and metrics
        """
        results = {}
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # 1. XGBoost
        if XGBOOST_AVAILABLE and (self.model_type == 'xgboost' or self.model_type == 'ensemble'):
            logger.info("Training XGBoost model...")
            self.xgboost_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective='reg:squarederror'
            )
            self.xgboost_model.fit(X_train_scaled, y_train)
            
            if X_val is not None:
                xgb_preds = self.xgboost_model.predict(X_val_scaled)
                xgb_mse = mean_squared_error(y_val, xgb_preds)
                xgb_r2 = r2_score(y_val, xgb_preds)
                results['xgboost'] = {'mse': xgb_mse, 'r2': xgb_r2}
                logger.info(f"XGBoost - MSE: {xgb_mse:.4f}, R2: {xgb_r2:.4f}")
        
        # 2. Random Forest
        if self.model_type == 'random_forest' or self.model_type == 'ensemble':
            logger.info("Training Random Forest model...")
            self.rf_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )
            self.rf_model.fit(X_train_scaled, y_train)
            
            if X_val is not None:
                rf_preds = self.rf_model.predict(X_val_scaled)
                rf_mse = mean_squared_error(y_val, rf_preds)
                rf_r2 = r2_score(y_val, rf_preds)
                results['random_forest'] = {'mse': rf_mse, 'r2': rf_r2}
                logger.info(f"Random Forest - MSE: {rf_mse:.4f}, R2: {rf_r2:.4f}")
        
        # 3. Logistic Regression
        if self.model_type == 'logistic_regression' or self.model_type == 'ensemble':
            logger.info("Training Logistic Regression model...")
            # For regression, we use LogisticRegression for classification
            # or convert to probability scores
            self.lr_model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                C=1.0
            )
            # Convert to binary classification for training
            y_train_binary = (y_train > 0.5).astype(int)
            self.lr_model.fit(X_train_scaled, y_train_binary)
            
            if X_val is not None:
                lr_probs = self.lr_model.predict_proba(X_val_scaled)[:, 1]
                lr_mse = mean_squared_error(y_val, lr_probs)
                results['logistic_regression'] = {'mse': lr_mse}
                logger.info(f"Logistic Regression - MSE: {lr_mse:.4f}")
        
        # 4. Meta-model for ensemble (optional stacking)
        if self.model_type == 'ensemble' and X_val is not None:
            logger.info("Training meta-model for ensemble...")
            # Create meta-features
            meta_features = self._get_meta_features(X_val_scaled)
            self.meta_model = RandomForestRegressor(n_estimators=50, random_state=42)
            self.meta_model.fit(meta_features, y_val)
        
        self.is_fitted = True
        return results
    
    def _get_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Generate meta-features from base models for stacking"""
        predictions = []
        
        if self.xgboost_model is not None:
            predictions.append(self.xgboost_model.predict(X))
        
        if self.rf_model is not None:
            predictions.append(self.rf_model.predict(X))
        
        if self.lr_model is not None:
            predictions.append(self.lr_model.predict_proba(X)[:, 1])
        
        return np.column_stack(predictions)
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction using ensemble or individual model
        
        Args:
            features: Feature vector
            
        Returns:
            dict: Prediction results from all models
        """
        if not self.is_fitted:
            logger.warning("Models not trained. Using fallback scoring.")
            return self._fallback_prediction(features)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        predictions = {}
        
        # XGBoost prediction
        if self.xgboost_model is not None:
            xgb_pred = self.xgboost_model.predict(features_scaled)[0]
            predictions['xgboost'] = {
                'score': float(np.clip(xgb_pred, 0, 1)),
                'weight': self.model_weights['xgboost']
            }
        
        # Random Forest prediction
        if self.rf_model is not None:
            rf_pred = self.rf_model.predict(features_scaled)[0]
            predictions['random_forest'] = {
                'score': float(np.clip(rf_pred, 0, 1)),
                'weight': self.model_weights['random_forest']
            }
        
        # Logistic Regression prediction
        if self.lr_model is not None:
            lr_prob = self.lr_model.predict_proba(features_scaled)[0][1]
            predictions['logistic_regression'] = {
                'score': float(lr_prob),
                'weight': self.model_weights['logistic_regression']
            }
        
        # Ensemble prediction (weighted average)
        if len(predictions) > 1:
            ensemble_score = sum(
                p['score'] * p['weight'] 
                for p in predictions.values()
            )
            predictions['ensemble'] = {
                'score': float(np.clip(ensemble_score, 0, 1)),
                'weight': 1.0
            }
        
        # Meta-model prediction (if available)
        if self.meta_model is not None and len(predictions) > 1:
            meta_features = self._get_meta_features(features_scaled)
            meta_pred = self.meta_model.predict(meta_features)[0]
            predictions['meta_ensemble'] = {
                'score': float(np.clip(meta_pred, 0, 1)),
                'weight': 1.0
            }
        
        return predictions
    
    def _fallback_prediction(self, features: np.ndarray) -> Dict[str, Any]:
        """Fallback prediction when models are not trained"""
        # Use simple heuristic based on features
        skills_match = features[0][0] if features.shape[1] > 0 else 0.5
        experience_match = features[0][1] if features.shape[1] > 1 else 0.5
        
        fallback_score = (skills_match * 0.6) + (experience_match * 0.4)
        
        return {
            'fallback': {
                'score': float(fallback_score),
                'weight': 1.0
            }
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from models"""
        importance = {}
        
        if self.rf_model is not None:
            rf_importance = self.rf_model.feature_importances_
            for i, name in enumerate(self.feature_names):
                importance[f"rf_{name}"] = float(rf_importance[i])
        
        if self.xgboost_model is not None:
            xgb_importance = self.xgboost_model.feature_importances_
            for i, name in enumerate(self.feature_names):
                importance[f"xgb_{name}"] = float(xgb_importance[i])
        
        return importance
    
    def save_models(self, path: str = "ensemble_models.pkl"):
        """Save trained models"""
        models = {
            'xgboost': self.xgboost_model,
            'random_forest': self.rf_model,
            'logistic_regression': self.lr_model,
            'meta_model': self.meta_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_weights': self.model_weights,
            'model_type': self.model_type
        }
        joblib.dump(models, path)
        logger.info(f"Models saved to {path}")
    
    def load_models(self, path: str = "ensemble_models.pkl"):
        """Load trained models"""
        models = joblib.load(path)
        
        self.xgboost_model = models.get('xgboost')
        self.rf_model = models.get('random_forest')
        self.lr_model = models.get('logistic_regression')
        self.meta_model = models.get('meta_model')
        self.scaler = models.get('scaler', StandardScaler())
        self.feature_names = models.get('feature_names', [])
        self.model_weights = models.get('model_weights', self.model_weights)
        self.model_type = models.get('model_type', 'ensemble')
        self.is_fitted = True
        
        logger.info(f"Models loaded from {path}")


class SemanticSimilarityCalculator:
    """
    Calculate semantic similarity between resume and job description
    using multiple techniques
    """
    
    def __init__(self, use_bert: bool = False):
        self.use_bert = use_bert
        self.bert_model = None
        self.preprocessor = TextPreprocessor()
        
        if use_bert:
            self._init_bert()
    
    def _init_bert(self):
        """Initialize BERT model for semantic similarity"""
        try:
            from sentence_transformers import SentenceTransformer
            self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("BERT model loaded for semantic similarity")
        except (ImportError, OSError) as e:
            logger.warning(f"sentence-transformers/BERT not available ({type(e).__name__}). Using TF-IDF instead.")
            self.use_bert = False
    
    def calculate_similarity(self, resume_text: str, job_text: str) -> Dict[str, float]:
        """
        Calculate multiple similarity metrics
        
        Returns:
            dict: Various similarity scores
        """
        results = {}
        
        # 1. TF-IDF Cosine Similarity
        tfidf_sim = self._tfidf_similarity(resume_text, job_text)
        results['tfidf_cosine'] = tfidf_sim
        
        # 2. Jaccard Similarity
        jaccard_sim = self._jaccard_similarity(resume_text, job_text)
        results['jaccard'] = jaccard_sim
        
        # 3. Word Overlap
        overlap = self._word_overlap(resume_text, job_text)
        results['word_overlap'] = overlap
        
        # 4. BERT Semantic Similarity
        if self.use_bert and self.bert_model is not None:
            bert_sim = self._bert_similarity(resume_text, job_text)
            results['bert_semantic'] = bert_sim
        
        # 5. N-gram Similarity
        ngram_sim = self._ngram_similarity(resume_text, job_text)
        results['ngram'] = ngram_sim
        
        # Combined score (weighted average)
        weights = {
            'tfidf_cosine': 0.3,
            'jaccard': 0.2,
            'word_overlap': 0.2,
            'bert_semantic': 0.2,
            'ngram': 0.1
        }
        
        combined = sum(
            results.get(metric, 0) * weight
            for metric, weight in weights.items()
            if metric in results
        )
        results['combined'] = combined
        
        return results
    
    def _tfidf_similarity(self, text1: str, text2: str) -> float:
        """Calculate TF-IDF cosine similarity"""
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            
            vectorizer = TfidfVectorizer(
                stop_words='english',
                max_features=5000,
                ngram_range=(1, 2)
            )
            
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return float(similarity)
        except Exception as e:
            logger.warning(f"TF-IDF similarity failed: {e}")
            return 0.0
    
    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity"""
        tokens1 = set(self.preprocessor.tokenize(self.preprocessor.basic_clean(text1)))
        tokens2 = set(self.preprocessor.tokenize(self.preprocessor.basic_clean(text2)))
        
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        
        return len(intersection) / len(union) if union else 0.0
    
    def _word_overlap(self, text1: str, text2: str) -> float:
        """Calculate word overlap ratio"""
        tokens1 = set(self.preprocessor.tokenize(self.preprocessor.basic_clean(text1)))
        tokens2 = set(self.preprocessor.tokenize(self.preprocessor.basic_clean(text2)))
        
        if not tokens2:
            return 0.0
        
        overlap = tokens1 & tokens2
        return len(overlap) / len(tokens2)
    
    def _bert_similarity(self, text1: str, text2: str) -> float:
        """Calculate BERT-based semantic similarity"""
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            
            # Encode texts
            embedding1 = self.bert_model.encode(text1, convert_to_tensor=False)
            embedding2 = self.bert_model.encode(text2, convert_to_tensor=False)
            
            # Calculate cosine similarity
            similarity = cosine_similarity(
                embedding1.reshape(1, -1),
                embedding2.reshape(1, -1)
            )[0][0]
            
            return float(similarity)
        except Exception as e:
            logger.warning(f"BERT similarity failed: {e}")
            return 0.0
    
    def _ngram_similarity(self, text1: str, text2: str, n: int = 2) -> float:
        """Calculate n-gram similarity"""
        ngrams1 = set(self.preprocessor.extract_ngrams(text1, n))
        ngrams2 = set(self.preprocessor.extract_ngrams(text2, n))
        
        if not ngrams2:
            return 0.0
        
        overlap = ngrams1 & ngrams2
        return len(overlap) / len(ngrams2)


# Test function
if __name__ == "__main__":
    # Test ensemble scorer
    scorer = EnsembleResumeScorer(model_type='ensemble')
    
    # Test with dummy features
    resume_features = {
        'all_skills': ['python', 'machine learning', 'tensorflow', 'aws'],
        'total_experience_years': 5,
        'degrees': ['bachelors'],
        'word_count': 500,
        'category': 'Data Science'
    }
    
    job_features = {
        'all_skills': ['python', 'machine learning', 'tensorflow', 'aws', 'docker'],
        'min_experience_years': 3,
        'max_experience_years': 10,
        'required_degree': 'bachelors',
        'title': 'Data Scientist'
    }
    
    feature_vector = scorer.prepare_features(resume_features, job_features)
    print(f"Feature vector shape: {feature_vector.shape}")
    print(f"Features: {scorer.feature_names}")
    
    # Test semantic similarity
    calculator = SemanticSimilarityCalculator(use_bert=False)
    
    resume_text = "Python developer with machine learning and AWS experience"
    job_text = "Looking for Python machine learning engineer with cloud skills"
    
    similarities = calculator.calculate_similarity(resume_text, job_text)
    print("\n=== Semantic Similarity Results ===")
    for metric, score in similarities.items():
        print(f"{metric}: {score:.4f}")
