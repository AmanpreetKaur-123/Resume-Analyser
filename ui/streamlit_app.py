"""
Hirix Resume Screening System - Streamlit User Interface
Interactive web interface for resume screening and ranking
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import (
    RESUMES_DIR, POSTINGS_CSV,
    COARSE_FILTER_THRESHOLD, COARSE_FILTER_ENABLED, MIN_RESUME_WORDS
)
from core.text_extractor import PDFTextExtractor
from core.feature_extractor import ResumeFeatureExtractor
from core.jd_processor import JobDescriptionProcessor
from core.matcher import ResumeJDMatcher
from core.ranker import ResumeRanker, QuickRelevanceFilter, RankedResume

# Page configuration
st.set_page_config(
    page_title="Hirix - AI Resume Screening",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A8A;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .score-card {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 5px solid #3B82F6;
    }
    .metric-container {
        background-color: #EFF6FF;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .stProgress > div > div > div > div {
        background-color: #3B82F6;
    }
    .resume-card {
        background-color: white;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .skill-badge {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin: 2px;
    }
    .missing-skill-badge {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


def render_header():
    """Render application header"""
    st.markdown('<p class="main-header">📄 Hirix AI Resume Screening</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent resume screening and ranking powered by AI/ML</p>', unsafe_allow_html=True)
    st.markdown("---")


def render_sidebar():
    """Render sidebar controls"""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Top N results
        top_n = st.slider(
            "Number of Top Results",
            min_value=10,
            max_value=500,
            value=50,
            step=10
        )
        
        # Minimum score threshold
        min_score = st.slider(
            "Minimum Score Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05
        )
        
        # Relevance classification threshold
        relevance_threshold = st.slider(
            "Relevance Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            help="Resumes scoring above this are classified as Relevant; below as Non-Relevant"
        )
        
        # Two-stage pipeline settings
        st.markdown("### Two-Stage Pipeline")
        use_coarse_filter = st.checkbox(
            "Enable Stage 1 Coarse Pre-Filter",
            value=True,
            help="Quick keyword/skills check on RAW TEXT before expensive feature extraction (faster for large datasets)"
        )
        coarse_filter_threshold = st.slider(
            "Coarse Filter Threshold",
            min_value=0.0,
            max_value=0.5,
            value=0.15,
            step=0.05,
            help="Resumes below this skip detailed NLP feature extraction. Lower = more resumes processed fully."
        )
        
        # Processing options
        st.markdown("### Processing Options")
        use_semantic = st.checkbox("Use Semantic Similarity", value=True,
                                     help="Enable TF-IDF + BERT semantic matching")
        # Check if trained models exist to set the default state
        models_trained = os.path.exists(Path("models/ensemble_models.pkl"))
        use_ensemble_ml = st.checkbox("Use AI/ML Ensemble Models", value=models_trained,
                                      help="Enable XGBoost + Random Forest + Logistic Regression ensemble")
        use_ocr = st.checkbox("Enable OCR Fallback", value=True,
                              help="Use OCR for scanned/image-based PDFs")
        
        # ML Model Selection
        if use_ensemble_ml:
            st.markdown("### 🤖 ML Model Selection")
            ml_model_type = st.selectbox(
                "Choose Ensemble Model",
                ['ensemble', 'xgboost', 'random_forest', 'logistic_regression'],
                format_func=lambda x: {
                    'ensemble': 'Ensemble (All Models)',
                    'xgboost': 'XGBoost',
                    'random_forest': 'Random Forest',
                    'logistic_regression': 'Logistic Regression'
                }.get(x, x)
            )
        else:
            ml_model_type = 'ensemble'
        
        # Advanced settings
        with st.expander("Advanced Settings"):
            skills_weight = st.slider("Skills Weight", 0.0, 1.0, 0.40, 0.05)
            experience_weight = st.slider("Experience Weight", 0.0, 1.0, 0.25, 0.05)
            education_weight = st.slider("Education Weight", 0.0, 1.0, 0.15, 0.05)
            semantic_weight = st.slider("Semantic Weight", 0.0, 1.0, 0.20, 0.05)
        
        st.markdown("---")
        st.markdown("### 📊 System Info")
        
        # Show dataset info
        if os.path.exists(RESUMES_DIR):
            resume_count = sum(1 for _ in Path(RESUMES_DIR).rglob("*.pdf"))
            st.info(f"📁 Available resumes: {resume_count:,}")
        
        if os.path.exists(POSTINGS_CSV):
            file_size = os.path.getsize(POSTINGS_CSV) / (1024 * 1024)
            st.info(f"📋 Job postings: {file_size:.1f} MB")
        
        return {
            'top_n': top_n,
            'min_score': min_score,
            'relevance_threshold': relevance_threshold,
            'use_coarse_filter': use_coarse_filter,
            'coarse_filter_threshold': coarse_filter_threshold,
            'use_semantic': use_semantic,
            'use_ensemble_ml': use_ensemble_ml,
            'ml_model_type': ml_model_type,
            'use_ocr': use_ocr,
            'weights': {
                'skills': skills_weight,
                'experience': experience_weight,
                'education': education_weight,
                'semantic': semantic_weight
            }
        }


def render_job_input():
    """Render job description input section"""
    st.markdown("## 🎯 Job Description")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Input method selection
        input_method = st.radio(
            "Select Input Method:",
            ["Paste Job Description", "Upload JD File", "Select from Dataset"],
            horizontal=True
        )
    
    with col2:
        job_title = st.text_input("Job Title (optional)", "")
    
    job_text = ""
    
    if input_method == "Paste Job Description":
        job_text = st.text_area(
            "Enter Job Description:",
            height=200,
            placeholder="Paste the job description here..."
        )
    
    elif input_method == "Upload JD File":
        uploaded_file = st.file_uploader("Upload Job Description", type=['txt', 'pdf', 'docx'])
        if uploaded_file:
            import tempfile
            import io
            import zipfile
            import xml.etree.ElementTree as ET
            
            file_bytes = uploaded_file.read()
            file_name = uploaded_file.name.lower()
            
            if file_name.endswith('.txt'):
                # Try decoding as utf-8, fallback to latin-1 or utf-16 with ignored errors
                try:
                    job_text = file_bytes.decode('utf-8')
                except UnicodeDecodeError:
                    try:
                        job_text = file_bytes.decode('latin-1')
                    except Exception:
                        try:
                            job_text = file_bytes.decode('utf-16', errors='ignore')
                        except Exception as e:
                            st.error(f"Error decoding text file: {e}")
                            job_text = ""
                            
            elif file_name.endswith('.pdf'):
                # Use our robust PDFTextExtractor with OCR fallback by writing to a temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
                    temp_file.write(file_bytes)
                    temp_file_path = temp_file.name
                
                try:
                    extractor = PDFTextExtractor()
                    result = extractor.extract_text(temp_file_path)
                    if result['success']:
                        job_text = result['text']
                    else:
                        st.error(f"Error extracting PDF: {result.get('error', 'Unknown error')}")
                        job_text = ""
                except Exception as e:
                    st.error(f"Error processing PDF file: {e}")
                    job_text = ""
                finally:
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                        
            elif file_name.endswith('.docx'):
                # XML/Zip-based Word parser (doesn't need docx2txt or python-docx dependencies)
                try:
                    with zipfile.ZipFile(io.BytesIO(file_bytes)) as docx:
                        xml_content = docx.read('word/document.xml')
                        root = ET.fromstring(xml_content)
                        namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                        paragraphs = []
                        for p in root.findall('.//w:p', namespaces):
                            p_text = "".join([node.text for node in p.findall('.//w:t', namespaces) if node.text])
                            if p_text.strip():
                                paragraphs.append(p_text)
                        job_text = '\n'.join(paragraphs)
                except Exception as e:
                    st.error(f"Error parsing Word document: {e}")
                    job_text = ""
    
    
    elif input_method == "Select from Dataset":
        # Show a sample from postings.csv
        try:
            df_sample = pd.read_csv(POSTINGS_CSV, nrows=5)
            selected_idx = st.selectbox(
                "Select a job posting:",
                range(len(df_sample)),
                format_func=lambda i: f"{df_sample.iloc[i]['title']} at {df_sample.iloc[i]['company_name']}"
            )
            job_text = df_sample.iloc[selected_idx]['description']
            job_title = df_sample.iloc[selected_idx]['title']
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
    
    return job_text, job_title


def render_resume_upload():
    """Render resume upload section"""
    st.markdown("## 📄 Resume Upload")
    
    upload_method = st.radio(
        "Select Resume Source:",
        ["Use Existing Dataset", "Upload Resumes"],
        horizontal=True
    )
    
    resume_files = []
    
    if upload_method == "Use Existing Dataset":
        if os.path.exists(RESUMES_DIR):
            # Get categories
            categories = [d for d in os.listdir(RESUMES_DIR) 
                         if os.path.isdir(os.path.join(RESUMES_DIR, d))]
            
            selected_categories = st.multiselect(
                "Select Resume Categories:",
                categories,
                default=categories[:5] if len(categories) > 5 else categories
            )
            
            for category in selected_categories:
                category_path = os.path.join(RESUMES_DIR, category)
                for root, _, files in os.walk(category_path):
                    for file in files:
                        if file.lower().endswith('.pdf'):
                            resume_files.append(os.path.join(root, file))
            
            st.info(f"📁 Selected {len(resume_files):,} resumes")
        else:
            st.error(f"Dataset directory not found: {RESUMES_DIR}")
    
    else:  # Upload Resumes
        uploaded_files = st.file_uploader(
            "Upload PDF Resumes (multiple allowed)",
            type=['pdf'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            # Save uploaded files temporarily
            temp_dir = Path("temp_uploads")
            temp_dir.mkdir(exist_ok=True)
            
            for uploaded_file in uploaded_files:
                file_path = temp_dir / uploaded_file.name
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                resume_files.append(str(file_path))
            
            st.info(f"📤 Uploaded {len(resume_files)} resumes")
    
    return resume_files


def process_resumes(resume_files, job_text, job_title, config, progress_bar, status_text):
    """
    Two-stage pipeline:
      Stage 1: Extract text → coarse filter on raw text (skip expensive NLP on irrelevant)
      Stage 2: Feature extraction + matching + classification on passed subset
    
    Returns:
        ranked_results, ranker, failed_extractions, coarse_filtered_list, stage2_count
    """
    # Initialize components
    extractor = PDFTextExtractor()
    feature_extractor = ResumeFeatureExtractor()
    jd_processor = JobDescriptionProcessor()
    matcher = ResumeJDMatcher(
        use_semantic=config['use_semantic'],
        use_ensemble_ml=config.get('use_ensemble_ml', False),
        ensemble_model_type=config.get('ml_model_type', 'ensemble')
    )
    ranker = ResumeRanker(
        top_n=config['top_n'],
        min_score=config['min_score'],
        relevance_threshold=config.get('relevance_threshold', 0.50)
    )
    coarse_filter = QuickRelevanceFilter(
        threshold=config.get('coarse_filter_threshold', COARSE_FILTER_THRESHOLD),
        min_words=MIN_RESUME_WORDS
    ) if config.get('use_coarse_filter', COARSE_FILTER_ENABLED) else None
    
    # Process job description
    status_text.text("Processing job description...")
    job_requirements = jd_processor.process(job_text, job_title)
    
    # Extract text from resumes
    status_text.text("Extracting text from resumes...")
    extraction_results = {}
    failed_extractions = []
    
    for i, file_path in enumerate(resume_files):
        progress = (i + 1) / len(resume_files) * 0.25  # 25% of progress
        progress_bar.progress(min(progress, 0.25))
        
        result = extractor.extract_text(file_path)
        if result['success']:
            extraction_results[file_path] = result
        else:
            failed_extractions.append({
                'file': file_path.split('/')[-1].split('\\')[-1],
                'error': result.get('error', 'Unknown error')
            })
    
    # ─── Stage 1: Coarse Pre-Filter on RAW TEXT ───
    coarse_filtered_list = []
    passed_coarse = {}
    
    if coarse_filter:
        status_text.text(f"Stage 1: Coarse filtering {len(extraction_results)} resumes...")
        for fp, res in extraction_results.items():
            coarse = coarse_filter.filter_resume(res['text'], job_requirements)
            if coarse['should_process']:
                passed_coarse[fp] = res
            else:
                coarse_filtered_list.append({
                    'file_path': fp,
                    'file_name': fp.split('/')[-1].split('\\')[-1],
                    'coarse_score': coarse['coarse_score'],
                    'quick_reasons': coarse['quick_reasons'],
                    'word_count': coarse.get('word_count', 0),
                    'keyword_overlap': coarse.get('keyword_overlap', 0),
                    'skills_coverage': coarse.get('skills_coverage', 0)
                })
    else:
        passed_coarse = extraction_results
    
    # Extract features from PASSED resumes only (Stage 2)
    status_text.text(f"Stage 2: Extracting features from {len(passed_coarse)} passed resumes...")
    texts = {fp: res['text'] for fp, res in passed_coarse.items()}
    categories = {}
    for fp in texts:
        parts = fp.split(os.sep)
        categories[fp] = parts[-2] if len(parts) > 1 else "Unknown"
    
    resume_features = feature_extractor.batch_extract(texts, categories)
    
    # Calculate matches
    status_text.text("Calculating detailed match scores...")
    match_results = {}
    
    feature_items = list(resume_features.items())
    for i, (file_path, features) in enumerate(feature_items):
        progress = 0.5 + (i + 1) / len(feature_items) * 0.4  # 50-90% of progress
        progress_bar.progress(min(progress, 0.9))
        
        match_result = matcher.calculate_match(features, job_requirements)
        match_results[file_path] = match_result
    
    # Rank and classify (fine-grained) on PASSED resumes
    status_text.text("Ranking and classifying...")
    ranked_results = ranker.rank_resumes(match_results, resume_features)
    
    # Add coarse-filtered rejects to non-relevant list
    if coarse_filtered_list:
        start_rank = len(ranked_results) + len(coarse_filtered_list)
        for item in coarse_filtered_list:
            rr = RankedResume(
                file_path=item['file_path'],
                file_name=item['file_name'],
                category="Unknown",
                rank=start_rank,
                total_score=item['coarse_score'],
                relevance_percentage=round(item['coarse_score'] * 100, 1),
                skills_score=0.0, experience_score=0.0, education_score=0.0, semantic_score=0.0,
                matched_skills=[], missing_skills=[],
                is_relevant=False, relevance_label="Not Relevant",
                rejection_reasons=["[Stage 1 - Coarse Filter] " + r for r in item['quick_reasons']]
            )
            ranker.non_relevant_results.append(rr)
            start_rank += 1
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")
    time.sleep(0.5)
    
    return ranked_results, ranker, failed_extractions, coarse_filtered_list, len(passed_coarse)


def render_results(ranked_results, ranker, coarse_filtered=None, stage2_count=None, total_extracted=None, use_coarse_filter=True):
    """Render results section with clear relevant / non-relevant separation and two-stage stats"""
    if not ranked_results:
        st.warning("No matching resumes found. Try adjusting your criteria.")
        return
    
    st.markdown("---")
    st.markdown("## 📊 Screening Results")
    
    # Two-stage pipeline banner
    if use_coarse_filter and coarse_filtered is not None:
        coarse_count = len(coarse_filtered)
        total_classified = len(ranker.relevant_results) + len(ranker.non_relevant_results)
        
        st.markdown("### 🏭 Two-Stage Pipeline Summary")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Extracted", total_extracted or len(ranked_results))
        with c2:
            st.metric("Stage 1 Filtered", coarse_count, delta=f"skipped NLP")
        with c3:
            st.metric("Stage 2 Processed", stage2_count or len(ranked_results))
        with c4:
            st.metric("Total Classified", total_classified)
        
        st.caption(
            "Stage 1 (Coarse): quick keyword/skills check on raw text → filters obviously irrelevant resumes. "
            "Stage 2 (Fine): full NLP feature extraction + matching + classification on the remaining subset."
        )
        st.markdown("---")
    
    # Summary metrics
    analytics = ranker.get_analytics()
    rel_count = analytics.get('relevant_count', 0)
    non_rel_count = analytics.get('non_relevant_count', 0)
    threshold = analytics.get('relevance_threshold', 0.50)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Candidates", len(ranked_results))
    with col2:
        st.metric("Relevant", rel_count, delta=f"≥ {threshold:.0%}")
    with col3:
        st.metric("Non-Relevant", non_rel_count, delta=f"< {threshold:.0%}")
    with col4:
        st.metric("Avg Score", f"{analytics.get('average_score', 0):.1%}")
    with col5:
        st.metric("Highest Score", f"{analytics.get('highest_score', 0):.1%}")
    
    st.markdown("---")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "✅ Relevant", "❌ Non-Relevant", "🏆 Full Ranked List", "📈 Analytics", "💾 Export"
    ])
    
    with tab1:
        render_relevant_list(ranker.get_relevant_results(), threshold)
    
    with tab2:
        render_non_relevant_list(ranker.get_non_relevant_results(), threshold)
    
    with tab3:
        render_ranked_list(ranked_results)
    
    with tab4:
        render_analytics(analytics, coarse_filtered=coarse_filtered, stage2_count=stage2_count, use_coarse_filter=use_coarse_filter)
    
    with tab5:
        render_export(ranker)


def _render_resume_card(result, show_rejection=False):
    """Render a single resume card with optional rejection reasons"""
    with st.container():
        label_color = "#1E3A8A"
        badge_color = "#DBEAFE"
        badge_text = "#1E40AF"
        if result.relevance_label == "Highly Relevant":
            label_color = "#047857"
            badge_color = "#D1FAE5"
            badge_text = "#065F46"
        elif result.relevance_label == "Relevant":
            label_color = "#1D4ED8"
            badge_color = "#DBEAFE"
            badge_text = "#1E40AF"
        elif result.relevance_label == "Low Relevance":
            label_color = "#B45309"
            badge_color = "#FEF3C7"
            badge_text = "#92400E"
        elif result.relevance_label == "Not Relevant":
            label_color = "#B91C1C"
            badge_color = "#FEE2E2"
            badge_text = "#991B1B"

        st.markdown(f"""
        <div class="resume-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h4 style="margin: 0; color: {label_color};">#{result.rank} - {result.file_name}</h4>
                    <p style="margin: 0; color: #6B7280; font-size: 0.9rem;">
                        Category: {result.category} | 
                        Score: {result.relevance_percentage}% | 
                        <span style="background-color: {badge_color}; color: {badge_text}; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">{result.relevance_label}</span>
                    </p>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 1.5rem; font-weight: bold; color: {label_color};">
                        {result.relevance_percentage}%
                    </div>
                    <div style="font-size: 0.8rem; color: #6B7280;">Relevance</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Score breakdown
        if result.ml_score > 0:
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.progress(result.skills_score, text=f"Skills: {result.skills_score:.1%}")
            with col2:
                st.progress(result.experience_score, text=f"Experience: {result.experience_score:.1%}")
            with col3:
                st.progress(result.education_score, text=f"Education: {result.education_score:.1%}")
            with col4:
                st.progress(result.semantic_score, text=f"Semantic: {result.semantic_score:.1%}")
            with col5:
                st.progress(result.ml_score, text=f"ML: {result.ml_score:.1%}")
        else:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.progress(result.skills_score, text=f"Skills: {result.skills_score:.1%}")
            with col2:
                st.progress(result.experience_score, text=f"Experience: {result.experience_score:.1%}")
            with col3:
                st.progress(result.education_score, text=f"Education: {result.education_score:.1%}")
            with col4:
                st.progress(result.semantic_score, text=f"Semantic: {result.semantic_score:.1%}")

        # Skills
        if result.matched_skills:
            st.markdown("**Matched Skills:**")
            skill_html = " ".join([f'<span class="skill-badge">{skill}</span>'
                                  for skill in result.matched_skills[:10]])
            st.markdown(skill_html, unsafe_allow_html=True)

        if result.missing_skills:
            st.markdown("**Missing Skills:**")
            missing_html = " ".join([f'<span class="missing-skill-badge">{skill}</span>'
                                    for skill in result.missing_skills[:5]])
            st.markdown(missing_html, unsafe_allow_html=True)

        if show_rejection and result.rejection_reasons:
            st.markdown("**⚠️ Rejection Reasons:**")
            for reason in result.rejection_reasons:
                st.markdown(f"<div style='color: #B91C1C; font-size: 0.85rem;'>• {reason}</div>", unsafe_allow_html=True)

        st.markdown("---")


def render_relevant_list(relevant_results, threshold):
    """Render clearly separated relevant resumes list"""
    if not relevant_results:
        st.info(f"No resumes scored above the {threshold:.0%} relevance threshold.")
        return

    st.markdown(f"### Relevant Resumes (Score ≥ {threshold:.0%})")
    st.success(f"**{len(relevant_results)} resume(s)** classified as relevant for this role.")

    search_term = st.text_input("Search relevant resumes by name or skill", "", key="rel_search")
    filtered = relevant_results
    if search_term:
        search_lower = search_term.lower()
        filtered = [r for r in filtered if search_lower in r.file_name.lower()
                    or any(search_lower in s for s in r.matched_skills)]

    for result in filtered[:50]:
        _render_resume_card(result, show_rejection=False)


def render_non_relevant_list(non_relevant_results, threshold):
    """Render clearly separated non-relevant resumes list with rejection reasons"""
    if not non_relevant_results:
        st.success(f"All resumes scored above the {threshold:.0%} relevance threshold!")
        return

    st.markdown(f"### Non-Relevant Resumes (Score < {threshold:.0%})")
    st.error(f"**{len(non_relevant_results)} resume(s)** classified as non-relevant for this role.")
    st.caption("Each entry includes rejection reasons explaining why it did not meet the threshold.")

    search_term = st.text_input("Search non-relevant resumes by name or skill", "", key="non_rel_search")
    filtered = non_relevant_results
    if search_term:
        search_lower = search_term.lower()
        filtered = [r for r in filtered if search_lower in r.file_name.lower()
                    or any(search_lower in s for s in r.matched_skills)]

    for result in filtered[:50]:
        _render_resume_card(result, show_rejection=True)


def render_ranked_list(ranked_results):
    """Render ranked resume list"""
    st.markdown("### 🏆 Top Ranked Resumes")

    # Search and filter
    col1, col2 = st.columns([2, 1])
    with col1:
        search_term = st.text_input("Search by name or skill", "", key="all_search")
    with col2:
        score_filter = st.selectbox(
            "Filter by Score",
            ["All", "Excellent (90%+)", "Strong (70-89%)", "Good (50-69%)", "Partial (<50%)"]
        )

    # Filter results
    filtered_results = ranked_results

    if search_term:
        search_lower = search_term.lower()
        filtered_results = [
            r for r in filtered_results
            if search_lower in r.file_name.lower()
            or any(search_lower in s for s in r.matched_skills)
        ]

    if score_filter != "All":
        if score_filter == "Excellent (90%+)":
            filtered_results = [r for r in filtered_results if r.relevance_percentage >= 90]
        elif score_filter == "Strong (70-89%)":
            filtered_results = [r for r in filtered_results if 70 <= r.relevance_percentage < 90]
        elif score_filter == "Good (50-69%)":
            filtered_results = [r for r in filtered_results if 50 <= r.relevance_percentage < 70]
        elif score_filter == "Partial (<50%)":
            filtered_results = [r for r in filtered_results if r.relevance_percentage < 50]

    # Display results
    for i, result in enumerate(filtered_results[:50]):  # Show top 50
        _render_resume_card(result, show_rejection=False)


def render_analytics(analytics, coarse_filtered=None, stage2_count=None, use_coarse_filter=True):
    """Render analytics charts with optional two-stage pipeline funnel"""
    st.markdown("### 📈 Screening Analytics")
    
    if not analytics:
        st.info("No analytics available")
        return
    
    # Two-stage pipeline funnel
    if use_coarse_filter and coarse_filtered is not None and stage2_count is not None:
        st.markdown("#### 🏭 Two-Stage Pipeline Funnel")
        funnel_data = {
            'Stage': ['Text Extracted', 'Stage 1 Passed', 'Stage 2 Classified', 'Relevant', 'Non-Relevant'],
            'Count': [
                len(coarse_filtered) + stage2_count,
                stage2_count,
                analytics.get('total_candidates', 0),
                analytics.get('relevant_count', 0),
                analytics.get('non_relevant_count', 0)
            ]
        }
        df_funnel = pd.DataFrame(funnel_data)
        fig_funnel = px.funnel(df_funnel, x='Count', y='Stage', title="Pipeline Funnel")
        st.plotly_chart(fig_funnel, use_container_width=True)
    
    # Relevance classification bar chart
    rel_dist = analytics.get('relevance_distribution', {})
    if rel_dist:
        st.markdown("#### Relevance Classification")
        df_rel = pd.DataFrame(list(rel_dist.items()), columns=['Label', 'Count'])
        color_map = {
            "Highly Relevant": "#047857",
            "Relevant": "#1D4ED8",
            "Low Relevance": "#B45309",
            "Not Relevant": "#B91C1C"
        }
        fig = px.bar(df_rel, x='Label', y='Count', color='Label',
                     color_discrete_map=color_map,
                     title="Resumes by Relevance Label")
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    
    with col1:
        # Score distribution pie chart
        score_dist = analytics.get('score_distribution', {})
        if score_dist:
            fig = px.pie(
                values=list(score_dist.values()),
                names=list(score_dist.keys()),
                title="Score Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Top skills bar chart
        top_skills = analytics.get('top_skills', [])
        if top_skills:
            df_skills = pd.DataFrame(top_skills[:10])
            fig = px.bar(
                df_skills,
                x='skill',
                y='percentage',
                title="Top Matched Skills"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Category distribution
    category_dist = analytics.get('category_distribution', {})
    if category_dist:
        st.markdown("### Category Distribution")
        df_cat = pd.DataFrame(list(category_dist.items()), columns=['Category', 'Count'])
        fig = px.bar(df_cat, x='Category', y='Count', title="Resumes by Category")
        st.plotly_chart(fig, use_container_width=True)
    
    # Experience distribution
    exp_dist = analytics.get('experience_distribution', {})
    if exp_dist:
        st.markdown("### Experience Level Distribution")
        df_exp = pd.DataFrame(list(exp_dist.items()), columns=['Level', 'Count'])
        fig = px.pie(df_exp, values='Count', names='Level', title="Experience Levels")
        st.plotly_chart(fig, use_container_width=True)


def render_detailed_view(ranked_results):
    """Render detailed view of a specific resume"""
    st.markdown("### 🔍 Detailed Resume View")
    
    selected_resume = st.selectbox(
        "Select a resume to view details:",
        range(len(ranked_results)),
        format_func=lambda i: f"#{ranked_results[i].rank} - {ranked_results[i].file_name} (Score: {ranked_results[i].relevance_percentage}%)"
    )
    
    if selected_resume is not None:
        result = ranked_results[selected_resume]
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Match Scores")
            scores = {
                'Total': result.total_score,
                'Skills': result.skills_score,
                'Experience': result.experience_score,
                'Education': result.education_score,
                'Semantic': result.semantic_score
            }
            
            for name, score in scores.items():
                st.metric(name, f"{score:.1%}")
        
        with col2:
            st.markdown("#### Skills Analysis")
            
            st.markdown("**Matched:**")
            for skill in result.matched_skills:
                st.markdown(f"✅ {skill}")
            
            if result.missing_skills:
                st.markdown("**Missing:**")
                for skill in result.missing_skills:
                    st.markdown(f"❌ {skill}")
        
        # Show raw resume text if available
        if result.resume_features and result.resume_features.raw_text:
            with st.expander("View Resume Text"):
                st.text(result.resume_features.raw_text[:2000])


def render_export(ranker):
    """Render export options with classified exports"""
    st.markdown("### 💾 Export Results")

    export_format = st.selectbox(
        "Select Export Format:",
        ["CSV", "Excel", "JSON"]
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Export Combined Results"):
            try:
                output_dir = Path("exports")
                output_dir.mkdir(exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                fmt = export_format.lower()
                output_path = output_dir / f"hirix_results_{timestamp}.{fmt if fmt != 'excel' else 'xlsx'}"
                ranker.export_results(str(output_path), fmt if fmt != 'excel' else 'excel')
                st.success(f"Results exported to: {output_path}")
            except Exception as e:
                st.error(f"Export failed: {e}")

    with c2:
        if st.button("Export Classified (Relevant + Non-Relevant)"):
            try:
                output_dir = Path("exports") / f"classified_{time.strftime('%Y%m%d_%H%M%S')}"
                ranker.export_classified_results(str(output_dir), export_format.lower())
                st.success(f"Classified results exported to: {output_dir}")
                st.info("Files created: relevant_resumes, non_relevant_resumes, all_resumes")
            except Exception as e:
                st.error(f"Export failed: {e}")


def main():
    """Main application"""
    render_header()
    
    # Sidebar configuration
    config = render_sidebar()
    
    # Main content
    job_text, job_title = render_job_input()
    
    st.markdown("---")
    
    resume_files = render_resume_upload()
    
    st.markdown("---")
    
    # Process button
    if st.button("🚀 Start Screening", type="primary", use_container_width=True):
        if not job_text.strip():
            st.error("Please enter a job description")
            return
        
        if not resume_files:
            st.error("Please select or upload resumes")
            return
        
        # Processing
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            ranked_results, ranker, failed, coarse_filtered, stage2_count = process_resumes(
                resume_files, job_text, job_title, config,
                progress_bar, status_text
            )
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
            
            # Show any extraction failures
            if failed:
                with st.expander(f"⚠️ {len(failed)} resume(s) could not be parsed", expanded=True):
                    for f in failed:
                        st.error(f"**{f['file']}**: {f['error']}")
            
            # Render results with two-stage stats
            render_results(
                ranked_results, ranker,
                coarse_filtered=coarse_filtered,
                stage2_count=stage2_count,
                total_extracted=len(resume_files) - len(failed),
                use_coarse_filter=config.get('use_coarse_filter', COARSE_FILTER_ENABLED)
            )
        
        except Exception as e:
            st.error(f"Processing failed: {e}")
            raise e


if __name__ == "__main__":
    main()
