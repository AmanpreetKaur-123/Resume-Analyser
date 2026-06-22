"""
Hirix Resume Screening System - PDF Text Extraction Module
Extracts text from PDF resumes using PyMuPDF and OCR fallback
"""

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import os
import re
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

from core.config import OCR_DPI, OCR_TIMEOUT, MAX_RESUME_SIZE_MB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFTextExtractor:
    """
    Extracts text from PDF resumes using PyMuPDF primary extraction
    with Tesseract OCR fallback for scanned/image-based PDFs
    """
    
    def __init__(self, dpi: int = OCR_DPI, ocr_timeout: int = OCR_TIMEOUT):
        self.dpi = dpi
        self.ocr_timeout = ocr_timeout
        self.stats = {
            "total_processed": 0,
            "text_extracted": 0,
            "ocr_fallback": 0,
            "failed": 0
        }
        self._configure_tesseract()
    
    def _configure_tesseract(self):
        """Auto-detect and configure tesseract path on Windows"""
        if sys.platform == 'win32':
            common_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            for path in common_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    logger.info(f"Tesseract configured at: {path}")
                    return
            logger.warning("Tesseract not found in common paths. OCR may fail.")
    
    def extract_text(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract text from a PDF file
        
        Returns:
            dict: {
                'text': str,           # Extracted text
                'pages': int,          # Number of pages
                'method': str,         # 'direct' or 'ocr'
                'success': bool,       # Extraction success
                'error': str,          # Error message if failed
                'word_count': int      # Word count of extracted text
            }
        """
        result = {
            'text': '',
            'pages': 0,
            'method': 'direct',
            'success': False,
            'error': None,
            'word_count': 0
        }
        
        try:
            # Validate file
            if not os.path.exists(pdf_path):
                result['error'] = f"File not found: {pdf_path}"
                self.stats['failed'] += 1
                return result
            
            # Check file size
            file_size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
            if file_size_mb > MAX_RESUME_SIZE_MB:
                result['error'] = f"File too large: {file_size_mb:.1f}MB (max {MAX_RESUME_SIZE_MB}MB)"
                self.stats['failed'] += 1
                return result
            
            # Open PDF with PyMuPDF
            doc = fitz.open(pdf_path)
            result['pages'] = len(doc)
            
            # Try direct text extraction first
            extracted_text = self._extract_direct_text(doc)
            
            # If text is too short, try OCR
            if len(extracted_text.strip()) < 100:
                logger.info(f"Direct extraction yielded little text for {pdf_path}, trying OCR...")
                extracted_text = self._extract_ocr_text(doc)
                result['method'] = 'ocr'
                self.stats['ocr_fallback'] += 1
            else:
                self.stats['text_extracted'] += 1
            
            # Clean and normalize text
            extracted_text = self._clean_text(extracted_text)
            
            result['text'] = extracted_text
            result['word_count'] = len(extracted_text.split())
            result['success'] = len(extracted_text.strip()) > 0
            
            if not result['success']:
                result['error'] = "No text could be extracted"
                self.stats['failed'] += 1
            
            doc.close()
            self.stats['total_processed'] += 1
            
        except Exception as e:
            result['error'] = str(e)
            self.stats['failed'] += 1
            logger.error(f"Error extracting text from {pdf_path}: {e}")
        
        return result
    
    def _extract_direct_text(self, doc: fitz.Document) -> str:
        """Extract text directly from PDF using PyMuPDF"""
        text_parts = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        return "\n\n".join(text_parts)
    
    def _extract_ocr_text(self, doc: fitz.Document) -> str:
        """Extract text using OCR for scanned/image-based PDFs"""
        text_parts = []
        for page_num, page in enumerate(doc):
            try:
                # Render page to image
                pix = page.get_pixmap(matrix=fitz.Matrix(self.dpi/72, self.dpi/72))
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                
                # OCR the image
                page_text = pytesseract.image_to_string(img, timeout=self.ocr_timeout)
                if page_text.strip():
                    text_parts.append(page_text)
                
                pix = None  # Free memory
                
            except Exception as e:
                logger.warning(f"OCR failed for page {page_num}: {e}")
                continue
        
        return "\n\n".join(text_parts)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove null bytes and control characters
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common PDF extraction issues
        text = re.sub(r'([a-zA-Z])-\s+([a-zA-Z])', r'\1\2', text)  # Fix hyphenation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)  # Fix spacing around punctuation
        
        # Remove email addresses and URLs for cleaner text (optional)
        # text = re.sub(r'\S+@\S+', '', text)
        # text = re.sub(r'https?://\S+', '', text)
        
        return text.strip()
    
    def batch_extract(self, pdf_paths: List[str], show_progress: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Extract text from multiple PDFs
        
        Args:
            pdf_paths: List of PDF file paths
            show_progress: Whether to show progress
            
        Returns:
            dict: Mapping of file paths to extraction results
        """
        results = {}
        
        iterator = pdf_paths
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(pdf_paths, desc="Extracting text")
            except ImportError:
                pass
        
        for pdf_path in iterator:
            results[pdf_path] = self.extract_text(pdf_path)
        
        return results
    
    def get_stats(self) -> Dict[str, int]:
        """Get extraction statistics"""
        return self.stats.copy()


# Quick test function
if __name__ == "__main__":
    extractor = PDFTextExtractor()
    
    # Test with a sample PDF
    test_pdf = r"C:\Users\ASUS\OneDrive\Desktop\Resume Analyzer\Resumes PDF\Data Science\sample.pdf"
    if os.path.exists(test_pdf):
        result = extractor.extract_text(test_pdf)
        print(f"Extraction successful: {result['success']}")
        print(f"Method: {result['method']}")
        print(f"Pages: {result['pages']}")
        print(f"Word count: {result['word_count']}")
        print(f"Text preview: {result['text'][:200]}...")
    else:
        print("Test PDF not found")
