# Save as document_verification_system.py
import os
import cv2
import pytesseract
import pandas as pd
import numpy as np
import re
import spacy
import time
import fitz  # PyMuPDF
from PIL import Image
import io
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
from langdetect import detect
import logging
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file
import werkzeug
import threading

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("document_processing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("document_processor")

class DocumentProcessor:
    def __init__(self, language='eng', use_transformer=False):
        self.language = language
        self.use_transformer = use_transformer
        
        try:
            self.nlp_en = spacy.load("en_core_web_sm")
            logger.info("Loaded English NLP model")
        except Exception as e:
            logger.warning(f"Could not load English model: {e}")
            self.nlp_en = None
        
        if use_transformer:
            try:
                self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
                self.model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
                if torch.cuda.is_available():
                    self.model.to("cuda")
            except Exception as e:
                logger.error(f"Failed to load transformer model: {e}")
                self.use_transformer = False
        
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b(?:\+\d{1,3}[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b',
            'date': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}-[A-Za-z]{3}-\d{2,4}\b',
            'percentage': r'\b\d{1,3}(?:\.\d{1,2})?\s*%\b',
            'cgpa': r'\b\d{1,2}(?:\.\d{1,2})?\s*(?:CGPA|cgpa|CPI|cpi)\b|\bCGPA\s*\d{1,2}(?:\.\d{1,2})?\b',
            'roll_number': r'\b[A-Z0-9]{5,12}\b',
            'name': r'(?i)name\s*[:]\s*([A-Za-z\s]+)'
        }
        
        self.educational_fields = [
            'name', 'roll_number', 'registration_number', 'course', 
            'branch', 'semester', 'year', 'cgpa', 'percentage', 
            'institution', 'university', 'date_of_issue'
        ]
        
        logger.info("Document processor initialized")

    def extract_text_from_image(self, image_path):
        start_time = time.time()
        try:
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"Failed to load image from {image_path}")
                return "", 0
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            
            if self.use_transformer:
                pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                pixel_values = self.processor(pil_img, return_tensors="pt").pixel_values
                if torch.cuda.is_available():
                    pixel_values = pixel_values.to("cuda")
                
                generated_ids = self.model.generate(pixel_values)
                generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                extracted_text = generated_text
            else:
                try:
                    extracted_text = pytesseract.image_to_string(binary, lang=self.language)
                except Exception as e:
                    logger.error(f"Tesseract OCR error: {e}")
                    return "", 0
            
            processing_time = time.time() - start_time
            return extracted_text, processing_time
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return "", 0

    def extract_text_from_pdf(self, pdf_path):
        start_time = time.time()
        all_text = ""
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if len(text.strip()) < 50:
                    pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
                    img = Image.open(io.BytesIO(pix.tobytes()))
                    img_np = np.array(img)
                    
                    if len(img_np.shape) == 3 and img_np.shape[2] == 3:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    temp_img_path = f"temp_page_{page_num}.png"
                    cv2.imwrite(temp_img_path, img_np)
                    page_text, _ = self.extract_text_from_image(temp_img_path)
                    os.remove(temp_img_path)
                    text = page_text
                
                all_text += text + "\n\n"
            
            doc.close()
            processing_time = time.time() - start_time
            return all_text, processing_time
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return "", 0

    def detect_document_language(self, text):
        try:
            return detect(text)
        except:
            return "en"

    def extract_patterns(self, text):
        results = {}
        for field, pattern in self.patterns.items():
            matches = re.findall(pattern, text)
            if matches:
                results[field] = matches
        return results

    def extract_educational_details(self, text):
        details = {}
        try:
            lang = self.detect_document_language(text)
            if lang == "en" and self.nlp_en:
                name_matches = re.search(r'(?i)name\s*[:]\s*([A-Za-z\s]+)', text)
                if name_matches:
                    details['name'] = name_matches.group(1).strip()
                
                cgpa_matches = re.search(r'\b\d{1,2}(?:\.\d{1,2})?\s*(?:CGPA|cgpa|CPI|cpi)\b|\bCGPA\s*\d{1,2}(?:\.\d{1,2})?\b', text)
                if cgpa_matches:
                    details['cgpa'] = cgpa_matches.group(0)
                
                percentage_matches = re.search(r'\b\d{1,3}(?:\.\d{1,2})?\s*%\b', text)
                if percentage_matches:
                    details['percentage'] = percentage_matches.group(0)
                
                degree_patterns = [
                    r'(?i)(?:Bachelor|Master|B\.Tech|M\.Tech|B\.E|M\.E|B\.Sc|M\.Sc|Ph\.D|MBA)[.\s]+(?:of|in)?\s+([A-Za-z\s]+)',
                    r'(?i)(?:BTech|MTech|BE|ME|BSc|MSc)[.\s]+(?:in)?\s+([A-Za-z\s]+)'
                ]
                for pattern in degree_patterns:
                    degree_match = re.search(pattern, text)
                    if degree_match:
                        details['degree'] = degree_match.group(0).strip()
                        break
                
                university_patterns = [
                    r'(?i)(?:University|Institute|College)[:\s]+([A-Za-z\s]+)',
                    r'(?i)([A-Za-z\s]+(?:University|Institute|College))'
                ]
                for pattern in university_patterns:
                    uni_match = re.search(pattern, text)
                    if uni_match:
                        details['institution'] = uni_match.group(0).strip()
                        break
                
                date_matches = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}-[A-Za-z]{3}-\d{2,4}\b', text)
                if date_matches:
                    details['dates'] = date_matches
            
            year_match = re.search(r'(?i)(?:year of passing|passed in)[\s:]+(\d{4})', text)
            if year_match:
                details['year_of_passing'] = year_match.group(1)
            
            reg_no_match = re.search(r'(?i)(?:registration|reg\.?)[\s.:]*(no|number|#)?[\s.:]*([A-Z0-9]{5,12})', text)
            if reg_no_match:
                details['registration_number'] = reg_no_match.group(2).strip()
            
        except Exception as e:
            logger.error(f"Error extracting educational details: {e}")
        return details

    def categorize_document(self, text):
        text_lower = text.lower()
        if any(term in text_lower for term in ['marksheet', 'transcript', 'grade card', 'cgpa', 'semester']):
            return 'educational'
        if any(term in text_lower for term in ['experience certificate', 'employment certificate']):
            return 'employment'
        if any(term in text_lower for term in ['aadhar', 'pan card', 'passport']):
            return 'identity'
        return 'unknown'

    def extract_information(self, file_path):
        start_time = time.time()
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
            text, extraction_time = self.extract_text_from_image(file_path)
        elif ext in ['.pdf']:
            text, extraction_time = self.extract_text_from_pdf(file_path)
        else:
            logger.error(f"Unsupported file format: {ext}")
            return None, 0
        
        if not text:
            return None, 0
        
        document_type = self.categorize_document(text)
        extracted_info = {
            'document_type': document_type,
            'language': self.detect_document_language(text),
            'raw_text': text
        }
        
        pattern_info = self.extract_patterns(text)
        extracted_info.update(pattern_info)
        
        if document_type == 'educational':
            edu_info = self.extract_educational_details(text)
            extracted_info.update(edu_info)
        
        processing_time = time.time() - start_time
        return extracted_info, processing_time

    def verify_application_data(self, extracted_info, application_data):
        verification_results = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'verification_success': True,
            'fields': {}
        }
        
        def calculate_similarity(str1, str2):
            if not str1 or not str2:
                return 0
            str1 = str1.lower().strip()
            str2 = str2.lower().strip()
            if str1 == str2:
                return 1.0
            if str1 in str2 or str2 in str1:
                min_len = min(len(str1), len(str2))
                max_len = max(len(str1), len(str2))
                return min_len / max_len
            import Levenshtein
            distance = Levenshtein.distance(str1, str2)
            max_len = max(len(str1), len(str2))
            return 1 - (distance / max_len)
        
        for field, app_value in application_data.items():
            if field in ['raw_text', 'document_type', 'language']:
                continue
                
            ext_value = None
            if field in extracted_info:
                ext_value = extracted_info[field]
            if isinstance(ext_value, list) and len(ext_value) > 0:
                ext_value = ext_value[0]
            
            if ext_value:
                similarity = calculate_similarity(str(app_value), str(ext_value))
                match_status = similarity >= 0.8
                verification_results['fields'][field] = {
                    'application_value': app_value,
                    'extracted_value': ext_value,
                    'match': match_status,
                    'confidence': similarity
                }
                if not match_status:
                    verification_results['verification_success'] = False
            else:
                verification_results['fields'][field] = {
                    'application_value': app_value,
                    'extracted_value': None,
                    'match': False,
                    'confidence': 0
                }
                verification_results['verification_success'] = False
        
        return verification_results

class DocumentVerificationSystem:
    def __init__(self, document_dir='documents', use_transformer=False):
        self.document_dir = document_dir
        self.processor = DocumentProcessor(use_transformer=use_transformer)
        if not os.path.exists(document_dir):
            os.makedirs(document_dir)
        logger.info("Document verification system initialized")

    def process_application(self, application_data, documents):
        verification_results = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'overall_result': True,
            'documents': {}
        }
        
        for doc_type, file_path in documents.items():
            logger.info(f"Processing {doc_type} document: {file_path}")
            extracted_info, processing_time = self.processor.extract_information(file_path)
            
            if not extracted_info:
                verification_results['documents'][doc_type] = {
                    'status': 'failed',
                    'processing_time': processing_time,
                    'message': 'Failed to extract information'
                }
                verification_results['overall_result'] = False
                continue
            
            fields_to_verify = {}
            if doc_type == 'educational':
                fields_to_verify = {k: v for k, v in application_data.items() 
                                  if k in ['name', 'cgpa', 'percentage', 'degree', 'institution', 'year_of_passing']}
            
            doc_verification = self.processor.verify_application_data(extracted_info, fields_to_verify)
            
            verification_results['documents'][doc_type] = {
                'status': 'verified',
                'processing_time': processing_time,
                'verification_result': doc_verification['verification_success'],
                'details': doc_verification
            }
            
            if not doc_verification['verification_success']:
                verification_results['overall_result'] = False
        
        return verification_results

class DocumentVerificationAPI:
    def __init__(self, port=5000):
        self.app = Flask(__name__)
        self.port = port
        self.verification_system = DocumentVerificationSystem(document_dir='uploads')
        self.setup_routes()
        os.makedirs('uploads', exist_ok=True)
        os.makedirs('templates', exist_ok=True)
        self.create_templates()
        logger.info("API server initialized")

    def create_templates(self):
        index_html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Document Verification</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 2em; }
                .container { max-width: 800px; margin: 0 auto; }
                .form-group { margin-bottom: 1em; }
                input[type="file"] { margin-top: 0.5em; }
                .result { margin-top: 2em; padding: 1em; border: 1px solid #ddd; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Document Verification</h1>
                <form id="verificationForm" enctype="multipart/form-data">
                    <div class="form-group">
                        <label>Name: <input type="text" name="name" required></label>
                    </div>
                    <div class="form-group">
                        <label>Degree: <input type="text" name="degree"></label>
                    </div>
                    <div class="form-group">
                        <label>Institution: <input type="text" name="institution"></label>
                    </div>
                    <div class="form-group">
                        <label>Educational Document: <input type="file" name="education_doc" accept=".pdf,.jpg,.png"></label>
                    </div>
                    <button type="submit">Verify</button>
                </form>
                <div id="result" class="result"></div>
            </div>
            <script>
                document.getElementById('verificationForm').addEventListener('submit', async (e) => {
                    e.preventDefault();
                    const formData = new FormData(e.target);
                    const response = await fetch('/api/verify', { method: 'POST', body: formData });
                    const data = await response.json();
                    const resultDiv = document.getElementById('result');
                    if(data.success) {
                        resultDiv.innerHTML = `<h3>Verification Result: ${data.result.overall_result ? 'Success' : 'Failure'}</h3>`;
                        for(const [docType, doc] of Object.entries(data.result.documents)) {
                            resultDiv.innerHTML += `<p>${docType}: ${doc.verification_result ? '✓' : '✗'}</p>`;
                        }
                    } else {
                        resultDiv.innerHTML = `<p class="error">Error: ${data.message}</p>`;
                    }
                });
            </script>
        </body>
        </html>
        """
        with open('templates/index.html', 'w') as f:
            f.write(index_html)

    def setup_routes(self):
        @self.app.route('/')
        def home():
            return render_template('index.html')

        @self.app.route('/api/verify', methods=['POST'])
        def verify_documents():
            try:
                form_data = request.form.to_dict()
                documents = {}
                if 'education_doc' in request.files:
                    file = request.files['education_doc']
                    if file.filename != '':
                        filename = werkzeug.utils.secure_filename(file.filename)
                        file_path = os.path.join('uploads', filename)
                        file.save(file_path)
                        documents['educational'] = file_path
                
                if not documents:
                    return jsonify({'success': False, 'message': 'No documents uploaded'})
                
                verification_results = self.verification_system.process_application(form_data, documents)
                return jsonify({
                    'success': True,
                    'message': 'Verification complete',
                    'result': verification_results
                })
            except Exception as e:
                return jsonify({'success': False, 'message': str(e)})

    def start(self):
        self.app.run(host='0.0.0.0', port=self.port)

if __name__ == "__main__":
    api = DocumentVerificationAPI()
    api.start()