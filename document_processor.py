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
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import logging
from datetime import datetime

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
        """
        Initialize the document processor
        
        Args:
            language (str): Default language for OCR (eng, hin, etc)
            use_transformer (bool): Whether to use transformer models for improved accuracy
        """
        self.language = language
        self.use_transformer = use_transformer
        
        # Load NLP pipelines
        try:
            self.nlp_en = spacy.load("en_core_web_sm")
            logger.info("Loaded English NLP model")
        except Exception as e:
            logger.warning(f"Could not load English model: {e}")
            self.nlp_en = None
        
        # Load TrOCR (Transformer OCR) for better accuracy if requested
        if use_transformer:
            try:
                self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
                self.model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
                if torch.cuda.is_available():
                    self.model.to("cuda")
                    logger.info("Using GPU for transformer model")
                else:
                    logger.info("Using CPU for transformer model")
            except Exception as e:
                logger.error(f"Failed to load transformer model: {e}")
                self.use_transformer = False
        
        # Define regex patterns for common fields
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b(?:\+\d{1,3}[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b',
            'date': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}-[A-Za-z]{3}-\d{2,4}\b',
            'percentage': r'\b\d{1,3}(?:\.\d{1,2})?\s*%\b',
            'cgpa': r'\b\d{1,2}(?:\.\d{1,2})?\s*(?:CGPA|cgpa|CPI|cpi)\b|\bCGPA\s*\d{1,2}(?:\.\d{1,2})?\b',
            'roll_number': r'\b[A-Z0-9]{5,12}\b',
            'name': r'(?i)name\s*[:]\s*([A-Za-z\s]+)'
        }
        
        # Fields that should be in most educational documents
        self.educational_fields = [
            'name', 'roll_number', 'registration_number', 'course', 
            'branch', 'semester', 'year', 'cgpa', 'percentage', 
            'institution', 'university', 'date_of_issue'
        ]
        
        logger.info("Document processor initialized")
    
    def extract_text_from_image(self, image_path):
        """Extract text from an image using OCR"""
        start_time = time.time()
        
        try:
            # Read the image
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"Failed to load image from {image_path}")
                return "", 0
            
            # Preprocess the image
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            
            if self.use_transformer:
                # Use TrOCR for better accuracy
                pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                pixel_values = self.processor(pil_img, return_tensors="pt").pixel_values
                if torch.cuda.is_available():
                    pixel_values = pixel_values.to("cuda")
                
                generated_ids = self.model.generate(pixel_values)
                generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                extracted_text = generated_text
            else:
                # Use Tesseract OCR
                # Detect language if not specified
                try:
                    # Extract text using Tesseract OCR
                    extracted_text = pytesseract.image_to_string(binary, lang=self.language)
                except Exception as e:
                    logger.error(f"Tesseract OCR error: {e}")
                    return "", 0
            
            processing_time = time.time() - start_time
            logger.info(f"Extracted text from image in {processing_time:.2f} seconds")
            
            return extracted_text, processing_time
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return "", 0
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from a PDF file"""
        start_time = time.time()
        all_text = ""
        processing_time = 0
        
        try:
            # Open the PDF
            doc = fitz.open(pdf_path)
            
            # Process each page
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # First try to extract text directly
                text = page.get_text()
                
                # If little or no text was extracted, try OCR
                if len(text.strip()) < 50:
                    # Convert page to image
                    pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
                    img = Image.open(io.BytesIO(pix.tobytes()))
                    img_np = np.array(img)
                    
                    # Convert RGB to BGR for OpenCV
                    if len(img_np.shape) == 3 and img_np.shape[2] == 3:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    # Save temporary image
                    temp_img_path = f"temp_page_{page_num}.png"
                    cv2.imwrite(temp_img_path, img_np)
                    
                    # Extract text using OCR
                    page_text, _ = self.extract_text_from_image(temp_img_path)
                    
                    # Remove temporary image
                    if os.path.exists(temp_img_path):
                        os.remove(temp_img_path)
                    
                    text = page_text
                
                all_text += text + "\n\n"
            
            doc.close()
            processing_time = time.time() - start_time
            logger.info(f"Extracted text from PDF in {processing_time:.2f} seconds")
            
            return all_text, processing_time
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return "", 0
    
    def detect_document_language(self, text):
        """Detect the language of the document"""
        try:
            return detect(text)
        except:
            return "en"  # Default to English if detection fails
    
    def extract_patterns(self, text):
        """Extract information using regex patterns"""
        results = {}
        
        for field, pattern in self.patterns.items():
            matches = re.findall(pattern, text)
            if matches:
                results[field] = matches
        
        return results
    
    def extract_educational_details(self, text):
        """Extract educational details using NLP"""
        details = {}
        
        try:
            # Detect language
            lang = self.detect_document_language(text)
            
            # Process with appropriate language model
            if lang == "en" and self.nlp_en:
                doc = self.nlp_en(text)
                
                # Extract student name (typically follows "Name:" or similar)
                name_matches = re.search(r'(?i)name\s*[:]\s*([A-Za-z\s]+)', text)
                if name_matches:
                    details['name'] = name_matches.group(1).strip()
                
                # Extract CGPA/percentage
                cgpa_matches = re.search(r'\b\d{1,2}(?:\.\d{1,2})?\s*(?:CGPA|cgpa|CPI|cpi)\b|\bCGPA\s*\d{1,2}(?:\.\d{1,2})?\b', text)
                if cgpa_matches:
                    details['cgpa'] = cgpa_matches.group(0)
                
                percentage_matches = re.search(r'\b\d{1,3}(?:\.\d{1,2})?\s*%\b', text)
                if percentage_matches:
                    details['percentage'] = percentage_matches.group(0)
                
                # Extract course/degree information
                degree_patterns = [
                    r'(?i)(?:Bachelor|Master|B\.Tech|M\.Tech|B\.E|M\.E|B\.Sc|M\.Sc|Ph\.D|MBA)[.\s]+(?:of|in)?\s+([A-Za-z\s]+)',
                    r'(?i)(?:BTech|MTech|BE|ME|BSc|MSc)[.\s]+(?:in)?\s+([A-Za-z\s]+)'
                ]
                
                for pattern in degree_patterns:
                    degree_match = re.search(pattern, text)
                    if degree_match:
                        details['degree'] = degree_match.group(0).strip()
                        break
                
                # Extract university/institution
                university_patterns = [
                    r'(?i)(?:University|Institute|College)[:\s]+([A-Za-z\s]+)',
                    r'(?i)([A-Za-z\s]+(?:University|Institute|College))'
                ]
                
                for pattern in university_patterns:
                    uni_match = re.search(pattern, text)
                    if uni_match:
                        details['institution'] = uni_match.group(0).strip()
                        break
                
                # Extract dates (could be date of issuance, graduation date, etc.)
                date_matches = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}-[A-Za-z]{3}-\d{2,4}\b', text)
                if date_matches:
                    details['dates'] = date_matches
            
            # Extract year of passing/graduation
            year_match = re.search(r'(?i)(?:year of passing|passing year|graduation year|passed in)[\s:]+(\d{4})', text)
            if year_match:
                details['year_of_passing'] = year_match.group(1)
            
            # Look for common document identifiers
            reg_no_match = re.search(r'(?i)(?:registration|reg\.?|roll|enrollment)[\s.:]*(no|number|#)?[\s.:]*([A-Z0-9]{5,12})', text)
            if reg_no_match:
                details['registration_number'] = reg_no_match.group(2).strip()
            
        except Exception as e:
            logger.error(f"Error extracting educational details: {e}")
        
        return details
    
    def extract_employment_details(self, text):
        """Extract employment details from experience certificates"""
        details = {}
        
        try:
            # Extract company name
            company_match = re.search(r'(?i)(?:company|organization|employer)[\s:]+([A-Za-z0-9\s&.,]+)', text)
            if company_match:
                details['company'] = company_match.group(1).strip()
            
            # Extract position/designation
            position_match = re.search(r'(?i)(?:position|designation|role|post)[\s:]+([A-Za-z0-9\s&.,]+)', text)
            if position_match:
                details['position'] = position_match.group(1).strip()
            
            # Extract employment duration
            duration_match = re.search(r'(?i)(?:duration|period|employed from)[\s:]+([A-Za-z0-9\s&.,/-]+)', text)
            if duration_match:
                details['duration'] = duration_match.group(1).strip()
            
            # Extract dates (joining and relieving)
            joining_date = re.search(r'(?i)(?:joined on|date of joining|joining date)[\s:]+([A-Za-z0-9\s&.,/-]+)', text)
            if joining_date:
                details['joining_date'] = joining_date.group(1).strip()
            
            relieving_date = re.search(r'(?i)(?:relieved on|date of relieving|relieving date|last working day)[\s:]+([A-Za-z0-9\s&.,/-]+)', text)
            if relieving_date:
                details['relieving_date'] = relieving_date.group(1).strip()
            
        except Exception as e:
            logger.error(f"Error extracting employment details: {e}")
        
        return details
    
    def categorize_document(self, text):
        """Determine the type of document based on its content"""
        text_lower = text.lower()
        
        # Check for educational documents
        if any(term in text_lower for term in ['marksheet', 'transcript', 'grade card', 'cgpa', 'semester', 'bachelor', 'master', 'b.tech', 'm.tech', 'degree']):
            return 'educational'
        
        # Check for experience certificates
        if any(term in text_lower for term in ['experience certificate', 'employment certificate', 'worked with', 'working with', 'service certificate']):
            return 'employment'
        
        # Check for identity documents
        if any(term in text_lower for term in ['aadhar', 'pan card', 'voter id', 'passport']):
            return 'identity'
        
        # Check for caste/category certificates
        if any(term in text_lower for term in ['caste certificate', 'sc certificate', 'st certificate', 'obc certificate', 'ews certificate']):
            return 'category'
        
        # Check for GATE/competitive exam scorecards
        if any(term in text_lower for term in ['gate scorecard', 'gate score', 'all india rank', 'air', 'percentile']):
            return 'exam_scorecard'
        
        # Default to unknown
        return 'unknown'
    
    def extract_information(self, file_path):
        """Main function to extract information from a document"""
        start_time = time.time()
        
        # Check file extension
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        # Extract text based on file type
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
            text, extraction_time = self.extract_text_from_image(file_path)
        elif ext in ['.pdf']:
            text, extraction_time = self.extract_text_from_pdf(file_path)
        else:
            logger.error(f"Unsupported file format: {ext}")
            return None, 0
        
        if not text:
            logger.warning(f"No text extracted from {file_path}")
            return None, 0
        
        # Detect document language
        language = self.detect_document_language(text)
        
        # Categorize the document
        document_type = self.categorize_document(text)
        
        # Extract information based on document type
        extracted_info = {
            'document_type': document_type,
            'language': language,
            'raw_text': text
        }
        
        # Extract patterns common to all documents
        pattern_info = self.extract_patterns(text)
        extracted_info.update(pattern_info)
        
        # Extract specific information based on document type
        if document_type == 'educational':
            edu_info = self.extract_educational_details(text)
            extracted_info.update(edu_info)
        elif document_type == 'employment':
            emp_info = self.extract_employment_details(text)
            extracted_info.update(emp_info)
        
        processing_time = time.time() - start_time
        logger.info(f"Total processing time for {file_path}: {processing_time:.2f} seconds")
        
        return extracted_info, processing_time
    
    def verify_application_data(self, extracted_info, application_data):
        """
        Verify if the extracted information matches the application data
        
        Args:
            extracted_info (dict): Information extracted from documents
            application_data (dict): Data provided in the application form
            
        Returns:
            dict: Verification results with matching status for each field
        """
        verification_results = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'verification_success': True,
            'fields': {}
        }
        
        # Function to calculate similarity between two strings
        def calculate_similarity(str1, str2):
            if not str1 or not str2:
                return 0
                
            str1 = str1.lower().strip()
            str2 = str2.lower().strip()
            
            # Exact match
            if str1 == str2:
                return 1.0
                
            # Check if one is substring of the other
            if str1 in str2 or str2 in str1:
                min_len = min(len(str1), len(str2))
                max_len = max(len(str1), len(str2))
                return min_len / max_len
            
            # Calculate Levenshtein distance for strings that are close but not exact
            import Levenshtein
            distance = Levenshtein.distance(str1, str2)
            max_len = max(len(str1), len(str2))
            
            if max_len == 0:
                return 0
                
            return 1 - (distance / max_len)
        
        # Compare each field in application data with extracted info
        for field, app_value in application_data.items():
            # Skip certain fields
            if field in ['raw_text', 'document_type', 'language']:
                continue
                
            # Look for the field in extracted information
            ext_value = None
            
            # Handle direct field matches
            if field in extracted_info:
                ext_value = extracted_info[field]
            
            # Handle list values (like from regex matches)
            if isinstance(ext_value, list) and len(ext_value) > 0:
                ext_value = ext_value[0]  # Take the first match
            
            # Calculate match confidence
            if ext_value:
                similarity = calculate_similarity(str(app_value), str(ext_value))
                match_status = similarity >= 0.8  # 80% similarity threshold
                
                verification_results['fields'][field] = {
                    'application_value': app_value,
                    'extracted_value': ext_value,
                    'match': match_status,
                    'confidence': similarity
                }
                
                # Update overall verification success
                if not match_status:
                    verification_results['verification_success'] = False
            else:
                # Field not found in extracted data
                verification_results['fields'][field] = {
                    'application_value': app_value,
                    'extracted_value': None,
                    'match': False,
                    'confidence': 0
                }
                verification_results['verification_success'] = False
        
        return verification_results
    
    def generate_verification_report(self, verification_results, output_dir='reports'):
        """Generate a verification report with visualizations"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Create a timestamp for the report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(output_dir, f"verification_report_{timestamp}.html")
        
        # Calculate match statistics
        total_fields = len(verification_results['fields'])
        matched_fields = sum(1 for field in verification_results['fields'].values() if field['match'])
        match_rate = (matched_fields / total_fields) * 100 if total_fields > 0 else 0
        
        # Prepare data for visualization
        field_names = list(verification_results['fields'].keys())
        confidences = [field['confidence'] * 100 for field in verification_results['fields'].values()]
        match_status = ['Match' if field['match'] else 'Mismatch' for field in verification_results['fields'].values()]
        
        # Create a DataFrame for easier data handling
        report_data = pd.DataFrame({
            'Field': field_names,
            'Confidence': confidences,
            'Status': match_status,
            'Application Value': [field['application_value'] for field in verification_results['fields'].values()],
            'Extracted Value': [field['extracted_value'] for field in verification_results['fields'].values()]
        })
        
        # Generate HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Document Verification Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 10px; border-radius: 5px; margin-bottom: 20px; }}
                .overall {{ font-size: 18px; margin: 15px 0; }}
                .success {{ color: green; }}
                .failure {{ color: red; }}
                table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .match {{ background-color: #dff0d8; }}
                .mismatch {{ background-color: #f2dede; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Document Verification Report</h1>
                <p>Generated on: {verification_results['timestamp']}</p>
            </div>
            
            <div class="overall">
                <h2>Verification Result: 
                    <span class="{'success' if verification_results['verification_success'] else 'failure'}">
                        {'SUCCESS' if verification_results['verification_success'] else 'FAILURE'}
                    </span>
                </h2>
                <p>Overall Match Rate: {match_rate:.2f}% ({matched_fields}/{total_fields} fields matched)</p>
            </div>
            
            <h2>Field Verification Details</h2>
            <table>
                <tr>
                    <th>Field</th>
                    <th>Application Value</th>
                    <th>Extracted Value</th>
                    <th>Match Status</th>
                    <th>Confidence</th>
                </tr>
        """
        
        # Add rows for each field
        for field, details in verification_results['fields'].items():
            row_class = "match" if details['match'] else "mismatch"
            html_content += f"""
                <tr class="{row_class}">
                    <td>{field}</td>
                    <td>{details['application_value']}</td>
                    <td>{details['extracted_value'] if details['extracted_value'] else 'Not Found'}</td>
                    <td>{'✓ Match' if details['match'] else '✗ Mismatch'}</td>
                    <td>{details['confidence']*100:.2f}%</td>
                </tr>
            """
        
        html_content += """
            </table>
        </body>
        </html>
        """
        
        # Write the HTML report to file
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Verification report generated: {report_file}")
        return report_file

class DocumentVerificationSystem:
    def __init__(self, document_dir='documents', use_transformer=False):
        """
        Initialize the document verification system
        
        Args:
            document_dir (str): Directory to store uploaded documents
            use_transformer (bool): Whether to use transformer models for OCR
        """
        self.document_dir = document_dir
        self.processor = DocumentProcessor(use_transformer=use_transformer)
        
        # Create document directory if it doesn't exist
        if not os.path.exists(document_dir):
            os.makedirs(document_dir)
            
        logger.info("Document verification system initialized")
    
    def process_application(self, application_data, documents):
        """
        Process an application and verify documents
        
        Args:
            application_data (dict): Data from the application form
            documents (dict): Dictionary mapping document types to file paths
            
        Returns:
            dict: Verification results
        """
        verification_results = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'overall_result': True,
            'documents': {}
        }
        
        for doc_type, file_path in documents.items():
            logger.info(f"Processing {doc_type} document: {file_path}")
            
            # Extract information from document
            extracted_info, processing_time = self.processor.extract_information(file_path)
            
            if not extracted_info:
                logger.warning(f"Failed to extract information from {file_path}")
                verification_results['documents'][doc_type] = {
                    'status': 'failed',
                    'processing_time': processing_time,
                    'message': 'Failed to extract information'
                }
                verification_results['overall_result'] = False
                continue
            
            # Determine which fields to verify based on document type
            fields_to_verify = {}
            if doc_type == 'educational':
                fields_to_verify = {k: v for k, v in application_data.items() 
                                  if k in ['name', 'cgpa', 'percentage', 'degree', 'institution', 'year_of_passing']}
            elif doc_type == 'employment':
                fields_to_verify = {k: v for k, v in application_data.items() 
                                  if k in ['name', 'company', 'position', 'joining_date', 'relieving_date']}
            elif doc_type == 'identity':
                fields_to_verify = {k: v for k, v in application_data.items() 
                                  if k in ['name', 'date_of_birth']}
            else:
                # Default to verifying name and other common fields
                fields_to_verify = {k: v for k, v in application_data.items() 
                                  if k in ['name']}
            
            # Verify the document against application data
            doc_verification = self.processor.verify_application_data(extracted_info, fields_to_verify)
            
            # Add to overall results
            verification_results['documents'][doc_type] = {
                'status': 'verified',
                'processing_time': processing_time,
                'verification_result': doc_verification['verification_success'],
                'details': doc_verification
            }
            
            # Update overall result
            if not doc_verification['verification_success']:
                verification_results['overall_result'] = False
        
        return verification_results
    
    def generate_report(self, verification_results):
        """Generate an overall verification report"""
        # Create reports directory
        reports_dir = 'reports'
        if not os.path.exists(reports_dir):
            os.makedirs(reports_dir)
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(reports_dir, f"application_verification_{timestamp}.html")
        
        # Generate HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Application Verification Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 10px; border-radius: 5px; margin-bottom: 20px; }}
                .overall {{ font-size: 18px; margin: 15px 0; }}
                .success {{ color: green; }}
                .failure {{ color: red; }}
                .document {{ border: 1px solid #ddd; padding: 15px; margin-bottom: 20px; border-radius: 5px; }}
                h2 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .match {{ background-color: #dff0d8; }}
                .mismatch {{ background-color: #f2dede; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Application Verification Report</h1>
                <p>Generated on: {verification_results['timestamp']}</p>
            </div>
            
            <div class="overall">
                <h2>Overall Verification Result: 
                    <span class="{'success' if verification_results['overall_result'] else 'failure'}">
                        {'SUCCESS' if verification_results['overall_result'] else 'FAILURE'}
                    </span>
                </h2>
            </div>
        """
        
        # Add document details
        for doc_type, doc_result in verification_results['documents'].items():
            status_class = "success" if doc_result.get('verification_result', False) else "failure"
            html_content += f"""
            <div class="document">
            <h2>Document: {doc_type}</h2>
                <p>Processing Time: {doc_result['processing_time']:.2f} seconds</p>
                <p>Status: <span class="{status_class}">
                    {doc_result['status'].upper()} - {'MATCH' if doc_result.get('verification_result', False) else 'MISMATCH'}
                </span></p>
            """
            
            # Add field verification details if available
            if 'details' in doc_result and 'fields' in doc_result['details']:
                html_content += """
                <h3>Field Verification Details</h3>
                <table>
                    <tr>
                        <th>Field</th>
                        <th>Application Value</th>
                        <th>Extracted Value</th>
                        <th>Match Status</th>
                        <th>Confidence</th>
                    </tr>
                """
                
                for field, field_details in doc_result['details']['fields'].items():
                    row_class = "match" if field_details['match'] else "mismatch"
                    html_content += f"""
                    <tr class="{row_class}">
                        <td>{field}</td>
                        <td>{field_details['application_value']}</td>
                        <td>{field_details['extracted_value'] if field_details['extracted_value'] else 'Not Found'}</td>
                        <td>{'✓ Match' if field_details['match'] else '✗ Mismatch'}</td>
                        <td>{field_details['confidence']*100:.2f}%</td>
                    </tr>
                    """
                
                html_content += """
                </table>
                """
            
            html_content += """
            </div>
            """
        
        html_content += """
        </body>
        </html>
        """
        
        # Write the HTML report to file
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Application verification report generated: {report_file}")
        return report_file

# Web interface for the document verification system
from flask import Flask, request, jsonify, render_template, send_file
import werkzeug
import json
import threading

class DocumentVerificationAPI:
    def __init__(self, port=5000):
        """Initialize the API server"""
        self.app = Flask(__name__)
        self.port = port
        self.verification_system = DocumentVerificationSystem(document_dir='uploads', use_transformer=False)
        
        # Setup routes
        self.setup_routes()
        
        # Create necessary directories
        os.makedirs('uploads', exist_ok=True)
        os.makedirs('templates', exist_ok=True)
        os.makedirs('static', exist_ok=True)
        
        # Create HTML templates
        self.create_templates()
        
        logger.info("API server initialized")
    
    def create_templates(self):
        """Create HTML templates for the web interface"""
        # Create index.html
        index_html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Document Verification System</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f5f5;
                }
                .container {
                    max-width: 800px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 20px;
                    border-radius: 8px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                h1 {
                    color: #333;
                    text-align: center;
                }
                .form-group {
                    margin-bottom: 15px;
                }
                label {
                    display: block;
                    margin-bottom: 5px;
                    font-weight: bold;
                }
                input[type="text"], input[type="number"], select {
                    width: 100%;
                    padding: 8px;
                    border: 1px solid #ddd;
                    border-radius: 4px;
                    box-sizing: border-box;
                }
                .document-section {
                    border: 1px solid #eee;
                    padding: 15px;
                    margin-bottom: 15px;
                    border-radius: 4px;
                }
                .document-section h3 {
                    margin-top: 0;
                    color: #555;
                }
                .btn {
                    background-color: #4CAF50;
                    color: white;
                    padding: 10px 15px;
                    border: none;
                    border-radius: 4px;
                    cursor: pointer;
                    font-size: 16px;
                }
                .btn:hover {
                    background-color: #45a049;
                }
                .message {
                    padding: 10px;
                    margin: 10px 0;
                    border-radius: 4px;
                }
                .success {
                    background-color: #dff0d8;
                    color: #3c763d;
                }
                .error {
                    background-color: #f2dede;
                    color: #a94442;
                }
                .loading {
                    text-align: center;
                    display: none;
                }
                .spinner {
                    border: 4px solid rgba(0, 0, 0, 0.1);
                    width: 36px;
                    height: 36px;
                    border-radius: 50%;
                    border-left-color: #09f;
                    animation: spin 1s linear infinite;
                    display: inline-block;
                }
                @keyframes spin {
                    0% { transform: rotate(0deg); }
                    100% { transform: rotate(360deg); }
                }
                .result-section {
                    margin-top: 20px;
                    padding: 15px;
                    border: 1px solid #ddd;
                    border-radius: 4px;
                    background-color: #f9f9f9;
                    display: none;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Document Verification System</h1>
                
                <form id="verificationForm" enctype="multipart/form-data">
                    <h2>Personal Information</h2>
                    <div class="form-group">
                        <label for="name">Full Name</label>
                        <input type="text" id="name" name="name" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="email">Email</label>
                        <input type="text" id="email" name="email" required>
                    </div>
                    
                    <h2>Educational Information</h2>
                    <div class="form-group">
                        <label for="degree">Highest Degree</label>
                        <input type="text" id="degree" name="degree" placeholder="e.g., B.Tech, M.Tech, Ph.D">
                    </div>
                    
                    <div class="form-group">
                        <label for="institution">Institution</label>
                        <input type="text" id="institution" name="institution">
                    </div>
                    
                    <div class="form-group">
                        <label for="year_of_passing">Year of Passing</label>
                        <input type="text" id="year_of_passing" name="year_of_passing">
                    </div>
                    
                    <div class="form-group">
                        <label for="cgpa">CGPA</label>
                        <input type="text" id="cgpa" name="cgpa">
                    </div>
                    
                    <div class="form-group">
                        <label for="percentage">Percentage</label>
                        <input type="text" id="percentage" name="percentage">
                    </div>
                    
                    <h2>Employment Information</h2>
                    <div class="form-group">
                        <label for="company">Current/Last Company</label>
                        <input type="text" id="company" name="company">
                    </div>
                    
                    <div class="form-group">
                        <label for="position">Position</label>
                        <input type="text" id="position" name="position">
                    </div>
                    
                    <div class="form-group">
                        <label for="joining_date">Joining Date</label>
                        <input type="text" id="joining_date" name="joining_date" placeholder="DD/MM/YYYY">
                    </div>
                    
                    <div class="form-group">
                        <label for="relieving_date">Relieving Date (if applicable)</label>
                        <input type="text" id="relieving_date" name="relieving_date" placeholder="DD/MM/YYYY">
                    </div>
                    
                    <h2>Document Upload</h2>
                    
                    <div class="document-section">
                        <h3>Educational Certificate</h3>
                        <div class="form-group">
                            <label for="education_doc">Upload Degree Certificate/Marksheet</label>
                            <input type="file" id="education_doc" name="education_doc" accept=".pdf,.jpg,.jpeg,.png">
                        </div>
                    </div>
                    
                    <div class="document-section">
                        <h3>Experience Certificate</h3>
                        <div class="form-group">
                            <label for="experience_doc">Upload Experience Certificate</label>
                            <input type="file" id="experience_doc" name="experience_doc" accept=".pdf,.jpg,.jpeg,.png">
                        </div>
                    </div>
                    
                    <div class="form-group">
                        <button type="submit" class="btn">Verify Documents</button>
                    </div>
                </form>
                
                <div class="loading" id="loadingIndicator">
                    <div class="spinner"></div>
                    <p>Processing documents. This may take a moment...</p>
                </div>
                
                <div id="messageBox"></div>
                
                <div class="result-section" id="resultSection">
                    <h2>Verification Results</h2>
                    <div id="resultContent"></div>
                    <div id="reportLink"></div>
                </div>
            </div>
            
            <script>
                document.getElementById('verificationForm').addEventListener('submit', function(e) {
                    e.preventDefault();
                    
                    // Show loading indicator
                    document.getElementById('loadingIndicator').style.display = 'block';
                    document.getElementById('messageBox').innerHTML = '';
                    document.getElementById('resultSection').style.display = 'none';
                    
                    // Create FormData object
                    const formData = new FormData(this);
                    
                    // Send the form data to the server
                    fetch('/api/verify', {
                        method: 'POST',
                        body: formData
                    })
                    .then(response => response.json())
                    .then(data => {
                        // Hide loading indicator
                        document.getElementById('loadingIndicator').style.display = 'none';
                        
                        if (data.success) {
                            // Show success message
                            document.getElementById('messageBox').innerHTML = `
                                <div class="message success">
                                    <p>${data.message}</p>
                                </div>
                            `;
                            
                            // Show results
                            document.getElementById('resultSection').style.display = 'block';
                            
                            // Format the verification results
                            let resultHtml = `<p><strong>Overall Result:</strong> ${data.result.overall_result ? 'PASS' : 'FAIL'}</p>`;
                            
                            // Display document results
                            resultHtml += '<h3>Document Verification Results</h3>';
                            
                            for (const [docType, docResult] of Object.entries(data.result.documents)) {
                                resultHtml += `
                                    <div class="document-section">
                                        <h4>${docType.charAt(0).toUpperCase() + docType.slice(1)} Document</h4>
                                        <p><strong>Status:</strong> ${docResult.status.toUpperCase()}</p>
                                        <p><strong>Processing Time:</strong> ${docResult.processing_time.toFixed(2)} seconds</p>
                                        <p><strong>Verification Result:</strong> ${docResult.verification_result ? 'MATCH' : 'MISMATCH'}</p>
                                    </div>
                                `;
                            }
                            
                            document.getElementById('resultContent').innerHTML = resultHtml;
                            
                            // Add link to the full report
                            document.getElementById('reportLink').innerHTML = `
                                <p><a href="${data.report_url}" target="_blank" class="btn">View Full Report</a></p>
                            `;
                        } else {
                            // Show error message
                            document.getElementById('messageBox').innerHTML = `
                                <div class="message error">
                                    <p>${data.message}</p>
                                </div>
                            `;
                        }
                    })
                    .catch(error => {
                        // Hide loading indicator
                        document.getElementById('loadingIndicator').style.display = 'none';
                        
                        // Show error message
                        document.getElementById('messageBox').innerHTML = `
                            <div class="message error">
                                <p>An error occurred during verification. Please try again.</p>
                            </div>
                        `;
                        console.error('Error:', error);
                    });
                });
            </script>
        </body>
        </html>
        """
        
        # Write the template to file
        with open('templates/index.html', 'w', encoding='utf-8') as f:
            f.write(index_html)
        
        logger.info("Created HTML templates for web interface")
    
    def setup_routes(self):
        """Set up the API routes"""
        
        @self.app.route('/')
        def home():
            return render_template('index.html')
        
        @self.app.route('/api/verify', methods=['POST'])
        def verify_documents():
            try:
                # Get form data
                form_data = request.form.to_dict()
                
                # Process uploaded files
                documents = {}
                
                # Handle educational document
                if 'education_doc' in request.files:
                    edu_file = request.files['education_doc']
                    if edu_file.filename != '':
                        filename = werkzeug.utils.secure_filename(edu_file.filename)
                        file_path = os.path.join('uploads', filename)
                        edu_file.save(file_path)
                        documents['educational'] = file_path
                
                # Handle experience document
                if 'experience_doc' in request.files:
                    exp_file = request.files['experience_doc']
                    if exp_file.filename != '':
                        filename = werkzeug.utils.secure_filename(exp_file.filename)
                        file_path = os.path.join('uploads', filename)
                        exp_file.save(file_path)
                        documents['employment'] = file_path
                
                # Check if any documents were uploaded
                if not documents:
                    return jsonify({
                        'success': False,
                        'message': 'No documents uploaded. Please upload at least one document.'
                    })
                
                # Process the application
                verification_results = self.verification_system.process_application(form_data, documents)
                
                # Generate report
                report_file = self.verification_system.generate_report(verification_results)
                report_url = f"/reports/{os.path.basename(report_file)}"
                
                return jsonify({
                    'success': True,
                    'message': 'Document verification completed.',
                    'result': verification_results,
                    'report_url': report_url
                })
                
            except Exception as e:
                logger.error(f"Error processing verification request: {e}")
                return jsonify({
                    'success': False,
                    'message': f'Error processing verification request: {str(e)}'
                })
        
        @self.app.route('/reports/<filename>')
        def report(filename):
            return send_file(os.path.join('reports', filename))
    
    def start(self):
        """Start the API server"""
        logger.info(f"Starting API server on port {self.port}")
        self.app.run(host='0.0.0.0', port=self.port, debug=True)
    
    def start_in_thread(self):
        """Start the API server in a separate thread"""
        thread = threading.Thread(target=self.start)
        thread.daemon = True
        thread.start()
        return thread

def main():
    """Main function to start the document verification system"""
    try:
        # Print welcome message
        print("="*80)
        print("Document Verification System")
        print("="*80)
        print("Starting the system...")
        
        # Create API server
        api_server = DocumentVerificationAPI(port=5000)
        
        # Start the server
        print("Starting web interface on http://localhost:5000/")
        print("Press Ctrl+C to exit")
        
        api_server.start()
        
    except KeyboardInterrupt:
        print("\nExiting the system...")
        
    except Exception as e:
        print(f"Error starting the system: {e}")

if __name__ == "__main__":
    main()