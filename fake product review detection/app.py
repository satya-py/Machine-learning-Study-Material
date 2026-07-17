import flask
from flask import Flask, render_template, request, jsonify, redirect, url_for
import joblib
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import cv2
import numpy as np
from pyzbar import pyzbar
from PIL import Image
import io
import base64
import os
from werkzeug.utils import secure_filename
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
import json
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Model paths
TEXT_MODEL_PATH = Path("models/text_classifier.joblib")
BEHAVIORAL_MODEL_PATH = Path("models/behavioral_classifier.joblib")
FUSION_MODEL_PATH = Path("models/fusion_classifier.joblib")
TFIDF_VECTORIZER_PATH = Path("models/tfidf_vectorizer.joblib")

# Global models
_text_model = None
_behavioral_model = None
_fusion_model = None
_tfidf_vectorizer = None
_sentiment_analyzer = SentimentIntensityAnalyzer()


# ============ MODEL LOADING FUNCTIONS ============

def get_text_model():
    global _text_model
    if _text_model is None:
        if TEXT_MODEL_PATH.exists():
            _text_model = joblib.load(TEXT_MODEL_PATH)
        else:
            # Create a simple default model if not exists
            _text_model = create_default_text_model()
    return _text_model

def get_tfidf_vectorizer():
    global _tfidf_vectorizer
    if _tfidf_vectorizer is None:
        if TFIDF_VECTORIZER_PATH.exists():
            _tfidf_vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
        else:
            _tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    return _tfidf_vectorizer

def get_behavioral_model():
    global _behavioral_model
    if _behavioral_model is None:
        if BEHAVIORAL_MODEL_PATH.exists():
            _behavioral_model = joblib.load(BEHAVIORAL_MODEL_PATH)
        else:
            _behavioral_model = create_default_behavioral_model()
    return _behavioral_model

def get_fusion_model():
    global _fusion_model
    if _fusion_model is None:
        if FUSION_MODEL_PATH.exists():
            _fusion_model = joblib.load(FUSION_MODEL_PATH)
        else:
            _fusion_model = create_default_fusion_model()
    return _fusion_model

# ============ TEXT ANALYSIS FUNCTIONS ============

def extract_text_features(text):
    """Extract comprehensive text features for review analysis"""
    # Basic text stats
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    
    # Sentiment features using TextBlob and VADER
    blob = TextBlob(text)
    textblob_polarity = blob.sentiment.polarity
    textblob_subjectivity = blob.sentiment.subjectivity
    
    vader_scores = _sentiment_analyzer.polarity_scores(text)
    
    # Text diversity and repetition
    unique_words = len(set(word.lower() for word in words))
    diversity_ratio = unique_words / max(word_count, 1)
    
    # Count repeated phrases (potential spam indicator)
    bigrams = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
    trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
    
    bigram_repetition = 1 - len(set(bigrams)) / max(len(bigrams), 1)
    trigram_repetition = 1 - len(set(trigrams)) / max(len(trigrams), 1)
    
    # Excessive punctuation/capitalization (spam indicators)
    exclamation_ratio = text.count('!') / max(char_count, 1)
    caps_ratio = sum(1 for c in text if c.isupper()) / max(char_count, 1)
    
    return {
        'word_count': word_count,
        'char_count': char_count,
        'textblob_polarity': textblob_polarity,
        'textblob_subjectivity': textblob_subjectivity,
        'vader_pos': vader_scores['pos'],
        'vader_neu': vader_scores['neu'],
        'vader_neg': vader_scores['neg'],
        'vader_compound': vader_scores['compound'],
        'diversity_ratio': diversity_ratio,
        'bigram_repetition': bigram_repetition,
        'trigram_repetition': trigram_repetition,
        'exclamation_ratio': exclamation_ratio,
        'caps_ratio': caps_ratio
    }

def predict_review_authenticity(text):
    """Predict if a review is authentic or fake"""
    features = extract_text_features(text)
    feature_vector = np.array(list(features.values())).reshape(1, -1)
    
    model = get_text_model()
    try:
        prediction = model.predict(feature_vector)[0]
        probability = model.predict_proba(feature_vector)[0]
        confidence = max(probability)
        
        spam_score = probability[1] if len(probability) > 1 else 0.5
        
        return {
            'prediction': 'Fake' if prediction == 1 else 'Authentic',
            'spam_score': float(spam_score),
            'confidence': float(confidence),
            'features': features,
            'explanation': generate_text_explanation(features, spam_score)
        }
    except Exception as e:
        # Fallback heuristic scoring
        spam_score = calculate_heuristic_spam_score(features)
        return {
            'prediction': 'Fake' if spam_score > 0.5 else 'Authentic',
            'spam_score': spam_score,
            'confidence': 0.6,
            'features': features,
            'explanation': generate_text_explanation(features, spam_score)
        }

def calculate_heuristic_spam_score(features):
    """Calculate spam score using heuristics"""
    score = 0.0
    
    # High repetition indicates spam
    if features['bigram_repetition'] > 0.3:
        score += 0.2
    if features['trigram_repetition'] > 0.2:
        score += 0.2
    
    # Extremely positive or negative sentiment might indicate fake reviews
    if abs(features['vader_compound']) > 0.8:
        score += 0.15
    
    # Very low diversity suggests repetitive/bot text
    if features['diversity_ratio'] < 0.4:
        score += 0.15
    
    # Excessive punctuation/caps
    if features['exclamation_ratio'] > 0.02 or features['caps_ratio'] > 0.15:
        score += 0.1
    
    # Very short reviews might be low quality
    if features['word_count'] < 10:
        score += 0.1
    
    # Very long reviews might be artificially inflated
    if features['word_count'] > 200:
        score += 0.1
        
    return min(score, 1.0)

def generate_text_explanation(features, spam_score):
    """Generate human-readable explanation for text analysis"""
    explanations = []
    
    if spam_score > 0.7:
        explanations.append("High spam probability detected")
    elif spam_score > 0.4:
        explanations.append("Moderate spam indicators found")
    else:
        explanations.append("Review appears authentic")
    
    if features['bigram_repetition'] > 0.3:
        explanations.append("High repetition in phrases detected")
    
    if features['diversity_ratio'] < 0.4:
        explanations.append("Low word diversity suggests automated text")
    
    if abs(features['vader_compound']) > 0.8:
        explanations.append("Extremely strong sentiment detected")
    
    if features['exclamation_ratio'] > 0.02:
        explanations.append("Excessive punctuation usage")
        
    return " • ".join(explanations)

# ============ VISUAL AUTHENTICITY FUNCTIONS ============

def detect_barcode(image_path):
    """Detect and decode barcodes/QR codes in product image"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {'found': False, 'message': 'Could not load image'}
        
        # Convert to RGB for pyzbar
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect barcodes
        barcodes = pyzbar.decode(rgb_image)
        
        results = []
        for barcode in barcodes:
            barcode_data = barcode.data.decode('utf-8')
            barcode_type = barcode.type
            results.append({
                'data': barcode_data,
                'type': barcode_type,
                'bbox': barcode.rect
            })
        
        return {
            'found': len(results) > 0,
            'count': len(results),
            'barcodes': results,
            'message': f'Found {len(results)} barcode(s)' if results else 'No barcodes detected'
        }
    except Exception as e:
        return {'found': False, 'message': f'Error processing image: {str(e)}'}

def match_logo_template(image_path, template_path='templates/sample_logo.png'):
    """Match company logo using template matching"""
    try:
        # Read main image and template
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        
        # Create a sample template if it doesn't exist
        if not os.path.exists(template_path):
            # Create a simple template (in real scenario, use actual brand logos)
            template = np.ones((50, 100, 3), dtype=np.uint8) * 128
            cv2.putText(template, 'LOGO', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            os.makedirs(os.path.dirname(template_path), exist_ok=True)
            cv2.imwrite(template_path, template)
            
        template = cv2.imread(template_path, cv2.IMREAD_COLOR)
        
        if image is None or template is None:
            return {'match_score': 0.0, 'message': 'Could not load images'}
        
        # Convert to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        
        # Template matching
        result = cv2.matchTemplate(gray_image, gray_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        return {
            'match_score': float(max_val),
            'location': max_loc,
            'message': f'Logo match confidence: {max_val:.2%}'
        }
    except Exception as e:
        return {'match_score': 0.0, 'message': f'Error matching logo: {str(e)}'}

def detect_government_marks(image_path):
    """Detect ISI/BIS government certification marks"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {'found': False, 'message': 'Could not load image'}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Look for circular/oval shapes (typical for ISI/BIS marks)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                 param1=50, param2=30, minRadius=10, maxRadius=100)
        
        government_marks_count = 0
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            government_marks_count = len(circles)
        
        # Additional contour detection for rectangular marks
        contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rectangular_marks = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < 5000:  # Filter by area
                approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                if len(approx) == 4:  # Rectangular shape
                    rectangular_marks += 1
        
        total_marks = government_marks_count + min(rectangular_marks, 3)  # Limit false positives
        
        return {
            'found': total_marks > 0,
            'circular_marks': government_marks_count,
            'rectangular_marks': rectangular_marks,
            'total_marks': total_marks,
            'message': f'Found {total_marks} potential government marks'
        }
    except Exception as e:
        return {'found': False, 'message': f'Error detecting marks: {str(e)}'}

def calculate_visual_authenticity_score(image_path):
    """Calculate overall visual authenticity score"""
    barcode_result = detect_barcode(image_path)
    logo_result = match_logo_template(image_path)
    marks_result = detect_government_marks(image_path)
    
    # Calculate weighted score
    score = 0.0
    
    # Barcode presence (30% weight)
    if barcode_result['found']:
        score += 0.3
    
    # Logo matching (40% weight)
    logo_score = min(logo_result['match_score'], 1.0)
    score += 0.4 * logo_score
    
    # Government marks (30% weight)
    if marks_result['found']:
        # Scale based on number of marks found
        marks_score = min(marks_result['total_marks'] / 3.0, 1.0)
        score += 0.3 * marks_score
    
    explanation = []
    if barcode_result['found']:
        explanation.append(f"Barcode detected: {barcode_result['message']}")
    else:
        explanation.append("No barcode found")
        
    explanation.append(logo_result['message'])
    explanation.append(marks_result['message'])
    
    return {
        'authenticity_score': float(score),
        'prediction': 'Authentic' if score > 0.5 else 'Suspicious',
        'barcode_info': barcode_result,
        'logo_info': logo_result,
        'marks_info': marks_result,
        'explanation': ' • '.join(explanation)
    }

# ============ BEHAVIORAL ANALYSIS FUNCTIONS ============

def extract_behavioral_features(reviewer_data):
    """Extract behavioral features from reviewer history"""
    # Sample behavioral features (in real scenario, get from database)
    return {
        'account_age_days': reviewer_data.get('account_age_days', 30),
        'total_reviews': reviewer_data.get('total_reviews', 5),
        'reviews_per_day': reviewer_data.get('reviews_per_day', 0.1),
        'rating_variance': reviewer_data.get('rating_variance', 1.2),
        'avg_rating': reviewer_data.get('avg_rating', 4.0),
        'review_length_variance': reviewer_data.get('review_length_variance', 50),
        'verified_purchases_ratio': reviewer_data.get('verified_purchases_ratio', 0.8),
        'helpful_votes_ratio': reviewer_data.get('helpful_votes_ratio', 0.3)
    }

def calculate_behavioral_anomaly_score(behavioral_features):
    """Calculate behavioral anomaly score using heuristics"""
    anomaly_score = 0.0
    
    # New accounts with many reviews
    if behavioral_features['account_age_days'] < 30 and behavioral_features['total_reviews'] > 20:
        anomaly_score += 0.3
    
    # Too many reviews per day
    if behavioral_features['reviews_per_day'] > 5:
        anomaly_score += 0.2
    
    # Low rating variance (always gives same rating)
    if behavioral_features['rating_variance'] < 0.5:
        anomaly_score += 0.15
    
    # Low verified purchases ratio
    if behavioral_features['verified_purchases_ratio'] < 0.5:
        anomaly_score += 0.15
    
    # Low helpful votes (other users don't find reviews helpful)
    if behavioral_features['helpful_votes_ratio'] < 0.1:
        anomaly_score += 0.1
    
    # Extreme ratings only
    if behavioral_features['avg_rating'] < 2 or behavioral_features['avg_rating'] > 4.5:
        anomaly_score += 0.1
    
    return min(anomaly_score, 1.0)

# ============ WEB SCRAPING FUNCTIONS ============

def extract_reviews_from_html(url: str) -> list[str]:
    """Enhanced review extraction with better error handling"""
    try:
        resp = requests.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127 Safari/537.36"
        })
        resp.raise_for_status()
    except Exception:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")

    # Enhanced selectors for different e-commerce sites
    candidates = []
    selectors = [
        # Amazon selectors
        "[data-hook='review-body']",
        ".a-size-base.review-text",
        "[data-hook='review-body'] span",
        
        # General e-commerce selectors
        ".review-text",
        ".review-content",
        ".review-description",
        ".ugc",
        "[itemprop='reviewBody']",
        "[itemprop='description']",
        
        # Fallback selectors
        "[class*='review']",
        "[class*='comment']",
        "p"
    ]
    
    for css in selectors:
        for el in soup.select(css):
            text = el.get_text(separator=" ", strip=True)
            if text and len(text.split()) >= 5 and len(text) > 20:
                candidates.append(text)

    # Clean and deduplicate
    seen = set()
    unique = []
    for c in candidates:
        # Clean text
        cleaned = re.sub(r'\s+', ' ', c.strip())
        key = cleaned.lower()
        if key not in seen and len(cleaned) > 20:
            seen.add(key)
            unique.append(cleaned)
        if len(unique) >= 30:  # Get more reviews for better analysis
            break

    return unique

# ============ DEFAULT MODEL CREATORS ============

def create_default_text_model():
    """Create a simple default text classification model"""
    # This is a placeholder - in production, train with real data
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Create some dummy training data
    X_dummy = np.random.rand(100, 13)  # 13 features from extract_text_features
    y_dummy = np.random.choice([0, 1], 100)
    
    model.fit(X_dummy, y_dummy)
    return model

def create_default_behavioral_model():
    """Create a simple default behavioral model"""
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    X_dummy = np.random.rand(50, 8)  # 8 behavioral features
    y_dummy = np.random.choice([0, 1], 50)
    model.fit(X_dummy, y_dummy)
    return model

def create_default_fusion_model():
    """Create a simple fusion model for combining scores"""
    model = LogisticRegression(random_state=42)
    X_dummy = np.random.rand(50, 3)  # text_score, behavioral_score, visual_score
    y_dummy = np.random.choice([0, 1], 50)
    model.fit(X_dummy, y_dummy)
    return model

# ============ FLASK ROUTES ============

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze-reviews", methods=["GET", "POST"])
def analyze_reviews():
    """Route for analyzing product reviews from URL or text input"""
    if request.method == "GET":
        return render_template("analyze_reviews.html")
    
    results = None
    error = None
    
    try:
        url = request.form.get("url", "").strip()
        text = request.form.get("review", "").strip()
        
        if url:
            # Analyze reviews from URL
            reviews = extract_reviews_from_html(url)
            if not reviews:
                error = "Could not extract reviews from this URL. Please try another page or paste text directly."
            else:
                # Analyze each review
                review_results = []
                spam_scores = []
                
                for i, review in enumerate(reviews[:10]):  # Analyze first 10 reviews
                    result = predict_review_authenticity(review)
                    review_results.append({
                        'review_text': review[:200] + '...' if len(review) > 200 else review,
                        'full_text': review,
                        'result': result
                    })
                    spam_scores.append(result['spam_score'])
                
                # Calculate overall statistics
                avg_spam_score = np.mean(spam_scores)
                fake_count = sum(1 for score in spam_scores if score > 0.5)
                
                results = {
                    'type': 'url_analysis',
                    'url': url,
                    'total_reviews': len(reviews),
                    'analyzed_reviews': len(review_results),
                    'average_spam_score': avg_spam_score,
                    'fake_reviews_count': fake_count,
                    'authentic_reviews_count': len(review_results) - fake_count,
                    'overall_verdict': 'Suspicious Product' if avg_spam_score > 0.6 else 'Trustworthy Product',
                    'review_details': review_results
                }
                
        elif text:
            # Analyze single review text
            result = predict_review_authenticity(text)
            results = {
                'type': 'single_review',
                'review_text': text,
                'result': result
            }
        else:
            error = "Please provide either a product URL or review text to analyze."
            
    except Exception as e:
        error = f"An error occurred during analysis: {str(e)}"
    
    return render_template("analyze_reviews.html", results=results, error=error)

@app.route("/verify-product", methods=["GET", "POST"])
def verify_product():
    """Route for product image authenticity verification"""
    if request.method == "GET":
        return render_template("verify_product.html")
    
    results = None
    error = None
    
    try:
        if 'product_image' not in request.files:
            error = "Please upload a product image."
        else:
            file = request.files['product_image']
            if file.filename == '':
                error = "No file selected."
            elif file and allowed_file(file.filename):
                # Save uploaded file
                filename = secure_filename(file.filename)
                timestamp = str(int(pd.Timestamp.now().timestamp()))
                filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Analyze the image
                visual_result = calculate_visual_authenticity_score(filepath)
                
                # Clean up uploaded file
                os.remove(filepath)
                
                results = {
                    'visual_analysis': visual_result,
                    'uploaded_filename': file.filename
                }
            else:
                error = "Invalid file type. Please upload an image file (JPG, PNG, GIF, BMP)."
                
    except Exception as e:
        error = f"An error occurred during image analysis: {str(e)}"
    
    return render_template("verify_product.html", results=results, error=error)

@app.route("/comprehensive-analysis", methods=["GET", "POST"])
def comprehensive_analysis():
    """Route for comprehensive analysis combining all features"""
    if request.method == "GET":
        return render_template("comprehensive_analysis.html")
    
    results = None
    error = None
    
    try:
        # Get inputs
        url = request.form.get("url", "").strip()
        reviewer_age = int(request.form.get("reviewer_age", 30))
        total_reviews = int(request.form.get("total_reviews", 5))
        avg_rating = float(request.form.get("avg_rating", 4.0))
        
        # Text analysis
        text_score = 0.5  # Default
        text_details = None
        
        if url:
            reviews = extract_reviews_from_html(url)
            if reviews:
                spam_scores = []
                for review in reviews[:5]:  # Analyze first 5 reviews
                    result = predict_review_authenticity(review)
                    spam_scores.append(result['spam_score'])
                text_score = np.mean(spam_scores)
                text_details = f"Analyzed {len(spam_scores)} reviews"
        
        # Behavioral analysis
        behavioral_data = {
            'account_age_days': reviewer_age,
            'total_reviews': total_reviews,
            'reviews_per_day': total_reviews / max(reviewer_age, 1),
            'avg_rating': avg_rating,
            'rating_variance': abs(avg_rating - 3.0),  # Simplified
            'verified_purchases_ratio': 0.7,  # Default
            'helpful_votes_ratio': 0.4  # Default
        }
        
        behavioral_features = extract_behavioral_features(behavioral_data)
        behavioral_score = calculate_behavioral_anomaly_score(behavioral_features)
        
        # Visual analysis (if image uploaded)
        visual_score = 0.5  # Default
        visual_details = "No image uploaded"
        
        if 'product_image' in request.files and request.files['product_image'].filename:
            file = request.files['product_image']
            if allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = str(int(pd.Timestamp.now().timestamp()))
                filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                visual_result = calculate_visual_authenticity_score(filepath)
                visual_score = visual_result['authenticity_score']
                visual_details = visual_result['explanation']
                
                os.remove(filepath)
        
        # Fusion analysis
        final_trust_score = (
            0.4 * (1 - text_score) +  # Convert spam score to trust score
            0.3 * (1 - behavioral_score) +  # Convert anomaly score to trust score
            0.3 * visual_score
        )
        
        # Generate overall verdict
        if final_trust_score > 0.7:
            verdict = "HIGHLY TRUSTWORTHY"
            verdict_color = "success"
        elif final_trust_score > 0.5:
            verdict = "MODERATELY TRUSTWORTHY"
            verdict_color = "warning"
        else:
            verdict = "SUSPICIOUS - PROCEED WITH CAUTION"
            verdict_color = "danger"
        
        results = {
            'final_trust_score': final_trust_score,
            'verdict': verdict,
            'verdict_color': verdict_color,
            'text_analysis': {
                'spam_score': text_score,
                'trust_contribution': 0.4 * (1 - text_score),
                'details': text_details or "No reviews analyzed"
            },
            'behavioral_analysis': {
                'anomaly_score': behavioral_score,
                'trust_contribution': 0.3 * (1 - behavioral_score),
                'features': behavioral_features
            },
            'visual_analysis': {
                'authenticity_score': visual_score,
                'trust_contribution': 0.3 * visual_score,
                'details': visual_details
            }
        }
        
    except Exception as e:
        error = f"An error occurred during comprehensive analysis: {str(e)}"
    
    return render_template("comprehensive_analysis.html", results=results, error=error)

# ============ API ENDPOINTS ============

@app.route("/api/predict/review", methods=["POST"])
def api_predict_review():
    """API endpoint for review prediction"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'Text is required'}), 400
        
        result = predict_review_authenticity(text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/api/verify/product", methods=["POST"])
def api_verify_product():
    """API endpoint for product image verification"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'Image file is required'}), 400
        
        file = request.files['image']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save and analyze image
        filename = secure_filename(file.filename)
        timestamp = str(int(pd.Timestamp.now().timestamp()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        result = calculate_visual_authenticity_score(filepath)
        
        # Clean up
        os.remove(filepath)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/api/fusion/score", methods=["POST"])
def api_fusion_score():
    """API endpoint for comprehensive fusion analysis"""
    try:
        data = request.get_json()
        
        text_score = data.get('text_score', 0.5)
        behavioral_score = data.get('behavioral_score', 0.5)
        visual_score = data.get('visual_score', 0.5)
        
        final_score = (
            0.4 * (1 - text_score) +
            0.3 * (1 - behavioral_score) +
            0.3 * visual_score
        )
        
        return jsonify({
            'final_trust_score': final_score,
            'verdict': 'Trustworthy' if final_score > 0.5 else 'Suspicious',
            'components': {
                'text_contribution': 0.4 * (1 - text_score),
                'behavioral_contribution': 0.3 * (1 - behavioral_score),
                'visual_contribution': 0.3 * visual_score
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============ UTILITY FUNCTIONS ============

def allowed_file(filename):
    """Check if uploaded file is allowed"""
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

# ============ MAIN APPLICATION ============

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
