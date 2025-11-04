from flask import Flask, render_template, request
import sys
import os

# Add the current directory to Python path to import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)

# Initialize components with error handling
try:
    # Import our existing sentiment analysis components
    from src.text_preprocessor import TextPreprocessor
    from src.sentiment_analyzer import SentimentAnalyzer
    from src.complaint_classifier import ComplaintClassifier
    
    # Initialize our existing components (same as main.py)
    text_processor = TextPreprocessor()
    sentiment_analyzer = SentimentAnalyzer()
    complaint_classifier = ComplaintClassifier()
    
    SYSTEM_READY = True
    SYSTEM_ERROR = None
    
except Exception as e:
    SYSTEM_READY = False
    SYSTEM_ERROR = str(e)
    print(f"❌ System initialization error: {e}")
    print("💡 Please run: python setup_nlp.py")
    print("💡 Then run: pip install -r requirements.txt")

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    
    # Check if system is ready
    if not SYSTEM_READY:
        result = {
            'overall_sentiment': 'error',
            'confidence': 0,
            'error_message': f"System not ready: {SYSTEM_ERROR}. Please run 'python setup_nlp.py' first."
        }
        return render_template('index.html', result=result)
    
    if request.method == 'POST':
        review_text = request.form.get('review_text', '').strip()
        
        if review_text:
            try:
                # Use the exact same analysis process as main.py
                
                # Step 1: Preprocess text
                processed_result = text_processor.preprocess_pipeline(review_text)
                
                # Step 2: Analyze sentiment
                sentiment_result = sentiment_analyzer.comprehensive_sentiment_analysis(review_text)
                
                # Step 3: Classify complaint (if negative)
                classification_result = None
                if sentiment_result['overall_sentiment'] == 'negative':
                    classification_result = complaint_classifier.classify_complaint(review_text)
                
                # Prepare result for template
                result = {
                    'overall_sentiment': sentiment_result['overall_sentiment'],
                    'confidence': sentiment_result['confidence'],
                    'textblob_analysis': sentiment_result.get('textblob_analysis'),
                    'vader_analysis': sentiment_result.get('vader_analysis'),
                    'classification': classification_result
                }
                
            except Exception as e:
                result = {
                    'overall_sentiment': 'error',
                    'confidence': 0,
                    'error_message': f"Analysis error: {str(e)}. Try running 'python setup_nlp.py' if you see NLTK data errors."
                }
    
    return render_template('index.html', result=result)

if __name__ == '__main__':
    print("🚀 Starting Indian E-commerce Sentiment Analysis Web App...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)