#!/usr/bin/env python3

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    print("🧪 Testing imports...")
    
    try:
        from src.text_preprocessor import TextPreprocessor
        print("✅ TextPreprocessor imported successfully")
        
        from src.sentiment_analyzer import SentimentAnalyzer
        print("✅ SentimentAnalyzer imported successfully")
        
        from src.complaint_classifier import ComplaintClassifier
        print("✅ ComplaintClassifier imported successfully")
        
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_components():
    print("\n🧪 Testing component initialization...")
    
    try:
        from src.text_preprocessor import TextPreprocessor
        from src.sentiment_analyzer import SentimentAnalyzer
        from src.complaint_classifier import ComplaintClassifier
        
        text_processor = TextPreprocessor()
        print("✅ TextPreprocessor initialized")
        
        sentiment_analyzer = SentimentAnalyzer()
        print("✅ SentimentAnalyzer initialized")
        
        complaint_classifier = ComplaintClassifier()
        print("✅ ComplaintClassifier initialized")
        
        return text_processor, sentiment_analyzer, complaint_classifier
    except Exception as e:
        print(f"❌ Initialization error: {e}")
        return None, None, None

def test_analysis():
    print("\n🧪 Testing analysis pipeline...")
    
    text_processor, sentiment_analyzer, complaint_classifier = test_components()
    
    if not all([text_processor, sentiment_analyzer, complaint_classifier]):
        print("❌ Cannot test analysis - components not initialized")
        return False
    
    test_text = "This product is amazing! Fast delivery and great quality."
    
    try:
        processed_result = text_processor.preprocess_pipeline(test_text)
        print("✅ Text preprocessing works")
        
        sentiment_result = sentiment_analyzer.comprehensive_sentiment_analysis(test_text)
        print(f"✅ Sentiment analysis works - Result: {sentiment_result['overall_sentiment']}")
        
        if sentiment_result['overall_sentiment'] == 'negative':
            classification_result = complaint_classifier.classify_complaint(test_text)
            print("✅ Complaint classification works")
        else:
            print("✅ Complaint classification skipped (positive sentiment)")
        
        return True
    except Exception as e:
        print(f"❌ Analysis error: {e}")
        return False

def main():
    print("🚀 Testing NLP Sentiment Analysis Web App Components")
    print("=" * 60)
    
    if not test_imports():
        print("\n❌ Import test failed. Please run: python setup_nlp.py")
        return
    
    if test_analysis():
        print("\n✅ All tests passed! Web app should work correctly.")
        print("🌐 You can now run: python web_app.py")
    else:
        print("\n❌ Analysis test failed. Please run: python setup_nlp.py")

if __name__ == "__main__":
    main()
