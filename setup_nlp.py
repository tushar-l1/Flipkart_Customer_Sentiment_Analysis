#!/usr/bin/env python3

import nltk
import ssl
import subprocess
import sys

def download_nltk_data():
    print("📥 Downloading NLTK data...")
    
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    nltk_downloads = [
        'punkt',
        'stopwords', 
        'wordnet',
        'vader_lexicon',
        'averaged_perceptron_tagger',
        'omw-1.4'
    ]
    
    for item in nltk_downloads:
        try:
            print(f"  Downloading {item}...")
            nltk.download(item, quiet=True)
        except Exception as e:
            print(f"  ⚠️  Warning: Could not download {item}: {e}")
    
    print("✅ NLTK data download completed!")

def download_spacy_model():
    print("📥 Downloading spaCy English model...")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "spacy", "download", "en_core_web_sm"
        ])
        print("✅ spaCy model download completed!")
    except subprocess.CalledProcessError as e:
        print(f"⚠️  Warning: Could not download spaCy model: {e}")
        print("   You can manually install it with: python -m spacy download en_core_web_sm")

def setup_textblob():
    print("📥 Setting up TextBlob...")
    
    try:
        import textblob
        textblob.TextBlob("test").sentiment
        print("✅ TextBlob setup completed!")
    except Exception as e:
        print(f"⚠️  Warning: TextBlob setup issue: {e}")

def main():
    print("🚀 Setting up NLP Sentiment Analysis Environment...")
    print("=" * 60)
    
    download_nltk_data()
    print()
    
    setup_textblob()
    print()
    
    download_spacy_model()
    print()
    
    print("=" * 60)
    print("✅ Setup completed! You're ready to run the sentiment analysis system.")
    print("🎯 Next steps:")
    print("   1. Run: python main.py")
    print("   2. Or run: python demo.py for a complete demonstration")

if __name__ == "__main__":
    main()
