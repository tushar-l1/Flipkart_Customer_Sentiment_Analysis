import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from textblob import TextBlob
import spacy
from typing import List, Dict, Tuple

class TextPreprocessor:
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Keep sentiment words that are important for analysis
        self.keep_words = {
            'not', 'no', 'never', 'nothing', 'nowhere', 'neither', 'nobody', 'none',
            'very', 'really', 'extremely', 'totally', 'completely', 'absolutely',
            'terrible', 'awful', 'horrible', 'excellent', 'amazing', 'fantastic',
            'urgent', 'critical', 'emergency', 'asap', 'immediately', 'quickly'
        }
        
        self.stop_words = self.stop_words - self.keep_words
        
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("⚠️  spaCy model not found. Some features will be limited.")
            self.nlp = None
    
    def clean_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '[URL]', text)
        text = re.sub(r'\S+@\S+', '[EMAIL]', text)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        
        # Handle common contractions for better sentiment analysis
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will",
            "'d": " would", "'m": " am", "it's": "it is",
            "that's": "that is", "what's": "what is"
        }
        
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize_text(self, text: str) -> List[str]:
        text = self.clean_text(text)
        tokens = word_tokenize(text)
        
        # Remove punctuation but keep emoticons and special characters that matter
        filtered_tokens = []
        for token in tokens:
            # Keep tokens that are not just punctuation
            if token not in string.punctuation or token in ['!', '?', '...']:
                # Keep alphanumeric tokens and important symbols
                if token.isalnum() or token in ['!', '?', '...', '[URL]', '[EMAIL]', '[PHONE]']:
                    filtered_tokens.append(token)
        
        return filtered_tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords while keeping sentiment-important words
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered tokens
        """
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens to their base forms
        
        Args:
            tokens: List of tokens to lemmatize
            
        Returns:
            Lemmatized tokens
        """
        lemmatized = []
        
        # Get POS tags for better lemmatization
        pos_tags = pos_tag(tokens)
        
        for token, pos in pos_tags:
            # Convert POS tag to WordNet format
            wordnet_pos = self._get_wordnet_pos(pos)
            
            # Lemmatize with POS tag
            lemma = self.lemmatizer.lemmatize(token.lower(), wordnet_pos)
            lemmatized.append(lemma)
        
        return lemmatized
    
    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """Convert treebank POS tag to WordNet POS tag"""
        if treebank_tag.startswith('J'):
            return 'a'  # adjective
        elif treebank_tag.startswith('V'):
            return 'v'  # verb
        elif treebank_tag.startswith('N'):
            return 'n'  # noun
        elif treebank_tag.startswith('R'):
            return 'r'  # adverb
        else:
            return 'n'  # default to noun
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text using spaCy
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary of entity types and their values
        """
        entities = {
            'products': [],
            'organizations': [],
            'dates': [],
            'money': [],
            'persons': []
        }
        
        if not self.nlp:
            return entities
        
        doc = self.nlp(text)
        
        for ent in doc.ents:
            if ent.label_ in ['PRODUCT', 'ORG']:
                if ent.label_ == 'PRODUCT':
                    entities['products'].append(ent.text)
                else:
                    entities['organizations'].append(ent.text)
            elif ent.label_ in ['DATE', 'TIME']:
                entities['dates'].append(ent.text)
            elif ent.label_ in ['MONEY', 'PERCENT']:
                entities['money'].append(ent.text)
            elif ent.label_ == 'PERSON':
                entities['persons'].append(ent.text)
        
        return entities
    
    def preprocess_pipeline(self, text: str, include_entities: bool = True) -> Dict:
        """
        Complete preprocessing pipeline
        
        Args:
            text: Raw text to process
            include_entities: Whether to extract entities
            
        Returns:
            Dictionary with processed text and metadata
        """
        # Original text
        original_text = text
        
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize_text(cleaned_text)
        
        # Remove stopwords
        filtered_tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        lemmatized_tokens = self.lemmatize_tokens(filtered_tokens)
        
        # Extract entities if requested
        entities = self.extract_entities(original_text) if include_entities else {}
        
        # Create processed text
        processed_text = ' '.join(lemmatized_tokens)
        
        return {
            'original_text': original_text,
            'cleaned_text': cleaned_text,
            'tokens': tokens,
            'filtered_tokens': filtered_tokens,
            'lemmatized_tokens': lemmatized_tokens,
            'processed_text': processed_text,
            'entities': entities,
            'token_count': len(tokens),
            'processed_token_count': len(lemmatized_tokens)
        }
    
    def extract_complaint_keywords(self, text: str) -> List[str]:
        """
        Extract keywords that indicate specific complaint types
        
        Args:
            text: Text to analyze
            
        Returns:
            List of complaint-related keywords
        """
        complaint_keywords = {
            'technical': [
                'crash', 'bug', 'error', 'broken', 'not working', 'freeze', 'slow',
                'loading', 'timeout', 'connection', 'server', 'database', 'system'
            ],
            'billing': [
                'charge', 'payment', 'refund', 'money', 'bill', 'invoice', 'credit',
                'debit', 'transaction', 'subscription', 'renewal', 'cancel'
            ],
            'account': [
                'login', 'password', 'access', 'locked', 'suspended', 'banned',
                'profile', 'settings', 'security', 'verification', 'reset'
            ],
            'service': [
                'support', 'help', 'response', 'wait', 'queue', 'representative',
                'agent', 'customer service', 'rude', 'unhelpful', 'ignored'
            ],
            'product': [
                'feature', 'functionality', 'usability', 'interface', 'design',
                'performance', 'quality', 'missing', 'removed', 'changed'
            ]
        }
        
        text_lower = text.lower()
        found_keywords = []
        
        for category, keywords in complaint_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_keywords.append(f"{category}:{keyword}")
        
        return found_keywords