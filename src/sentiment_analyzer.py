import re
from typing import Dict, List, Tuple
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from collections import Counter

class SentimentAnalyzer:
    
    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
        self.emotion_keywords = {
            'anger': [
                'angry', 'furious', 'mad', 'rage', 'outraged', 'livid', 'irate',
                'annoyed', 'irritated', 'frustrated', 'pissed', 'hate', 'disgusted'
            ],
            'frustration': [
                'frustrated', 'annoying', 'irritating', 'confusing', 'complicated',
                'difficult', 'impossible', 'stuck', 'blocked', 'can\'t', 'won\'t'
            ],
            'disappointment': [
                'disappointed', 'let down', 'expected', 'hoped', 'thought',
                'supposed', 'promised', 'misleading', 'false', 'lie'
            ],
            'urgency': [
                'urgent', 'emergency', 'critical', 'asap', 'immediately', 'now',
                'quickly', 'fast', 'soon', 'deadline', 'time sensitive', 'rush'
            ],
            'satisfaction': [
                'happy', 'satisfied', 'pleased', 'great', 'excellent', 'amazing',
                'fantastic', 'wonderful', 'perfect', 'love', 'thank', 'appreciate'
            ],
            'confusion': [
                'confused', 'don\'t understand', 'unclear', 'confusing', 'lost',
                'help', 'how to', 'what does', 'explain', 'clarify'
            ]
        }
        
        self.intensity_modifiers = {
            'very': 1.5, 'really': 1.4, 'extremely': 1.8, 'totally': 1.6,
            'completely': 1.7, 'absolutely': 1.8, 'quite': 1.2, 'rather': 1.1,
            'somewhat': 0.8, 'slightly': 0.7, 'barely': 0.5, 'hardly': 0.4
        }
        
        self.negation_words = {
            'not', 'no', 'never', 'nothing', 'nowhere', 'neither', 'nobody',
            'none', 'cannot', 'can\'t', 'won\'t', 'wouldn\'t', 'shouldn\'t',
            'couldn\'t', 'mustn\'t', 'don\'t', 'doesn\'t', 'didn\'t', 'isn\'t',
            'aren\'t', 'wasn\'t', 'weren\'t', 'haven\'t', 'hasn\'t', 'hadn\'t'
        }
    
    def analyze_textblob_sentiment(self, text: str) -> Dict:
        blob = TextBlob(text)
        
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        confidence = abs(polarity)
        
        return {
            'method': 'textblob',
            'sentiment': sentiment,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'confidence': confidence
        }
    
    def analyze_vader_sentiment(self, text: str) -> Dict:
        scores = self.vader_analyzer.polarity_scores(text)
        
        compound = scores['compound']
        
        if compound >= 0.05:
            sentiment = 'positive'
        elif compound <= -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'method': 'vader',
            'sentiment': sentiment,
            'compound': compound,
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'confidence': abs(compound)
        }
    
    def detect_emotions(self, text: str) -> Dict:
        text_lower = text.lower()
        emotion_scores = {}
        
        for emotion, keywords in self.emotion_keywords.items():
            score = 0
            found_keywords = []
            
            for keyword in keywords:
                if keyword in text_lower:
                    count = text_lower.count(keyword)
                    score += count
                    found_keywords.extend([keyword] * count)
            
            emotion_scores[emotion] = {
                'score': score,
                'keywords': found_keywords,
                'intensity': min(score / 3, 1.0)
            }
        
        dominant_emotion = max(emotion_scores.keys(), 
                             key=lambda x: emotion_scores[x]['score'])
        
        return {
            'emotions': emotion_scores,
            'dominant_emotion': dominant_emotion,
            'dominant_score': emotion_scores[dominant_emotion]['score']
        }
    
    def calculate_urgency_score(self, text: str) -> Dict:
        text_lower = text.lower()
        urgency_score = 0
        urgency_indicators = []
        
        urgency_keywords = self.emotion_keywords['urgency']
        for keyword in urgency_keywords:
            if keyword in text_lower:
                count = text_lower.count(keyword)
                urgency_score += count * 2
                urgency_indicators.extend([keyword] * count)
        
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        if caps_ratio > 0.3:
            urgency_score += 3
            urgency_indicators.append('excessive_caps')
        
        exclamation_count = text.count('!')
        if exclamation_count > 2:
            urgency_score += exclamation_count
            urgency_indicators.append(f'multiple_exclamations_{exclamation_count}')
        
        time_phrases = [
            'right now', 'immediately', 'asap', 'urgent', 'emergency',
            'critical', 'deadline', 'time sensitive', 'can\'t wait'
        ]
        
        for phrase in time_phrases:
            if phrase in text_lower:
                urgency_score += 3
                urgency_indicators.append(phrase)
        
        normalized_urgency = min(urgency_score, 10)
        
        if normalized_urgency >= 7:
            urgency_level = 'critical'
        elif normalized_urgency >= 4:
            urgency_level = 'high'
        elif normalized_urgency >= 2:
            urgency_level = 'medium'
        else:
            urgency_level = 'low'
        
        return {
            'urgency_score': normalized_urgency,
            'urgency_level': urgency_level,
            'indicators': urgency_indicators,
            'caps_ratio': caps_ratio,
            'exclamation_count': exclamation_count
        }
    
    def analyze_sentiment_intensity(self, text: str) -> Dict:
        words = text.lower().split()
        intensity_score = 1.0
        modifiers_found = []
        negations_found = []
        
        for i, word in enumerate(words):
            if word in self.intensity_modifiers:
                intensity_score *= self.intensity_modifiers[word]
                modifiers_found.append(word)
            
            if word in self.negation_words:
                negations_found.append(word)
        
        negation_effect = len(negations_found) % 2
        
        return {
            'intensity_multiplier': intensity_score,
            'modifiers_found': modifiers_found,
            'negations_found': negations_found,
            'negation_effect': negation_effect,
            'final_intensity': intensity_score
        }
    
    def comprehensive_sentiment_analysis(self, text: str) -> Dict:
        textblob_result = self.analyze_textblob_sentiment(text)
        vader_result = self.analyze_vader_sentiment(text)
        
        emotion_result = self.detect_emotions(text)
        
        urgency_result = self.calculate_urgency_score(text)
        
        intensity_result = self.analyze_sentiment_intensity(text)
        
        textblob_sentiment = textblob_result['sentiment']
        vader_sentiment = vader_result['sentiment']
        
        sentiment_votes = [textblob_sentiment, vader_sentiment]
        sentiment_counter = Counter(sentiment_votes)
        consensus_sentiment = sentiment_counter.most_common(1)[0][0]
        
        textblob_conf = textblob_result['confidence']
        vader_conf = vader_result['confidence']
        overall_confidence = (textblob_conf + vader_conf) / 2
        
        if textblob_sentiment == vader_sentiment:
            overall_confidence *= 1.2
        else:
            overall_confidence *= 0.8
        
        overall_confidence = min(overall_confidence, 1.0)
        
        severity_score = 0
        
        if consensus_sentiment == 'negative':
            severity_score += abs(textblob_result['polarity']) * 3
            severity_score += abs(vader_result['compound']) * 3
        
        anger_score = emotion_result['emotions']['anger']['intensity']
        frustration_score = emotion_result['emotions']['frustration']['intensity']
        severity_score += (anger_score + frustration_score) * 2
        
        severity_score += urgency_result['urgency_score'] / 10 * 2
        
        severity_score = min(severity_score, 10)
        
        if severity_score >= 7:
            severity_level = 'severe'
        elif severity_score >= 4:
            severity_level = 'moderate'
        elif severity_score >= 2:
            severity_level = 'mild'
        else:
            severity_level = 'minimal'
        
        return {
            'overall_sentiment': consensus_sentiment,
            'confidence': overall_confidence,
            'severity_score': severity_score,
            'severity_level': severity_level,
            'textblob_analysis': textblob_result,
            'vader_analysis': vader_result,
            'emotion_analysis': emotion_result,
            'urgency_analysis': urgency_result,
            'intensity_analysis': intensity_result,
            'summary': {
                'sentiment': consensus_sentiment,
                'dominant_emotion': emotion_result['dominant_emotion'],
                'urgency_level': urgency_result['urgency_level'],
                'severity': severity_level,
                'confidence': f"{overall_confidence:.2f}"
            }
        }