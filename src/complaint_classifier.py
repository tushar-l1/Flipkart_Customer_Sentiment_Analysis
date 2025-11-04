"""
Intelligent Complaint Classification System
Automatically categorizes customer support tickets into relevant categories
"""

import re
from typing import Dict, List, Tuple
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import numpy as np

class ComplaintClassifier:
    """Intelligent complaint categorization system"""
    
    def __init__(self):
        # Define complaint categories with keywords and patterns
        self.categories = {
            'technical_issues': {
                'keywords': [
                    'crash', 'bug', 'error', 'broken', 'not working', 'freeze', 'frozen',
                    'slow', 'loading', 'timeout', 'connection', 'server', 'database',
                    'system', 'glitch', 'malfunction', 'failure', 'down', 'offline',
                    'lag', 'performance', 'speed', 'response time', 'hang', 'stuck'
                ],
                'patterns': [
                    r'error\s+\d+', r'code\s+\d+', r'http\s+\d+', r'status\s+\d+',
                    r'not\s+working', r'doesn\'t\s+work', r'won\'t\s+load',
                    r'can\'t\s+access', r'unable\s+to', r'failed\s+to'
                ],
                'description': 'Technical problems, bugs, system errors, performance issues'
            },
            
            'billing_issues': {
                'keywords': [
                    'charge', 'payment', 'refund', 'money', 'bill', 'invoice', 'credit',
                    'debit', 'transaction', 'subscription', 'renewal', 'cancel', 'fee',
                    'cost', 'price', 'expensive', 'overcharge', 'double charge',
                    'unauthorized', 'fraud', 'dispute', 'chargeback', 'receipt'
                ],
                'patterns': [
                    r'\$\d+', r'charged\s+\$', r'billed\s+for', r'payment\s+of',
                    r'refund\s+of', r'cancel\s+subscription', r'billing\s+error'
                ],
                'description': 'Payment problems, billing errors, refunds, subscription issues'
            },
            
            'account_issues': {
                'keywords': [
                    'login', 'password', 'access', 'locked', 'suspended', 'banned',
                    'profile', 'settings', 'security', 'verification', 'reset',
                    'username', 'email', 'phone', 'authentication', 'two factor',
                    'recovery', 'forgot', 'change', 'update', 'delete account'
                ],
                'patterns': [
                    r'can\'t\s+log\s+in', r'forgot\s+password', r'reset\s+password',
                    r'account\s+locked', r'access\s+denied', r'login\s+failed'
                ],
                'description': 'Login problems, account access, security, profile issues'
            },
            
            'service_issues': {
                'keywords': [
                    'support', 'help', 'response', 'wait', 'queue', 'representative',
                    'agent', 'customer service', 'rude', 'unhelpful', 'ignored',
                    'slow response', 'no reply', 'waiting', 'hold', 'transfer',
                    'escalate', 'manager', 'supervisor', 'complaint', 'feedback'
                ],
                'patterns': [
                    r'waiting\s+for', r'no\s+response', r'poor\s+service',
                    r'bad\s+service', r'terrible\s+support', r'need\s+help'
                ],
                'description': 'Customer service quality, response time, support experience'
            },
            
            'product_issues': {
                'keywords': [
                    'feature', 'functionality', 'usability', 'interface', 'design',
                    'performance', 'quality', 'missing', 'removed', 'changed',
                    'update', 'version', 'upgrade', 'downgrade', 'compatibility',
                    'mobile', 'desktop', 'browser', 'app', 'website', 'ui', 'ux'
                ],
                'patterns': [
                    r'feature\s+missing', r'doesn\'t\s+have', r'removed\s+feature',
                    r'new\s+version', r'latest\s+update', r'mobile\s+app'
                ],
                'description': 'Product features, functionality, usability, design issues'
            },
            
            'delivery_issues': {
                'keywords': [
                    'delivery', 'shipping', 'order', 'package', 'tracking', 'delayed',
                    'lost', 'damaged', 'wrong item', 'missing item', 'courier',
                    'postal', 'fedex', 'ups', 'dhl', 'arrived', 'received',
                    'return', 'exchange', 'replacement'
                ],
                'patterns': [
                    r'order\s+#?\d+', r'tracking\s+#?\d+', r'delivery\s+delayed',
                    r'package\s+lost', r'wrong\s+item', r'damaged\s+package'
                ],
                'description': 'Shipping, delivery, order fulfillment, package issues'
            }
        }
        
        # Priority weights for different categories
        self.category_priorities = {
            'technical_issues': 0.8,
            'billing_issues': 0.9,
            'account_issues': 0.7,
            'service_issues': 0.6,
            'product_issues': 0.5,
            'delivery_issues': 0.7
        }
    
    def extract_category_features(self, text: str) -> Dict:
        """
        Extract features for each category from text
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with category scores
        """
        text_lower = text.lower()
        category_scores = {}
        
        for category, info in self.categories.items():
            score = 0
            matched_keywords = []
            matched_patterns = []
            
            # Check keywords
            for keyword in info['keywords']:
                if keyword in text_lower:
                    count = text_lower.count(keyword)
                    score += count * 2  # Weight keyword matches
                    matched_keywords.extend([keyword] * count)
            
            # Check patterns
            for pattern in info['patterns']:
                matches = re.findall(pattern, text_lower)
                if matches:
                    score += len(matches) * 3  # Weight pattern matches higher
                    matched_patterns.extend(matches)
            
            # Apply category priority weight
            weighted_score = score * self.category_priorities[category]
            
            category_scores[category] = {
                'raw_score': score,
                'weighted_score': weighted_score,
                'matched_keywords': matched_keywords,
                'matched_patterns': matched_patterns,
                'keyword_count': len(matched_keywords),
                'pattern_count': len(matched_patterns)
            }
        
        return category_scores
    
    def classify_complaint(self, text: str, threshold: float = 0.1) -> Dict:
        """
        Classify complaint into categories
        
        Args:
            text: Complaint text to classify
            threshold: Minimum score threshold for classification
            
        Returns:
            Classification results
        """
        # Extract category features
        category_scores = self.extract_category_features(text)
        
        # Calculate total score for normalization
        total_score = sum(scores['weighted_score'] for scores in category_scores.values())
        
        if total_score == 0:
            return {
                'primary_category': 'general_inquiry',
                'confidence': 0.0,
                'category_probabilities': {},
                'matched_categories': [],
                'analysis': category_scores
            }
        
        # Calculate probabilities
        category_probabilities = {}
        for category, scores in category_scores.items():
            probability = scores['weighted_score'] / total_score
            category_probabilities[category] = probability
        
        # Find categories above threshold
        matched_categories = [
            (category, prob) for category, prob in category_probabilities.items()
            if prob >= threshold
        ]
        
        # Sort by probability
        matched_categories.sort(key=lambda x: x[1], reverse=True)
        
        # Determine primary category
        if matched_categories:
            primary_category = matched_categories[0][0]
            confidence = matched_categories[0][1]
        else:
            primary_category = 'general_inquiry'
            confidence = 0.0
        
        # Generate category summary
        category_summary = []
        for category, probability in matched_categories[:3]:  # Top 3 categories
            category_info = self.categories[category]
            summary = {
                'category': category,
                'probability': probability,
                'description': category_info['description'],
                'matched_keywords': category_scores[category]['matched_keywords'][:5],
                'keyword_count': category_scores[category]['keyword_count']
            }
            category_summary.append(summary)
        
        return {
            'primary_category': primary_category,
            'confidence': confidence,
            'category_probabilities': category_probabilities,
            'matched_categories': [cat for cat, _ in matched_categories],
            'category_summary': category_summary,
            'analysis': category_scores,
            'is_multi_category': len(matched_categories) > 1
        }
    
    def get_category_description(self, category: str) -> str:
        """Get human-readable description of category"""
        if category in self.categories:
            return self.categories[category]['description']
        elif category == 'general_inquiry':
            return 'General inquiry or question not fitting specific categories'
        else:
            return 'Unknown category'
    
    def suggest_routing(self, classification_result: Dict) -> Dict:
        """
        Suggest routing based on classification results
        
        Args:
            classification_result: Result from classify_complaint
            
        Returns:
            Routing suggestions
        """
        primary_category = classification_result['primary_category']
        confidence = classification_result['confidence']
        
        # Define routing rules
        routing_rules = {
            'technical_issues': {
                'department': 'Technical Support',
                'priority': 'high',
                'sla_hours': 4,
                'escalation_threshold': 0.7
            },
            'billing_issues': {
                'department': 'Billing Department',
                'priority': 'high',
                'sla_hours': 2,
                'escalation_threshold': 0.8
            },
            'account_issues': {
                'department': 'Account Management',
                'priority': 'medium',
                'sla_hours': 6,
                'escalation_threshold': 0.6
            },
            'service_issues': {
                'department': 'Customer Experience',
                'priority': 'medium',
                'sla_hours': 8,
                'escalation_threshold': 0.5
            },
            'product_issues': {
                'department': 'Product Team',
                'priority': 'low',
                'sla_hours': 24,
                'escalation_threshold': 0.4
            },
            'delivery_issues': {
                'department': 'Fulfillment Team',
                'priority': 'medium',
                'sla_hours': 12,
                'escalation_threshold': 0.6
            },
            'general_inquiry': {
                'department': 'General Support',
                'priority': 'low',
                'sla_hours': 24,
                'escalation_threshold': 0.3
            }
        }
        
        routing_info = routing_rules.get(primary_category, routing_rules['general_inquiry'])
        
        # Determine if escalation is needed
        needs_escalation = confidence >= routing_info['escalation_threshold']
        
        # Adjust priority based on confidence and multi-category
        priority = routing_info['priority']
        if classification_result.get('is_multi_category', False):
            if priority == 'low':
                priority = 'medium'
            elif priority == 'medium':
                priority = 'high'
        
        return {
            'department': routing_info['department'],
            'priority': priority,
            'sla_hours': routing_info['sla_hours'],
            'needs_escalation': needs_escalation,
            'escalation_reason': f"High confidence ({confidence:.2f}) in {primary_category}" if needs_escalation else None,
            'routing_confidence': confidence,
            'recommended_actions': self._get_recommended_actions(primary_category, confidence)
        }
    
    def _get_recommended_actions(self, category: str, confidence: float) -> List[str]:
        """Get recommended actions based on category and confidence"""
        actions = []
        
        if confidence >= 0.8:
            actions.append("High confidence classification - route directly to specialized team")
        elif confidence >= 0.5:
            actions.append("Moderate confidence - review classification before routing")
        else:
            actions.append("Low confidence - manual review recommended")
        
        category_actions = {
            'technical_issues': [
                "Collect system information and error logs",
                "Check for known issues in knowledge base",
                "Escalate to technical team if critical"
            ],
            'billing_issues': [
                "Verify account and billing information",
                "Check recent transactions",
                "Prepare refund authorization if needed"
            ],
            'account_issues': [
                "Verify identity before account access",
                "Check account status and restrictions",
                "Prepare password reset if needed"
            ],
            'service_issues': [
                "Review previous interactions",
                "Escalate to supervisor if service complaint",
                "Document feedback for quality improvement"
            ],
            'product_issues': [
                "Check product roadmap for requested features",
                "Document feature requests",
                "Provide workarounds if available"
            ],
            'delivery_issues': [
                "Check order and tracking information",
                "Contact shipping carrier if needed",
                "Prepare replacement or refund options"
            ]
        }
        
        if category in category_actions:
            actions.extend(category_actions[category])
        
        return actions