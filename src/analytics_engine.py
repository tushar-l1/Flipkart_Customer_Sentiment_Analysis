"""
Analytics Engine for Customer Support Sentiment Analysis
Generates comprehensive reports and insights from ticket analysis
"""

from typing import Dict, List, Tuple
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import numpy as np

class AnalyticsEngine:
    """Generate analytics and insights from sentiment analysis results"""
    
    def __init__(self):
        self.analysis_results = []
        self.ticket_data = []
    
    def add_analysis_result(self, ticket_id: str, ticket_data: Dict, 
                          preprocessing_result: Dict, sentiment_result: Dict, 
                          classification_result: Dict, routing_result: Dict):
        """
        Add analysis result for a ticket
        
        Args:
            ticket_id: Unique ticket identifier
            ticket_data: Original ticket data
            preprocessing_result: Text preprocessing results
            sentiment_result: Sentiment analysis results
            classification_result: Complaint classification results
            routing_result: Routing suggestions
        """
        result = {
            'ticket_id': ticket_id,
            'timestamp': ticket_data.get('timestamp'),
            'channel': ticket_data.get('channel'),
            'subject': ticket_data.get('subject'),
            'customer_id': ticket_data.get('customer_id'),
            'original_text': ticket_data.get('text', ''),
            'processed_text': preprocessing_result.get('processed_text', ''),
            'token_count': preprocessing_result.get('token_count', 0),
            'entities': preprocessing_result.get('entities', {}),
            
            # Sentiment analysis
            'sentiment': sentiment_result['overall_sentiment'],
            'sentiment_confidence': sentiment_result['confidence'],
            'severity_level': sentiment_result['severity_level'],
            'severity_score': sentiment_result['severity_score'],
            'dominant_emotion': sentiment_result['emotion_analysis']['dominant_emotion'],
            'urgency_level': sentiment_result['urgency_analysis']['urgency_level'],
            'urgency_score': sentiment_result['urgency_analysis']['urgency_score'],
            
            # TextBlob scores
            'textblob_polarity': sentiment_result['textblob_analysis']['polarity'],
            'textblob_subjectivity': sentiment_result['textblob_analysis']['subjectivity'],
            
            # VADER scores
            'vader_compound': sentiment_result['vader_analysis']['compound'],
            'vader_positive': sentiment_result['vader_analysis']['positive'],
            'vader_negative': sentiment_result['vader_analysis']['negative'],
            'vader_neutral': sentiment_result['vader_analysis']['neutral'],
            
            # Classification
            'primary_category': classification_result['primary_category'],
            'category_confidence': classification_result['confidence'],
            'is_multi_category': classification_result.get('is_multi_category', False),
            'matched_categories': classification_result['matched_categories'],
            
            # Routing
            'recommended_department': routing_result['department'],
            'priority': routing_result['priority'],
            'sla_hours': routing_result['sla_hours'],
            'needs_escalation': routing_result['needs_escalation']
        }
        
        self.analysis_results.append(result)
        self.ticket_data.append(ticket_data)
    
    def generate_summary_report(self) -> Dict:
        """
        Generate comprehensive summary report
        
        Returns:
            Dictionary with summary statistics and insights
        """
        if not self.analysis_results:
            return {"error": "No analysis results available"}
        
        df = pd.DataFrame(self.analysis_results)
        
        # Basic statistics
        total_tickets = len(df)
        
        # Sentiment distribution
        sentiment_dist = df['sentiment'].value_counts().to_dict()
        sentiment_percentages = {k: (v/total_tickets)*100 for k, v in sentiment_dist.items()}
        
        # Category distribution
        category_dist = df['primary_category'].value_counts().to_dict()
        category_percentages = {k: (v/total_tickets)*100 for k, v in category_dist.items()}
        
        # Urgency distribution
        urgency_dist = df['urgency_level'].value_counts().to_dict()
        
        # Severity distribution
        severity_dist = df['severity_level'].value_counts().to_dict()
        
        # Channel analysis
        channel_dist = df['channel'].value_counts().to_dict()
        
        # Priority distribution
        priority_dist = df['priority'].value_counts().to_dict()
        
        # Department workload
        dept_dist = df['recommended_department'].value_counts().to_dict()
        
        # Escalation statistics
        escalation_count = df['needs_escalation'].sum()
        escalation_rate = (escalation_count / total_tickets) * 100
        
        # Average scores
        avg_sentiment_confidence = df['sentiment_confidence'].mean()
        avg_category_confidence = df['category_confidence'].mean()
        avg_severity_score = df['severity_score'].mean()
        avg_urgency_score = df['urgency_score'].mean()
        
        # Emotion analysis
        emotion_dist = df['dominant_emotion'].value_counts().to_dict()
        
        # Multi-category tickets
        multi_category_count = df['is_multi_category'].sum()
        multi_category_rate = (multi_category_count / total_tickets) * 100
        
        return {
            'summary': {
                'total_tickets': total_tickets,
                'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'escalation_rate': f"{escalation_rate:.1f}%",
                'multi_category_rate': f"{multi_category_rate:.1f}%"
            },
            'sentiment_analysis': {
                'distribution': sentiment_dist,
                'percentages': {k: f"{v:.1f}%" for k, v in sentiment_percentages.items()},
                'avg_confidence': f"{avg_sentiment_confidence:.3f}",
                'negative_sentiment_rate': f"{sentiment_percentages.get('negative', 0):.1f}%"
            },
            'category_analysis': {
                'distribution': category_dist,
                'percentages': {k: f"{v:.1f}%" for k, v in category_percentages.items()},
                'avg_confidence': f"{avg_category_confidence:.3f}",
                'top_category': max(category_dist.keys(), key=lambda x: category_dist[x])
            },
            'urgency_analysis': {
                'distribution': urgency_dist,
                'avg_score': f"{avg_urgency_score:.2f}",
                'critical_urgent_count': urgency_dist.get('critical', 0) + urgency_dist.get('high', 0)
            },
            'severity_analysis': {
                'distribution': severity_dist,
                'avg_score': f"{avg_severity_score:.2f}",
                'severe_moderate_count': severity_dist.get('severe', 0) + severity_dist.get('moderate', 0)
            },
            'channel_analysis': {
                'distribution': channel_dist,
                'most_used_channel': max(channel_dist.keys(), key=lambda x: channel_dist[x])
            },
            'operational_insights': {
                'priority_distribution': priority_dist,
                'department_workload': dept_dist,
                'escalation_count': escalation_count,
                'avg_sla_hours': df['sla_hours'].mean()
            },
            'emotion_insights': {
                'distribution': emotion_dist,
                'dominant_emotion': max(emotion_dist.keys(), key=lambda x: emotion_dist[x])
            }
        }
    
    def generate_detailed_insights(self) -> Dict:
        """
        Generate detailed business insights and recommendations
        
        Returns:
            Dictionary with actionable insights
        """
        if not self.analysis_results:
            return {"error": "No analysis results available"}
        
        df = pd.DataFrame(self.analysis_results)
        insights = {}
        
        # Sentiment insights
        negative_rate = (df['sentiment'] == 'negative').mean() * 100
        if negative_rate > 60:
            sentiment_insight = "CRITICAL: High negative sentiment rate indicates serious customer satisfaction issues"
        elif negative_rate > 40:
            sentiment_insight = "WARNING: Elevated negative sentiment requires attention"
        else:
            sentiment_insight = "GOOD: Sentiment levels are within acceptable range"
        
        insights['sentiment_insight'] = {
            'message': sentiment_insight,
            'negative_rate': f"{negative_rate:.1f}%",
            'recommendation': self._get_sentiment_recommendation(negative_rate)
        }
        
        # Category insights
        top_categories = df['primary_category'].value_counts().head(3)
        category_insight = f"Top complaint categories: {', '.join(top_categories.index.tolist())}"
        
        insights['category_insight'] = {
            'message': category_insight,
            'top_categories': top_categories.to_dict(),
            'recommendations': self._get_category_recommendations(top_categories)
        }
        
        # Urgency insights
        urgent_tickets = df[df['urgency_level'].isin(['critical', 'high'])]
        urgent_rate = len(urgent_tickets) / len(df) * 100
        
        insights['urgency_insight'] = {
            'urgent_rate': f"{urgent_rate:.1f}%",
            'urgent_count': len(urgent_tickets),
            'recommendation': self._get_urgency_recommendation(urgent_rate)
        }
        
        # Channel insights
        channel_sentiment = df.groupby('channel')['sentiment'].apply(
            lambda x: (x == 'negative').mean() * 100
        ).to_dict()
        
        worst_channel = max(channel_sentiment.keys(), key=lambda x: channel_sentiment[x])
        
        insights['channel_insight'] = {
            'channel_sentiment': {k: f"{v:.1f}%" for k, v in channel_sentiment.items()},
            'worst_channel': worst_channel,
            'recommendation': f"Focus improvement efforts on {worst_channel} channel"
        }
        
        # Operational insights
        escalation_rate = df['needs_escalation'].mean() * 100
        avg_sla = df['sla_hours'].mean()
        
        insights['operational_insight'] = {
            'escalation_rate': f"{escalation_rate:.1f}%",
            'avg_sla_hours': f"{avg_sla:.1f}",
            'high_priority_count': (df['priority'] == 'high').sum(),
            'recommendation': self._get_operational_recommendation(escalation_rate, avg_sla)
        }
        
        return insights
    
    def _get_sentiment_recommendation(self, negative_rate: float) -> str:
        """Get recommendation based on negative sentiment rate"""
        if negative_rate > 60:
            return "Immediate action required: Review processes, train staff, investigate root causes"
        elif negative_rate > 40:
            return "Monitor closely: Implement customer satisfaction surveys, improve response times"
        else:
            return "Maintain current standards: Continue monitoring and gradual improvements"
    
    def _get_category_recommendations(self, top_categories: pd.Series) -> List[str]:
        """Get recommendations based on top complaint categories"""
        recommendations = []
        
        for category, count in top_categories.items():
            if category == 'technical_issues':
                recommendations.append("Invest in system stability and user testing")
            elif category == 'billing_issues':
                recommendations.append("Review billing processes and improve transparency")
            elif category == 'account_issues':
                recommendations.append("Enhance account security and password reset flows")
            elif category == 'service_issues':
                recommendations.append("Improve customer service training and response times")
            elif category == 'product_issues':
                recommendations.append("Gather user feedback and prioritize UX improvements")
            elif category == 'delivery_issues':
                recommendations.append("Review shipping partners and tracking systems")
        
        return recommendations
    
    def _get_urgency_recommendation(self, urgent_rate: float) -> str:
        """Get recommendation based on urgency rate"""
        if urgent_rate > 30:
            return "High urgency rate indicates systemic issues - investigate root causes"
        elif urgent_rate > 15:
            return "Moderate urgency levels - improve proactive communication"
        else:
            return "Urgency levels are manageable - maintain current response standards"
    
    def _get_operational_recommendation(self, escalation_rate: float, avg_sla: float) -> str:
        """Get operational recommendation"""
        if escalation_rate > 25:
            return "High escalation rate suggests first-line support needs improvement"
        elif avg_sla > 12:
            return "Long average SLA times may impact customer satisfaction"
        else:
            return "Operational metrics are within acceptable ranges"
    
    def generate_trend_analysis(self) -> Dict:
        """
        Generate trend analysis if timestamp data is available
        
        Returns:
            Dictionary with trend insights
        """
        if not self.analysis_results:
            return {"error": "No analysis results available"}
        
        df = pd.DataFrame(self.analysis_results)
        
        # Convert timestamp to datetime if available
        if 'timestamp' in df.columns and df['timestamp'].notna().any():
            df['datetime'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['datetime'].dt.date
            df['hour'] = df['datetime'].dt.hour
            
            # Daily trends
            daily_sentiment = df.groupby('date')['sentiment'].apply(
                lambda x: (x == 'negative').mean() * 100
            ).to_dict()
            
            # Hourly patterns
            hourly_volume = df.groupby('hour').size().to_dict()
            
            return {
                'daily_sentiment_trend': {str(k): f"{v:.1f}%" for k, v in daily_sentiment.items()},
                'hourly_volume_pattern': hourly_volume,
                'peak_hour': max(hourly_volume.keys(), key=lambda x: hourly_volume[x]),
                'trend_insight': "Analyze patterns to optimize staffing and proactive measures"
            }
        else:
            return {"message": "Timestamp data not available for trend analysis"}
    
    def export_results_to_csv(self, filename: str = None) -> str:
        """
        Export analysis results to CSV file
        
        Args:
            filename: Optional filename, defaults to timestamped name
            
        Returns:
            Filename of exported file
        """
        if not self.analysis_results:
            return "No data to export"
        
        if not filename:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"sentiment_analysis_results_{timestamp}.csv"
        
        df = pd.DataFrame(self.analysis_results)
        df.to_csv(filename, index=False)
        
        return filename