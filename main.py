
import sys
import os
from typing import Dict, List

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.text_preprocessor import TextPreprocessor
from src.sentiment_analyzer import SentimentAnalyzer
from src.complaint_classifier import ComplaintClassifier
from src.analytics_engine import AnalyticsEngine
from src.dataset_loader import DatasetLoader
from data.sample_tickets import SAMPLE_TICKETS

class SentimentAnalysisSystem:
    
    def __init__(self):
        print("🚀 Initializing Indian E-commerce Sentiment Analysis System...")
        
        self.preprocessor = TextPreprocessor()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.classifier = ComplaintClassifier()
        self.analytics = AnalyticsEngine()
        self.dataset_loader = DatasetLoader()
        
        # Load real dataset
        self.load_real_dataset()
        self.analysis_cache = {}
        
        print("✅ System initialized successfully!")
        print(f"📊 Ready to analyze {len(self.tickets)} real customer reviews")
    
    def load_real_dataset(self):
        """Load and prepare the real dataset"""
        print("\n📊 Loading real Indian e-commerce dataset...")
        
        # Load dataset (sample 2000 reviews for manageable processing)
        df = self.dataset_loader.load_dataset(sample_size=2000)
        
        if df is not None:
            # Show dataset statistics
            stats = self.dataset_loader.get_dataset_statistics()
            print(f"\n📈 Dataset Statistics:")
            print(f"   Total Reviews: {stats['total_records']:,}")
            print(f"   Sentiment Distribution: {stats['sentiment_distribution']}")
            print(f"   Average Review Length: {stats['avg_review_length']:.0f} characters")
            
            # Analyze Indian context
            indian_context = self.dataset_loader.analyze_indian_context()
            print(f"\n🇮🇳 Indian Context Analysis:")
            print(f"   Indian Products: {indian_context['indian_product_percentage']:.1f}%")
            print(f"   Indian Context Reviews: {indian_context['indian_context_percentage']:.1f}%")
            
            # Convert to ticket format
            self.tickets = self.dataset_loader.convert_to_tickets(max_tickets=1000)
            
        else:
            print("⚠️  Could not load real dataset, falling back to sample data...")
            self.tickets = SAMPLE_TICKETS
    
    def analyze_single_ticket(self, ticket_data: Dict) -> Dict:
        """
        Analyze a single support ticket
        
        Args:
            ticket_data: Dictionary containing ticket information
            
        Returns:
            Complete analysis results
        """
        ticket_id = ticket_data['id']
        text = ticket_data['text']
        
        print(f"\n🔍 Analyzing ticket: {ticket_id}")
        
        # Step 1: Text Preprocessing
        print("  📝 Preprocessing text...")
        preprocessing_result = self.preprocessor.preprocess_pipeline(text)
        
        # Step 2: Sentiment Analysis
        print("  😊 Analyzing sentiment...")
        sentiment_result = self.sentiment_analyzer.comprehensive_sentiment_analysis(text)
        
        # Step 3: Complaint Classification
        print("  📂 Classifying complaint...")
        classification_result = self.classifier.classify_complaint(text)
        
        # Step 4: Routing Suggestions
        print("  🎯 Generating routing suggestions...")
        routing_result = self.classifier.suggest_routing(classification_result)
        
        # Store results
        complete_result = {
            'ticket_data': ticket_data,
            'preprocessing': preprocessing_result,
            'sentiment': sentiment_result,
            'classification': classification_result,
            'routing': routing_result
        }
        
        # Add to analytics
        self.analytics.add_analysis_result(
            ticket_id, ticket_data, preprocessing_result,
            sentiment_result, classification_result, routing_result
        )
        
        # Cache result
        self.analysis_cache[ticket_id] = complete_result
        
        print("  ✅ Analysis complete!")
        return complete_result
    
    def display_ticket_analysis(self, result: Dict):
        """Display formatted analysis results for a ticket"""
        ticket = result['ticket_data']
        sentiment = result['sentiment']
        classification = result['classification']
        routing = result['routing']
        
        print("\n" + "="*80)
        print(f"📋 TICKET ANALYSIS: {ticket['id']}")
        print("="*80)
        
        # Basic info
        print(f"📅 Timestamp: {ticket['timestamp']}")
        print(f"📱 Channel: {ticket['channel']}")
        print(f"📧 Subject: {ticket['subject']}")
        print(f"👤 Customer: {ticket['customer_id']}")
        
        # Sentiment Analysis
        print(f"\n😊 SENTIMENT ANALYSIS:")
        print(f"   Overall Sentiment: {sentiment['overall_sentiment'].upper()}")
        print(f"   Confidence: {sentiment['confidence']:.3f}")
        print(f"   Dominant Emotion: {sentiment['emotion_analysis']['dominant_emotion']}")
        print(f"   Severity Level: {sentiment['severity_level']}")
        print(f"   Urgency Level: {sentiment['urgency_analysis']['urgency_level']}")
        
        # Classification
        print(f"\n📂 COMPLAINT CLASSIFICATION:")
        print(f"   Primary Category: {classification['primary_category']}")
        print(f"   Confidence: {classification['confidence']:.3f}")
        if classification.get('is_multi_category'):
            print(f"   Additional Categories: {', '.join(classification['matched_categories'][1:])}")
        
        # Routing
        print(f"\n🎯 ROUTING RECOMMENDATIONS:")
        print(f"   Department: {routing['department']}")
        print(f"   Priority: {routing['priority'].upper()}")
        print(f"   SLA Hours: {routing['sla_hours']}")
        print(f"   Needs Escalation: {'YES' if routing['needs_escalation'] else 'NO'}")
        
        # Detailed scores
        print(f"\n📊 DETAILED SCORES:")
        print(f"   TextBlob Polarity: {sentiment['textblob_analysis']['polarity']:.3f}")
        print(f"   VADER Compound: {sentiment['vader_analysis']['compound']:.3f}")
        print(f"   Severity Score: {sentiment['severity_score']:.2f}/10")
        print(f"   Urgency Score: {sentiment['urgency_analysis']['urgency_score']}/10")
        
        # Recommendations
        if routing['recommended_actions']:
            print(f"\n💡 RECOMMENDED ACTIONS:")
            for i, action in enumerate(routing['recommended_actions'], 1):
                print(f"   {i}. {action}")
    
    def run_batch_analysis(self):
        """Analyze all sample tickets"""
        print(f"\n🔄 Running batch analysis on {len(self.tickets)} tickets...")
        
        for i, ticket in enumerate(self.tickets, 1):
            print(f"\nProgress: {i}/{len(self.tickets)}")
            self.analyze_single_ticket(ticket)
        
        print("\n✅ Batch analysis completed!")
    
    def show_analytics_report(self):
        """Display comprehensive analytics report"""
        if not self.analytics.analysis_results:
            print("❌ No analysis results available. Run analysis first.")
            return
        
        print("\n" + "="*80)
        print("📊 COMPREHENSIVE ANALYTICS REPORT")
        print("="*80)
        
        # Summary report
        summary = self.analytics.generate_summary_report()
        
        print(f"\n📋 SUMMARY STATISTICS:")
        print(f"   Total Tickets: {summary['summary']['total_tickets']}")
        print(f"   Analysis Date: {summary['summary']['analysis_date']}")
        print(f"   Escalation Rate: {summary['summary']['escalation_rate']}")
        
        print(f"\n😊 SENTIMENT DISTRIBUTION:")
        for sentiment, percentage in summary['sentiment_analysis']['percentages'].items():
            print(f"   {sentiment.capitalize()}: {percentage}")
        print(f"   Average Confidence: {summary['sentiment_analysis']['avg_confidence']}")
        
        print(f"\n📂 CATEGORY DISTRIBUTION:")
        for category, percentage in summary['category_analysis']['percentages'].items():
            print(f"   {category.replace('_', ' ').title()}: {percentage}")
        print(f"   Top Category: {summary['category_analysis']['top_category']}")
        
        print(f"\n⚡ URGENCY ANALYSIS:")
        for level, count in summary['urgency_analysis']['distribution'].items():
            print(f"   {level.capitalize()}: {count} tickets")
        
        print(f"\n🏢 DEPARTMENT WORKLOAD:")
        for dept, count in summary['operational_insights']['department_workload'].items():
            print(f"   {dept}: {count} tickets")
        
        # Detailed insights
        insights = self.analytics.generate_detailed_insights()
        
        print(f"\n💡 KEY INSIGHTS:")
        print(f"   Sentiment: {insights['sentiment_insight']['message']}")
        print(f"   Categories: {insights['category_insight']['message']}")
        print(f"   Urgency: {insights['urgency_insight']['recommendation']}")
        print(f"   Channels: {insights['channel_insight']['recommendation']}")
        
        print(f"\n🎯 RECOMMENDATIONS:")
        for rec in insights['category_insight']['recommendations']:
            print(f"   • {rec}")
    
    def interactive_menu(self):
        """Main interactive menu"""
        while True:
            print("\n" + "="*60)
            print("🇮🇳 INDIAN E-COMMERCE SENTIMENT ANALYSIS SYSTEM")
            print("="*60)
            print("1. 🔍 Analyze Single Review")
            print("2. 🔄 Run Batch Analysis (All Reviews)")
            print("3. 📊 View Analytics Report")
            print("4. 📋 List All Reviews")
            print("5. 🇮🇳 View Dataset Insights")
            print("6. 💾 Export Results to CSV")
            print("7. 🆕 Analyze Custom Text")
            print("8. 🚪 Exit")
            print("="*60)
            
            try:
                choice = input("\nEnter your choice (1-8): ").strip()
                
                if choice == '1':
                    self.analyze_single_ticket_interactive()
                elif choice == '2':
                    self.run_batch_analysis()
                elif choice == '3':
                    self.show_analytics_report()
                elif choice == '4':
                    self.list_all_tickets()
                elif choice == '5':
                    self.show_dataset_insights()
                elif choice == '6':
                    self.export_results()
                elif choice == '7':
                    self.analyze_custom_text()
                elif choice == '8':
                    print("\n👋 Thank you for using the Sentiment Analysis System!")
                    break
                else:
                    print("❌ Invalid choice. Please select 1-8.")
                
                input("\nPress Enter to continue...")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
                input("Press Enter to continue...")
    
    def analyze_single_ticket_interactive(self):
        """Interactive single ticket analysis"""
        print("\n📋 Available Tickets:")
        for i, ticket in enumerate(self.tickets, 1):
            print(f"  {i}. {ticket['id']} - {ticket['subject']}")
        
        try:
            choice = int(input(f"\nSelect ticket (1-{len(self.tickets)}): "))
            if 1 <= choice <= len(self.tickets):
                ticket = self.tickets[choice - 1]
                result = self.analyze_single_ticket(ticket)
                self.display_ticket_analysis(result)
            else:
                print("❌ Invalid selection.")
        except ValueError:
            print("❌ Please enter a valid number.")
    
    def list_all_tickets(self):
        """List all available tickets"""
        print(f"\n📋 ALL TICKETS ({len(self.tickets)} total):")
        print("-" * 80)
        
        for ticket in self.tickets:
            status = "✅ Analyzed" if ticket['id'] in self.analysis_cache else "⏳ Pending"
            print(f"{ticket['id']} | {ticket['channel']} | {ticket['subject']} | {status}")
    
    def export_results(self):
        """Export analysis results to CSV"""
        if not self.analytics.analysis_results:
            print("❌ No analysis results to export. Run analysis first.")
            return
        
        filename = self.analytics.export_results_to_csv()
        print(f"✅ Results exported to: {filename}")
    
    def analyze_custom_text(self):
        """Analyze custom text input"""
        print("\n📝 Enter custom text for analysis:")
        print("(Type your text and press Enter twice when finished)")
        
        lines = []
        while True:
            line = input()
            if line == "" and lines:
                break
            lines.append(line)
        
        custom_text = "\n".join(lines)
        
        if not custom_text.strip():
            print("❌ No text entered.")
            return
        
        # Create temporary ticket data
        custom_ticket = {
            'id': 'CUSTOM_001',
            'timestamp': '2024-01-01 12:00:00',
            'channel': 'manual_input',
            'subject': 'Custom Analysis',
            'text': custom_text,
            'customer_id': 'CUSTOM_USER'
        }
        
        result = self.analyze_single_ticket(custom_ticket)
        self.display_ticket_analysis(result)
    
    def show_dataset_insights(self):
        """Show detailed dataset insights"""
        print("\n" + "="*60)
        print("🇮🇳 INDIAN E-COMMERCE DATASET INSIGHTS")
        print("="*60)
        
        # Dataset statistics
        stats = self.dataset_loader.get_dataset_statistics()
        
        print(f"\n📊 DATASET OVERVIEW:")
        print(f"   Total Reviews: {stats['total_records']:,}")
        print(f"   Average Review Length: {stats['avg_review_length']:.0f} characters")
        print(f"   Shortest Review: {stats['min_review_length']} characters")
        print(f"   Longest Review: {stats['max_review_length']} characters")
        
        print(f"\n⭐ RATING DISTRIBUTION:")
        for rating, count in stats['rating_distribution'].items():
            percentage = (count / stats['total_records']) * 100
            stars = "⭐" * rating
            print(f"   {stars} ({rating}): {count:,} reviews ({percentage:.1f}%)")
        
        print(f"\n😊 SENTIMENT DISTRIBUTION:")
        for sentiment, count in stats['sentiment_distribution'].items():
            percentage = (count / stats['total_records']) * 100
            emoji = "😊" if sentiment == 'positive' else "😐" if sentiment == 'neutral' else "😞"
            print(f"   {emoji} {sentiment.capitalize()}: {count:,} reviews ({percentage:.1f}%)")
        
        if stats['product_categories']:
            print(f"\n🛍️ TOP PRODUCT CATEGORIES:")
            for product, count in list(stats['product_categories'].items())[:10]:
                print(f"   • {product}: {count:,} reviews")
        
        # Indian context analysis
        indian_context = self.dataset_loader.analyze_indian_context()
        print(f"\n🇮🇳 INDIAN CONTEXT ANALYSIS:")
        print(f"   Indian Products: {indian_context['indian_product_percentage']:.1f}%")
        print(f"   Reviews with Indian Context: {indian_context['indian_context_percentage']:.1f}%")
        
        # Sample reviews by sentiment
        print(f"\n📝 SAMPLE REVIEWS:")
        
        for sentiment in ['positive', 'negative', 'neutral']:
            samples = self.dataset_loader.get_sample_reviews_by_sentiment(sentiment, 2)
            if samples:
                emoji = "😊" if sentiment == 'positive' else "😐" if sentiment == 'neutral' else "😞"
                print(f"\n{emoji} {sentiment.upper()} REVIEWS:")
                for i, sample in enumerate(samples, 1):
                    review_text = str(sample['Review'])[:150]
                    rating = sample['Rate']
                    print(f"   {i}. [{rating}⭐] {review_text}...")
        
        print(f"\n💡 INSIGHTS:")
        negative_pct = stats['sentiment_distribution'].get('negative', 0) / stats['total_records'] * 100
        if negative_pct > 30:
            print(f"   ⚠️  High negative sentiment rate ({negative_pct:.1f}%) - investigate common issues")
        else:
            print(f"   ✅ Negative sentiment rate ({negative_pct:.1f}%) is within acceptable range")
        
        positive_pct = stats['sentiment_distribution'].get('positive', 0) / stats['total_records'] * 100
        print(f"   📈 Customer satisfaction rate: {positive_pct:.1f}%")

def main():
    """Main application entry point"""
    try:
        system = SentimentAnalysisSystem()
        system.interactive_menu()
    except KeyboardInterrupt:
        print("\n\n👋 Application terminated by user.")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()