import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import re
from datetime import datetime

class DatasetLoader:
    
    def __init__(self, dataset_path: str = "Dataset.csv"):
        self.dataset_path = dataset_path
        self.df = None
        self.processed_data = []
        
    def load_dataset(self, sample_size: int = None) -> pd.DataFrame:
        print(f"📊 Loading dataset from {self.dataset_path}...")
        
        try:
            # Load with latin-1 encoding to handle special characters
            self.df = pd.read_csv(self.dataset_path, encoding='latin-1', low_memory=False)
            
            print(f"✅ Dataset loaded successfully!")
            print(f"📈 Total records: {len(self.df):,}")
            print(f"📋 Columns: {list(self.df.columns)}")
            
            # Clean the dataset
            self.df = self._clean_dataset()
            
            # Sample if requested
            if sample_size and sample_size < len(self.df):
                print(f"🎯 Sampling {sample_size:,} records for analysis...")
                self.df = self.df.sample(n=sample_size, random_state=42).reset_index(drop=True)
            
            print(f"📊 Final dataset size: {len(self.df):,} records")
            
            return self.df
            
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            return None
    
    def _clean_dataset(self) -> pd.DataFrame:
        """Clean and preprocess the dataset"""
        print("🧹 Cleaning dataset...")
        
        df = self.df.copy()
        
        # Remove rows with missing reviews
        initial_count = len(df)
        df = df.dropna(subset=['Review'])
        df = df[df['Review'].str.strip() != '']
        
        # Clean rating column - keep only string representations of 1-5
        df = df[df['Rate'].astype(str).isin(['1', '2', '3', '4', '5'])]
        df['Rate'] = df['Rate'].astype(int)
        
        # Remove very short reviews (less than 10 characters)
        df = df[df['Review'].str.len() >= 10]
        
        # Clean product names
        if 'Product_name' in df.columns:
            df['Product_name'] = df['Product_name'].fillna('Unknown Product')
        
        # Reset index
        df = df.reset_index(drop=True)
        
        cleaned_count = len(df)
        removed_count = initial_count - cleaned_count
        
        print(f"🗑️  Removed {removed_count:,} invalid records")
        print(f"✅ Clean dataset: {cleaned_count:,} records")
        
        return df
    
    def get_dataset_statistics(self) -> Dict:
        """Get comprehensive dataset statistics"""
        if self.df is None:
            return {"error": "Dataset not loaded"}
        
        # Rating distribution
        rating_dist = self.df['Rate'].value_counts().sort_index().to_dict()
        
        # Sentiment mapping based on ratings
        sentiment_mapping = {1: 'negative', 2: 'negative', 3: 'neutral', 4: 'positive', 5: 'positive'}
        self.df['sentiment'] = self.df['Rate'].map(sentiment_mapping)
        sentiment_dist = self.df['sentiment'].value_counts().to_dict()
        
        # Review length statistics
        self.df['review_length'] = self.df['Review'].str.len()
        
        # Product categories (if available)
        product_categories = {}
        if 'Product_name' in self.df.columns:
            # Extract product types from product names
            product_types = self.df['Product_name'].str.extract(r'(\w+)')[0].value_counts().head(10).to_dict()
            product_categories = product_types
        
        return {
            'total_records': len(self.df),
            'rating_distribution': rating_dist,
            'sentiment_distribution': sentiment_dist,
            'avg_review_length': self.df['review_length'].mean(),
            'min_review_length': self.df['review_length'].min(),
            'max_review_length': self.df['review_length'].max(),
            'product_categories': product_categories,
            'columns': list(self.df.columns)
        }
    
    def convert_to_tickets(self, max_tickets: int = 1000) -> List[Dict]:
        """
        Convert dataset to ticket format for sentiment analysis
        
        Args:
            max_tickets: Maximum number of tickets to convert
            
        Returns:
            List of ticket dictionaries
        """
        if self.df is None:
            print("❌ Dataset not loaded. Call load_dataset() first.")
            return []
        
        print(f"🎫 Converting {min(max_tickets, len(self.df))} reviews to ticket format...")
        
        tickets = []
        
        # Sample data for conversion
        sample_df = self.df.head(max_tickets) if max_tickets < len(self.df) else self.df
        
        for idx, row in sample_df.iterrows():
            # Map rating to sentiment
            rating = row['Rate']
            if rating <= 2:
                expected_sentiment = 'negative'
            elif rating == 3:
                expected_sentiment = 'neutral'
            else:
                expected_sentiment = 'positive'
            
            # Determine channel based on review characteristics
            review_text = str(row['Review'])
            if len(review_text) > 200:
                channel = 'email'
            elif len(review_text) > 100:
                channel = 'website'
            else:
                channel = 'mobile_app'
            
            # Create ticket
            ticket = {
                'id': f'REVIEW_{idx+1:06d}',
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'channel': channel,
                'subject': f"Product Review - {row.get('Product_name', 'Product')}"[:50],
                'text': review_text,
                'customer_id': f'CUSTOMER_{(idx % 10000) + 1:05d}',
                'rating': rating,
                'expected_sentiment': expected_sentiment,
                'product_name': row.get('Product_name', 'Unknown Product'),
                'price': row.get('Price', 'N/A')
            }
            
            tickets.append(ticket)
        
        print(f"✅ Converted {len(tickets)} reviews to tickets")
        
        # Show distribution
        sentiment_counts = {}
        for ticket in tickets:
            sentiment = ticket['expected_sentiment']
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        print(f"📊 Sentiment distribution:")
        for sentiment, count in sentiment_counts.items():
            percentage = (count / len(tickets)) * 100
            print(f"   {sentiment.capitalize()}: {count} ({percentage:.1f}%)")
        
        return tickets
    
    def get_sample_reviews_by_sentiment(self, sentiment: str, count: int = 5) -> List[Dict]:
        """
        Get sample reviews for a specific sentiment
        
        Args:
            sentiment: 'positive', 'negative', or 'neutral'
            count: Number of samples to return
            
        Returns:
            List of sample reviews
        """
        if self.df is None:
            return []
        
        # Map sentiment to ratings
        if sentiment == 'positive':
            rating_filter = self.df['Rate'].isin([4, 5])
        elif sentiment == 'negative':
            rating_filter = self.df['Rate'].isin([1, 2])
        else:  # neutral
            rating_filter = self.df['Rate'] == 3
        
        filtered_df = self.df[rating_filter]
        
        if len(filtered_df) == 0:
            return []
        
        samples = filtered_df.sample(n=min(count, len(filtered_df))).to_dict('records')
        
        return samples
    
    def analyze_indian_context(self) -> Dict:
        """
        Analyze Indian-specific aspects of the dataset
        
        Returns:
            Dictionary with Indian context insights
        """
        if self.df is None:
            return {"error": "Dataset not loaded"}
        
        insights = {}
        
        # Look for Indian brands/products
        indian_keywords = [
            'bajaj', 'crompton', 'havells', 'orient', 'usha', 'maharaja',
            'prestige', 'pigeon', 'butterfly', 'preethi', 'sumeet',
            'voltas', 'godrej', 'whirlpool', 'lg', 'samsung'
        ]
        
        indian_products = 0
        for keyword in indian_keywords:
            if 'Product_name' in self.df.columns:
                count = self.df['Product_name'].str.contains(keyword, case=False, na=False).sum()
                indian_products += count
        
        # Look for Indian context in reviews
        indian_review_keywords = [
            'rupee', 'rs', '₹', 'paisa', 'diwali', 'festival', 'monsoon',
            'summer', 'indian', 'india', 'hindi', 'delivery', 'flipkart',
            'amazon', 'cash on delivery', 'cod'
        ]
        
        indian_context_reviews = 0
        for keyword in indian_review_keywords:
            count = self.df['Review'].str.contains(keyword, case=False, na=False).sum()
            indian_context_reviews += count
        
        insights = {
            'indian_products_count': indian_products,
            'indian_context_reviews': indian_context_reviews,
            'total_reviews': len(self.df),
            'indian_product_percentage': (indian_products / len(self.df)) * 100,
            'indian_context_percentage': (indian_context_reviews / len(self.df)) * 100
        }
        
        return insights