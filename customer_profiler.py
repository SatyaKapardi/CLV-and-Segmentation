"""
High-Value Customer Profiling Module
Identifies traits that predict best customers
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class CustomerProfiler:
    """Profiles high-value customers to identify predictive traits"""
    
    def __init__(self, customer_df: pd.DataFrame, clv_df: pd.DataFrame):
        """
        Initialize customer profiler
        
        Args:
            customer_df: Customer metrics dataframe
            clv_df: CLV predictions dataframe with predicted_clv column
        """
        self.customer_df = customer_df.copy()
        self.clv_df = clv_df.copy()
        self.profile_df = None
    
    def profile(self, high_value_threshold_percentile: float = 75.0) -> Dict:
        """
        Profile high-value customers
        
        Args:
            high_value_threshold_percentile: Percentile to define "high-value" (default 75th)
        
        Returns:
            Dictionary with profiling insights
        """
        # Merge CLV data
        df = self.customer_df.merge(self.clv_df, on='customer_id', how='left')
        
        # Define high-value customers
        threshold = df['predicted_clv'].quantile(high_value_threshold_percentile / 100.0)
        df['is_high_value'] = df['predicted_clv'] >= threshold
        
        self.profile_df = df
        
        # Generate insights
        insights = {}
        
        # 1. Geographic analysis (if available)
        if 'acquisition_channel' in df.columns:
            insights['channel_analysis'] = self._analyze_by_channel(df)
        
        # 2. First product analysis (if available)
        if 'first_product_category' in df.columns:
            insights['product_analysis'] = self._analyze_by_first_product(df)
        
        # 3. Acquisition channel analysis
        if 'acquisition_channel' in df.columns:
            insights['channel_ltv'] = self._analyze_channel_ltv(df)
        
        # 4. Behavioral traits
        insights['behavioral_traits'] = self._analyze_behavioral_traits(df)
        
        # 5. Email engagement (if available)
        if 'email_engagement_rate' in df.columns:
            insights['email_engagement'] = self._analyze_email_engagement(df)
        
        return insights
    
    def _analyze_by_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze high-value customers by acquisition channel"""
        channel_stats = df.groupby('acquisition_channel').agg({
            'is_high_value': 'mean',
            'predicted_clv': 'mean',
            'customer_id': 'count'
        }).reset_index()
        
        channel_stats.columns = ['acquisition_channel', 'pct_high_value', 'avg_clv', 'total_customers']
        channel_stats['pct_high_value'] = (channel_stats['pct_high_value'] * 100).round(1)
        channel_stats['avg_clv'] = channel_stats['avg_clv'].round(2)
        
        # Calculate multiplier vs overall average
        overall_avg = df['predicted_clv'].mean()
        channel_stats['ltv_multiplier'] = (channel_stats['avg_clv'] / overall_avg).round(2)
        
        return channel_stats.sort_values('avg_clv', ascending=False)
    
    def _analyze_by_first_product(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze high-value customers by first product category"""
        product_stats = df.groupby('first_product_category').agg({
            'is_high_value': 'mean',
            'predicted_clv': 'mean',
            'customer_id': 'count'
        }).reset_index()
        
        product_stats.columns = ['first_product_category', 'pct_high_value', 'avg_clv', 'total_customers']
        product_stats['pct_high_value'] = (product_stats['pct_high_value'] * 100).round(1)
        product_stats['avg_clv'] = product_stats['avg_clv'].round(2)
        
        # Calculate multiplier vs overall average
        overall_avg = df['predicted_clv'].mean()
        product_stats['ltv_multiplier'] = (product_stats['avg_clv'] / overall_avg).round(2)
        
        return product_stats.sort_values('avg_clv', ascending=False)
    
    def _analyze_channel_ltv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze LTV by acquisition channel"""
        return self._analyze_by_channel(df)
    
    def _analyze_behavioral_traits(self, df: pd.DataFrame) -> Dict:
        """Analyze behavioral traits of high-value customers"""
        high_value = df[df['is_high_value'] == True]
        low_value = df[df['is_high_value'] == False]
        
        traits = {}
        
        # Average order value
        traits['avg_order_value'] = {
            'high_value': high_value['avg_order_value'].mean(),
            'low_value': low_value['avg_order_value'].mean(),
            'multiplier': (high_value['avg_order_value'].mean() / 
                          low_value['avg_order_value'].mean() if low_value['avg_order_value'].mean() > 0 else 0)
        }
        
        # Frequency
        traits['frequency'] = {
            'high_value': high_value['frequency'].mean(),
            'low_value': low_value['frequency'].mean(),
            'multiplier': (high_value['frequency'].mean() / 
                          low_value['frequency'].mean() if low_value['frequency'].mean() > 0 else 0)
        }
        
        # Recency (lower is better)
        traits['recency'] = {
            'high_value': high_value['recency'].mean(),
            'low_value': low_value['recency'].mean(),
            'multiplier': (low_value['recency'].mean() / 
                          high_value['recency'].mean() if high_value['recency'].mean() > 0 else 0)
        }
        
        # Days between orders (if available)
        if 'avg_days_between_orders' in df.columns:
            traits['days_between_orders'] = {
                'high_value': high_value['avg_days_between_orders'].mean(),
                'low_value': low_value['avg_days_between_orders'].mean(),
                'multiplier': (low_value['avg_days_between_orders'].mean() / 
                              high_value['avg_days_between_orders'].mean() 
                              if high_value['avg_days_between_orders'].mean() > 0 else 0)
            }
        
        return traits
    
    def _analyze_email_engagement(self, df: pd.DataFrame) -> Dict:
        """Analyze email engagement of high-value customers"""
        high_value = df[df['is_high_value'] == True]
        low_value = df[df['is_high_value'] == False]
        
        return {
            'high_value_engagement': high_value['email_engagement_rate'].mean(),
            'low_value_engagement': low_value['email_engagement_rate'].mean(),
            'difference': (high_value['email_engagement_rate'].mean() - 
                          low_value['email_engagement_rate'].mean())
        }
    
    def get_profile_summary(self) -> str:
        """Generate human-readable profile summary"""
        if self.profile_df is None:
            return "Please run profile() first"
        
        insights = self.profile()
        summary_lines = []
        
        summary_lines.append("=" * 60)
        summary_lines.append("HIGH-VALUE CUSTOMER PROFILE SUMMARY")
        summary_lines.append("=" * 60)
        summary_lines.append("")
        
        # Channel insights
        if 'channel_analysis' in insights:
            summary_lines.append("ACQUISITION CHANNEL ANALYSIS:")
            summary_lines.append("-" * 60)
            for _, row in insights['channel_analysis'].head(3).iterrows():
                summary_lines.append(
                    f"  {row['acquisition_channel']}: "
                    f"{row['pct_high_value']:.1f}% high-value, "
                    f"${row['avg_clv']:.2f} avg CLV "
                    f"({row['ltv_multiplier']:.2f}x average)"
                )
            summary_lines.append("")
        
        # Product insights
        if 'product_analysis' in insights:
            summary_lines.append("FIRST PRODUCT CATEGORY ANALYSIS:")
            summary_lines.append("-" * 60)
            for _, row in insights['product_analysis'].head(3).iterrows():
                summary_lines.append(
                    f"  {row['first_product_category']}: "
                    f"{row['pct_high_value']:.1f}% high-value, "
                    f"${row['avg_clv']:.2f} avg CLV "
                    f"({row['ltv_multiplier']:.2f}x average)"
                )
            summary_lines.append("")
        
        # Behavioral traits
        if 'behavioral_traits' in insights:
            summary_lines.append("BEHAVIORAL TRAITS:")
            summary_lines.append("-" * 60)
            traits = insights['behavioral_traits']
            summary_lines.append(
                f"  Avg Order Value: {traits['avg_order_value']['multiplier']:.2f}x higher"
            )
            summary_lines.append(
                f"  Frequency: {traits['frequency']['multiplier']:.2f}x higher"
            )
            summary_lines.append(
                f"  Recency: {traits['recency']['multiplier']:.2f}x more recent"
            )
            summary_lines.append("")
        
        return "\n".join(summary_lines)

