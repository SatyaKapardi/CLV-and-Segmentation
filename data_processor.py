"""
Data Processing Pipeline for CLV & Segmentation Engine
Handles loading, cleaning, and transforming customer transaction data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional


class DataProcessor:
    """Processes raw transaction data into analysis-ready format"""
    
    def __init__(self, transaction_df: pd.DataFrame):
        """
        Initialize with transaction dataframe
        
        Expected columns:
        - customer_id: Unique customer identifier
        - order_date: Date of purchase
        - order_value: Monetary value of order
        - acquisition_channel: Channel where customer was acquired (optional)
        - product_category: Product category purchased (optional)
        - email_engaged: Whether customer engaged with emails (optional)
        """
        self.transaction_df = transaction_df.copy()
        self.customer_df = None
        
    def process(self) -> pd.DataFrame:
        """Main processing pipeline"""
        # Clean data
        self._clean_data()
        
        # Calculate customer metrics
        self._calculate_customer_metrics()
        
        return self.customer_df
    
    def _clean_data(self):
        """Clean and validate transaction data"""
        # Convert order_date to datetime
        self.transaction_df['order_date'] = pd.to_datetime(self.transaction_df['order_date'])
        
        # Remove invalid records
        self.transaction_df = self.transaction_df[
            (self.transaction_df['order_value'] > 0) &
            (self.transaction_df['order_date'].notna())
        ].copy()
        
        # Sort by date
        self.transaction_df = self.transaction_df.sort_values('order_date')
    
    def _calculate_customer_metrics(self):
        """Calculate RFM and other customer-level metrics"""
        today = datetime.now()
        
        # Basic RFM metrics
        customer_metrics = self.transaction_df.groupby('customer_id').agg({
            'order_date': ['max', 'min', 'count'],
            'order_value': 'sum'
        }).reset_index()
        
        customer_metrics.columns = ['customer_id', 'last_order_date', 'first_order_date', 'frequency', 'monetary']
        
        # Recency (days since last purchase)
        customer_metrics['recency'] = (today - customer_metrics['last_order_date']).dt.days
        
        # Customer age (days since first purchase)
        customer_metrics['customer_age_days'] = (today - customer_metrics['first_order_date']).dt.days
        
        # Average order value
        customer_metrics['avg_order_value'] = customer_metrics['monetary'] / customer_metrics['frequency']
        
        # Days between orders (for customers with multiple orders)
        multi_order_customers = self.transaction_df[
            self.transaction_df.groupby('customer_id')['customer_id'].transform('count') > 1
        ]
        
        if len(multi_order_customers) > 0:
            days_between = multi_order_customers.groupby('customer_id')['order_date'].apply(
                lambda x: x.diff().dt.days.mean() if len(x) > 1 else np.nan
            ).reset_index(name='avg_days_between_orders')
            customer_metrics = customer_metrics.merge(days_between, on='customer_id', how='left')
        else:
            customer_metrics['avg_days_between_orders'] = np.nan
        
        # Acquisition channel (most common channel for customer)
        if 'acquisition_channel' in self.transaction_df.columns:
            channel = self.transaction_df.groupby('customer_id')['acquisition_channel'].first().reset_index()
            customer_metrics = customer_metrics.merge(channel, on='customer_id', how='left')
        
        # First product category
        if 'product_category' in self.transaction_df.columns:
            first_product = self.transaction_df.sort_values('order_date').groupby('customer_id')['product_category'].first().reset_index()
            first_product.columns = ['customer_id', 'first_product_category']
            customer_metrics = customer_metrics.merge(first_product, on='customer_id', how='left')
        
        # Email engagement rate
        if 'email_engaged' in self.transaction_df.columns:
            email_engagement = self.transaction_df.groupby('customer_id')['email_engaged'].mean().reset_index()
            email_engagement.columns = ['customer_id', 'email_engagement_rate']
            customer_metrics = customer_metrics.merge(email_engagement, on='customer_id', how='left')
        
        self.customer_df = customer_metrics
    
    def get_transaction_df(self) -> pd.DataFrame:
        """Return processed transaction dataframe"""
        return self.transaction_df
    
    def get_customer_df(self) -> pd.DataFrame:
        """Return customer-level metrics dataframe"""
        return self.customer_df

