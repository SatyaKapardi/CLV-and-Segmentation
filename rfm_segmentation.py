"""
RFM Segmentation Module
Segments customers into 5-8 groups based on Recency, Frequency, Monetary values
"""

import pandas as pd
import numpy as np
from typing import Dict


class RFMSegmenter:
    """Segments customers using RFM analysis"""
    
    # Segment definitions
    SEGMENT_DEFINITIONS = {
        'Champions': {
            'description': 'High recency, frequency, monetary → VIP perks, early access',
            'r_score': [4, 5],
            'f_score': [4, 5],
            'm_score': [4, 5]
        },
        'Loyal': {
            'description': 'Frequent buyers → retention emails, exclusive offers',
            'r_score': [3, 4, 5],
            'f_score': [4, 5],
            'm_score': [2, 3, 4]
        },
        'Big Spenders': {
            'description': 'High $ but infrequent → reactivation campaigns',
            'r_score': [1, 2, 3],
            'f_score': [1, 2],
            'm_score': [4, 5]
        },
        'Promising': {
            'description': 'New but strong start → nurture sequence',
            'r_score': [4, 5],
            'f_score': [2, 3],
            'm_score': [2, 3, 4]
        },
        'At-Risk': {
            'description': 'Used to be good, declining → win-back offers',
            'r_score': [2, 3],
            'f_score': [3, 4],
            'm_score': [3, 4]
        },
        'Hibernating': {
            'description': 'Haven\'t bought in 3-6 months → last chance promo',
            'r_score': [1, 2],
            'f_score': [2, 3],
            'm_score': [2, 3]
        },
        'Lost': {
            'description': '6+ months inactive → remove from email lists',
            'r_score': [1],
            'f_score': [1, 2],
            'm_score': [1, 2]
        }
    }
    
    def __init__(self, customer_df: pd.DataFrame):
        """
        Initialize with customer metrics dataframe
        
        Required columns:
        - recency: Days since last purchase
        - frequency: Number of orders
        - monetary: Total spend
        """
        self.customer_df = customer_df.copy()
        self.rfm_df = None
    
    def segment(self) -> pd.DataFrame:
        """Perform RFM segmentation"""
        # Calculate RFM scores (1-5 scale)
        self._calculate_rfm_scores()
        
        # Assign segments
        self._assign_segments()
        
        return self.rfm_df
    
    def _calculate_rfm_scores(self):
        """Calculate R, F, M scores using quintiles"""
        df = self.customer_df.copy()
        
        # Recency: Lower is better (more recent = higher score)
        # So we reverse the ranking
        df['r_score'] = pd.qcut(
            df['recency'].rank(method='first', ascending=False),
            q=5,
            labels=[5, 4, 3, 2, 1],
            duplicates='drop'
        ).astype(int)
        
        # Frequency: Higher is better
        df['f_score'] = pd.qcut(
            df['frequency'].rank(method='first'),
            q=5,
            labels=[1, 2, 3, 4, 5],
            duplicates='drop'
        ).astype(int)
        
        # Monetary: Higher is better
        df['m_score'] = pd.qcut(
            df['monetary'].rank(method='first'),
            q=5,
            labels=[1, 2, 3, 4, 5],
            duplicates='drop'
        ).astype(int)
        
        self.rfm_df = df
    
    def _assign_segments(self):
        """Assign customers to segments based on RFM scores"""
        def get_segment(row):
            r, f, m = row['r_score'], row['f_score'], row['m_score']
            
            # Check each segment definition
            for segment_name, definition in self.SEGMENT_DEFINITIONS.items():
                if (r in definition['r_score'] and 
                    f in definition['f_score'] and 
                    m in definition['m_score']):
                    return segment_name
            
            # Default: assign based on recency if no match
            if r <= 2:
                return 'Lost' if f <= 2 else 'Hibernating'
            elif r >= 4 and f >= 4:
                return 'Champions' if m >= 4 else 'Loyal'
            else:
                return 'At-Risk'
        
        self.rfm_df['segment'] = self.rfm_df.apply(get_segment, axis=1)
        
        # Add segment descriptions
        segment_descriptions = {name: defn['description'] 
                               for name, defn in self.SEGMENT_DEFINITIONS.items()}
        self.rfm_df['segment_description'] = self.rfm_df['segment'].map(segment_descriptions)
    
    def get_segment_summary(self) -> pd.DataFrame:
        """Get summary statistics by segment"""
        if self.rfm_df is None:
            self.segment()
        
        summary = self.rfm_df.groupby('segment').agg({
            'customer_id': 'count',
            'recency': 'mean',
            'frequency': 'mean',
            'monetary': ['mean', 'sum'],
            'r_score': 'mean',
            'f_score': 'mean',
            'm_score': 'mean'
        }).round(2)
        
        summary.columns = ['count', 'avg_recency', 'avg_frequency', 'avg_monetary', 'total_monetary', 
                          'avg_r_score', 'avg_f_score', 'avg_m_score']
        summary['pct_of_customers'] = (summary['count'] / len(self.rfm_df) * 100).round(1)
        
        return summary.sort_values('total_monetary', ascending=False)
    
    def get_segment_definitions(self) -> Dict:
        """Return segment definitions"""
        return self.SEGMENT_DEFINITIONS

