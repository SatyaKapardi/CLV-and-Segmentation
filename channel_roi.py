"""
Acquisition Channel ROI Analysis Module
Calculates LTV:CAC ratios and recommends budget reallocation
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


class ChannelROIAnalyzer:
    """Analyzes ROI by acquisition channel"""
    
    def __init__(self, customer_df: pd.DataFrame, clv_df: pd.DataFrame,
                 cac_data: Optional[Dict[str, float]] = None):
        """
        Initialize channel ROI analyzer
        
        Args:
            customer_df: Customer metrics dataframe
            clv_df: CLV predictions dataframe
            cac_data: Dictionary mapping channel names to CAC values.
                     If None, will estimate based on channel performance.
        """
        self.customer_df = customer_df.copy()
        self.clv_df = clv_df.copy()
        self.cac_data = cac_data
        self.roi_df = None
    
    def analyze(self) -> pd.DataFrame:
        """Calculate ROI metrics by channel"""
        if 'acquisition_channel' not in self.customer_df.columns:
            raise ValueError("acquisition_channel column required for ROI analysis")
        
        # Merge CLV data
        df = self.customer_df.merge(self.clv_df, on='customer_id', how='left')
        
        # Calculate channel-level metrics
        channel_stats = df.groupby('acquisition_channel').agg({
            'customer_id': 'count',
            'predicted_clv': ['mean', 'sum'],
            'monetary': 'mean',
            'frequency': 'mean'
        }).reset_index()
        
        channel_stats.columns = [
            'acquisition_channel', 'customers', 'avg_clv', 'total_clv', 
            'avg_historical_spend', 'avg_frequency'
        ]
        
        # Get or estimate CAC
        if self.cac_data:
            channel_stats['cac'] = channel_stats['acquisition_channel'].map(self.cac_data)
        else:
            # Estimate CAC based on channel performance (lower performing = higher CAC estimate)
            # This is a heuristic - in practice, you'd have actual CAC data
            avg_clv = channel_stats['avg_clv'].mean()
            channel_stats['cac'] = channel_stats['avg_clv'].apply(
                lambda x: max(5, x * 0.03)  # Estimate CAC as 3% of CLV, min $5
            )
        
        # Calculate ROI metrics
        channel_stats['ltv_cac_ratio'] = (channel_stats['avg_clv'] / channel_stats['cac']).round(2)
        channel_stats['roi_percent'] = ((channel_stats['avg_clv'] - channel_stats['cac']) / 
                                       channel_stats['cac'] * 100).round(1)
        channel_stats['total_roi'] = (channel_stats['total_clv'] - 
                                     (channel_stats['customers'] * channel_stats['cac'])).round(2)
        
        # Calculate efficiency score (customers per $1000 spent)
        channel_stats['customers_per_1k'] = (channel_stats['customers'] / 
                                            (channel_stats['cac'] * channel_stats['customers'] / 1000)).round(1)
        
        self.roi_df = channel_stats.sort_values('ltv_cac_ratio', ascending=False)
        
        return self.roi_df
    
    def get_reallocation_recommendations(self, current_budget: Optional[Dict[str, float]] = None,
                                        total_budget: Optional[float] = None) -> pd.DataFrame:
        """
        Generate budget reallocation recommendations
        
        Args:
            current_budget: Dictionary mapping channels to current budget allocation
            total_budget: Total budget to allocate (if None, uses sum of current_budget)
        
        Returns:
            DataFrame with reallocation recommendations
        """
        if self.roi_df is None:
            self.analyze()
        
        recommendations = self.roi_df.copy()
        
        if current_budget:
            recommendations['current_budget'] = recommendations['acquisition_channel'].map(
                current_budget
            ).fillna(0)
            
            if total_budget is None:
                total_budget = sum(current_budget.values())
        else:
            # If no current budget, assume equal allocation
            recommendations['current_budget'] = total_budget / len(recommendations) if total_budget else 0
        
        # Allocate budget based on LTV:CAC ratio (weighted)
        total_ltv_cac = recommendations['ltv_cac_ratio'].sum()
        recommendations['recommended_budget'] = (
            recommendations['ltv_cac_ratio'] / total_ltv_cac * total_budget
        ).round(2)
        
        recommendations['budget_change'] = (
            recommendations['recommended_budget'] - recommendations['current_budget']
        ).round(2)
        
        recommendations['budget_change_pct'] = (
            (recommendations['budget_change'] / recommendations['current_budget'] * 100)
            .replace([np.inf, -np.inf], 0)
            .fillna(0)
            .round(1)
        )
        
        # Calculate expected impact
        recommendations['expected_new_customers'] = (
            recommendations['recommended_budget'] / recommendations['cac']
        ).round(0)
        
        recommendations['expected_additional_clv'] = (
            recommendations['expected_new_customers'] * recommendations['avg_clv']
        ).round(2)
        
        return recommendations.sort_values('budget_change', ascending=False)
    
    def get_summary(self) -> str:
        """Generate human-readable ROI summary"""
        if self.roi_df is None:
            return "Please run analyze() first"
        
        summary_lines = []
        summary_lines.append("=" * 70)
        summary_lines.append("ACQUISITION CHANNEL ROI ANALYSIS")
        summary_lines.append("=" * 70)
        summary_lines.append("")
        
        for _, row in self.roi_df.iterrows():
            summary_lines.append(f"{row['acquisition_channel']}:")
            summary_lines.append(f"  Customers: {int(row['customers'])}")
            summary_lines.append(f"  CAC: ${row['cac']:.2f}")
            summary_lines.append(f"  Avg CLV: ${row['avg_clv']:.2f}")
            summary_lines.append(f"  LTV:CAC Ratio: {row['ltv_cac_ratio']:.2f}x")
            summary_lines.append(f"  ROI: {row['roi_percent']:.1f}%")
            summary_lines.append(f"  Total ROI: ${row['total_roi']:,.2f}")
            summary_lines.append("")
        
        return "\n".join(summary_lines)

