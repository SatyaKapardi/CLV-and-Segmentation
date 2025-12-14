"""
Report Generator Module
Generates segmentation reports, churn watch lists, and channel reallocation plans
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional
import os


class ReportGenerator:
    """Generates various reports and outputs"""
    
    def __init__(self, output_dir: str = "reports"):
        """
        Initialize report generator
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_segmentation_report(self, rfm_df: pd.DataFrame, 
                                    segment_summary: pd.DataFrame,
                                    output_file: Optional[str] = None) -> str:
        """
        Generate customer segmentation report
        
        Args:
            rfm_df: DataFrame with customer segments
            segment_summary: Summary statistics by segment
            output_file: Optional output file path
        
        Returns:
            Path to generated report
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_dir, f"segmentation_report_{timestamp}.xlsx")
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Customer-level segmentation
            rfm_df.to_excel(writer, sheet_name='Customer Segments', index=False)
            
            # Segment summary
            segment_summary.to_excel(writer, sheet_name='Segment Summary', index=True)
        
        return output_file
    
    def generate_churn_watch_list(self, churn_df: pd.DataFrame,
                                  customer_df: pd.DataFrame,
                                  rfm_df: Optional[pd.DataFrame] = None,
                                  output_file: Optional[str] = None,
                                  risk_threshold: float = 70.0) -> str:
        """
        Generate churn watch list with intervention strategies
        
        Args:
            churn_df: DataFrame with churn risk scores
            customer_df: Customer metrics dataframe
            rfm_df: Optional RFM dataframe with segment information
            output_file: Optional output file path
            risk_threshold: Minimum churn risk to include
        
        Returns:
            Path to generated report
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_dir, f"churn_watch_list_{timestamp}.xlsx")
        
        # Prepare customer data columns (segment may not be in customer_df)
        customer_cols = ['customer_id', 'monetary', 'recency', 'frequency']
        if 'segment' in customer_df.columns:
            customer_cols.append('segment')
        
        # Merge customer data
        watch_list = churn_df.merge(
            customer_df[customer_cols],
            on='customer_id',
            how='left'
        )
        
        # If segment not in customer_df but rfm_df provided, merge segment from rfm_df
        if 'segment' not in watch_list.columns and rfm_df is not None and 'segment' in rfm_df.columns:
            watch_list = watch_list.merge(
                rfm_df[['customer_id', 'segment']],
                on='customer_id',
                how='left'
            )
        
        # Ensure segment column exists (fill with 'Unknown' if missing)
        if 'segment' not in watch_list.columns:
            watch_list['segment'] = 'Unknown'
        else:
            watch_list['segment'] = watch_list['segment'].fillna('Unknown')
        
        # Filter high-risk customers
        high_risk = watch_list[watch_list['churn_risk_score'] >= risk_threshold].copy()
        
        # Add intervention strategy
        def get_intervention_strategy(row):
            risk = row['churn_risk_score']
            segment = row.get('segment', 'Unknown')
            ltv = row.get('monetary', 0)
            
            if risk >= 90:
                return "Urgent: Last chance offer - 30% discount"
            elif risk >= 80:
                return "High priority: Win-back campaign - 20% discount + free shipping"
            elif risk >= 70:
                if segment in ['Champions', 'Loyal'] and ltv > 500:
                    return "VIP retention: Exclusive offer + loyalty points bonus"
                else:
                    return "Reactivation: Personalized offer based on purchase history"
            else:
                return "Monitor: Standard retention email"
        
        high_risk['intervention_strategy'] = high_risk.apply(get_intervention_strategy, axis=1)
        
        # Sort by risk and LTV
        high_risk = high_risk.sort_values(['churn_risk_score', 'monetary'], ascending=[False, False])
        
        # Calculate summary stats
        summary = pd.DataFrame({
            'metric': [
                'Total High-Risk Customers',
                'Total At-Risk LTV',
                'Avg Churn Risk Score',
                'Avg Customer LTV',
                'Estimated Loss if Churned'
            ],
            'value': [
                len(high_risk),
                f"${high_risk['monetary'].sum():,.2f}",
                f"{high_risk['churn_risk_score'].mean():.1f}%",
                f"${high_risk['monetary'].mean():,.2f}",
                f"${(high_risk['monetary'].sum() * high_risk['churn_risk_score'].mean() / 100):,.2f}"
            ]
        })
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            high_risk.to_excel(writer, sheet_name='Churn Watch List', index=False)
            summary.to_excel(writer, sheet_name='Summary', index=False)
        
        return output_file
    
    def generate_channel_reallocation_plan(self, roi_recommendations: pd.DataFrame,
                                          output_file: Optional[str] = None) -> str:
        """
        Generate channel reallocation plan
        
        Args:
            roi_recommendations: DataFrame with reallocation recommendations
            output_file: Optional output file path
        
        Returns:
            Path to generated report
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_dir, f"channel_reallocation_{timestamp}.xlsx")
        
        # Create summary of changes
        changes = roi_recommendations[
            abs(roi_recommendations['budget_change']) > 0.01
        ].copy()
        
        changes_summary = pd.DataFrame({
            'action': [
                'Total Budget Increase',
                'Total Budget Decrease',
                'Net Budget Change',
                'Expected New Customers',
                'Expected Additional CLV'
            ],
            'value': [
                f"${changes[changes['budget_change'] > 0]['budget_change'].sum():,.2f}",
                f"${abs(changes[changes['budget_change'] < 0]['budget_change'].sum()):,.2f}",
                f"${changes['budget_change'].sum():,.2f}",
                f"{changes['expected_new_customers'].sum():,.0f}",
                f"${changes['expected_additional_clv'].sum():,.2f}"
            ]
        })
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            roi_recommendations.to_excel(writer, sheet_name='Reallocation Plan', index=False)
            changes_summary.to_excel(writer, sheet_name='Summary', index=False)
        
        return output_file
    
    def generate_email_campaign_targets(self, rfm_df: pd.DataFrame,
                                        output_file: Optional[str] = None) -> str:
        """
        Generate email campaign targets by segment
        
        Args:
            rfm_df: DataFrame with customer segments
            output_file: Optional output file path
        
        Returns:
            Path to generated report
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_dir, f"email_campaign_targets_{timestamp}.xlsx")
        
        # Define campaign messages by segment
        campaign_messages = {
            'Champions': 'VIP perks, early access to new products, exclusive previews',
            'Loyal': 'Retention emails, exclusive offers, loyalty program benefits',
            'Big Spenders': 'Reactivation campaigns, personalized high-value offers',
            'Promising': 'Nurture sequence, product recommendations, onboarding tips',
            'At-Risk': 'Win-back offers, personalized discounts, "we miss you" messaging',
            'Hibernating': 'Last chance promotions, limited-time offers, reactivation incentives',
            'Lost': 'Remove from active email lists, occasional re-engagement attempts'
        }
        
        # Group by segment
        segment_targets = rfm_df.groupby('segment').agg({
            'customer_id': 'count',
            'monetary': ['mean', 'sum'],
            'recency': 'mean'
        }).reset_index()
        
        segment_targets.columns = ['segment', 'customer_count', 'avg_ltv', 'total_ltv', 'avg_recency']
        segment_targets['campaign_message'] = segment_targets['segment'].map(campaign_messages)
        segment_targets['pct_of_customers'] = (
            segment_targets['customer_count'] / len(rfm_df) * 100
        ).round(1)
        
        # Create customer lists by segment
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            segment_targets.to_excel(writer, sheet_name='Segment Targets', index=False)
            
            for segment in rfm_df['segment'].unique():
                segment_customers = rfm_df[rfm_df['segment'] == segment][
                    ['customer_id', 'recency', 'frequency', 'monetary', 'segment']
                ]
                sheet_name = segment[:31]  # Excel sheet name limit
                segment_customers.to_excel(writer, sheet_name=sheet_name, index=False)
        
        return output_file
    
    def generate_comprehensive_report(self, rfm_df: pd.DataFrame,
                                     clv_df: pd.DataFrame,
                                     churn_df: pd.DataFrame,
                                     segment_summary: pd.DataFrame,
                                     roi_df: pd.DataFrame,
                                     output_file: Optional[str] = None) -> str:
        """
        Generate comprehensive report with all analyses
        
        Args:
            rfm_df: RFM segmentation dataframe
            clv_df: CLV predictions dataframe
            churn_df: Churn risk scores dataframe
            segment_summary: Segment summary statistics
            roi_df: Channel ROI dataframe
            output_file: Optional output file path
        
        Returns:
            Path to generated report
        """
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_dir, f"comprehensive_report_{timestamp}.xlsx")
        
        # Merge all data
        comprehensive = rfm_df.merge(clv_df, on='customer_id', how='left')
        comprehensive = comprehensive.merge(churn_df, on='customer_id', how='left')
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Main customer data
            comprehensive.to_excel(writer, sheet_name='Customer Analysis', index=False)
            
            # Segment summary
            segment_summary.to_excel(writer, sheet_name='Segment Summary', index=True)
            
            # Channel ROI
            roi_df.to_excel(writer, sheet_name='Channel ROI', index=False)
            
            # High-value customers
            high_value = comprehensive.nlargest(100, 'predicted_clv')
            high_value.to_excel(writer, sheet_name='Top 100 Customers', index=False)
            
            # High-risk customers
            high_risk = comprehensive.nlargest(100, 'churn_risk_score')
            high_risk.to_excel(writer, sheet_name='Top 100 At-Risk', index=False)
        
        return output_file

