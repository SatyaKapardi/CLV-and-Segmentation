"""
CLV & Segmentation Engine - Main Execution Script
Orchestrates all analyses and generates reports
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

# Import all modules
from data_processor import DataProcessor
from rfm_segmentation import RFMSegmenter
from clv_predictor import CLVPredictor
from churn_scorer import ChurnScorer
from cohort_analyzer import CohortAnalyzer
from customer_profiler import CustomerProfiler
from channel_roi import ChannelROIAnalyzer
from report_generator import ReportGenerator
from sample_data_generator import generate_sample_data, generate_sample_cac_data


class CLVSegmentationEngine:
    """Main engine that orchestrates all analyses"""
    
    def __init__(self, transaction_df: pd.DataFrame, cac_data: dict = None):
        """
        Initialize the engine
        
        Args:
            transaction_df: Transaction history dataframe
            cac_data: Optional dictionary mapping channels to CAC values
        """
        self.transaction_df = transaction_df.copy()
        self.cac_data = cac_data
        
        # Processed data
        self.customer_df = None
        self.rfm_df = None
        self.clv_df = None
        self.churn_df = None
        
        # Analysis results
        self.segment_summary = None
        self.cohort_analysis = None
        self.customer_profile = None
        self.roi_analysis = None
        
        # Report generator
        self.report_generator = ReportGenerator()
    
    def run_full_analysis(self):
        """Run complete analysis pipeline"""
        print("=" * 70)
        print("CLV & SEGMENTATION ENGINE - FULL ANALYSIS")
        print("=" * 70)
        print()
        
        # Step 1: Process data
        print("Step 1: Processing transaction data...")
        processor = DataProcessor(self.transaction_df)
        self.customer_df = processor.process()
        print(f"  [OK] Processed {len(self.customer_df)} customers")
        print()
        
        # Step 2: RFM Segmentation
        print("Step 2: Performing RFM segmentation...")
        segmenter = RFMSegmenter(self.customer_df)
        self.rfm_df = segmenter.segment()
        self.segment_summary = segmenter.get_segment_summary()
        print(f"  [OK] Segmented into {self.rfm_df['segment'].nunique()} segments")
        print(f"  [OK] Segment distribution:")
        for segment, count in self.rfm_df['segment'].value_counts().head(5).items():
            pct = count / len(self.rfm_df) * 100
            print(f"    - {segment}: {count} customers ({pct:.1f}%)")
        print()
        
        # Step 3: CLV Prediction
        print("Step 3: Predicting Customer Lifetime Value...")
        clv_predictor = CLVPredictor(self.customer_df, self.transaction_df)
        self.clv_df = clv_predictor.predict()
        print(f"  [OK] Predicted CLV for {len(self.clv_df)} customers")
        print(f"  [OK] Average predicted CLV: ${self.clv_df['predicted_clv'].mean():.2f}")
        print(f"  [OK] Total predicted CLV: ${self.clv_df['predicted_clv'].sum():,.2f}")
        print()
        
        # Step 4: Churn Risk Scoring
        print("Step 4: Calculating churn risk scores...")
        churn_scorer = ChurnScorer(self.customer_df, self.transaction_df)
        self.churn_df = churn_scorer.score()
        high_risk_count = len(self.churn_df[self.churn_df['churn_risk_score'] >= 70])
        print(f"  [OK] Scored {len(self.churn_df)} customers")
        print(f"  [OK] High-risk customers (>=70%): {high_risk_count}")
        if high_risk_count > 0:
            high_risk_ltv = self.churn_df.merge(
                self.customer_df[['customer_id', 'monetary']],
                on='customer_id'
            )
            high_risk_ltv = high_risk_ltv[high_risk_ltv['churn_risk_score'] >= 70]
            total_at_risk_ltv = high_risk_ltv['monetary'].sum()
            print(f"  [OK] Total at-risk LTV: ${total_at_risk_ltv:,.2f}")
        print()
        
        # Step 5: Cohort Retention Analysis
        print("Step 5: Analyzing cohort retention...")
        cohort_analyzer = CohortAnalyzer(self.transaction_df)
        self.cohort_analysis = cohort_analyzer.analyze()
        retention_summary = cohort_analyzer.get_retention_summary(periods=[1, 3, 6])
        print(f"  [OK] Analyzed {retention_summary.shape[0]} cohorts")
        print(f"  [OK] Average 3-month retention: {retention_summary['3 months'].mean():.1f}%")
        print()
        
        # Step 6: Customer Profiling
        print("Step 6: Profiling high-value customers...")
        profiler = CustomerProfiler(self.customer_df, self.clv_df)
        self.customer_profile = profiler.profile()
        print("  [OK] Profile insights generated")
        if 'channel_analysis' in self.customer_profile:
            top_channel = self.customer_profile['channel_analysis'].iloc[0]
            print(f"  [OK] Top channel: {top_channel['acquisition_channel']} "
                  f"({top_channel['ltv_multiplier']:.2f}x average LTV)")
        print()
        
        # Step 7: Channel ROI Analysis
        if 'acquisition_channel' in self.customer_df.columns:
            print("Step 7: Analyzing acquisition channel ROI...")
            roi_analyzer = ChannelROIAnalyzer(self.customer_df, self.clv_df, self.cac_data)
            self.roi_analysis = roi_analyzer.analyze()
            print(f"  [OK] Analyzed {len(self.roi_analysis)} channels")
            top_channel = self.roi_analysis.iloc[0]
            print(f"  [OK] Best ROI channel: {top_channel['acquisition_channel']} "
                  f"({top_channel['ltv_cac_ratio']:.2f}x LTV:CAC)")
            print()
        
        print("=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print()
    
    def generate_reports(self):
        """Generate all reports"""
        print("Generating reports...")
        print()
        
        reports = {}
        
        # Segmentation report
        print("  [*] Generating segmentation report...")
        reports['segmentation'] = self.report_generator.generate_segmentation_report(
            self.rfm_df, self.segment_summary
        )
        print(f"    [OK] Saved to: {reports['segmentation']}")
        
        # Churn watch list
        print("  [*] Generating churn watch list...")
        reports['churn'] = self.report_generator.generate_churn_watch_list(
            self.churn_df, self.customer_df, self.rfm_df
        )
        print(f"    [OK] Saved to: {reports['churn']}")
        
        # Channel reallocation plan
        if self.roi_analysis is not None:
            print("  [*] Generating channel reallocation plan...")
            # Example: assume current budget allocation
            current_budget = {row['acquisition_channel']: 10000 
                            for _, row in self.roi_analysis.iterrows()}
            reallocation = ChannelROIAnalyzer(
                self.customer_df, self.clv_df, self.cac_data
            ).get_reallocation_recommendations(
                current_budget=current_budget, total_budget=sum(current_budget.values())
            )
            reports['reallocation'] = self.report_generator.generate_channel_reallocation_plan(
                reallocation
            )
            print(f"    [OK] Saved to: {reports['reallocation']}")
        
        # Email campaign targets
        print("  [*] Generating email campaign targets...")
        reports['email'] = self.report_generator.generate_email_campaign_targets(self.rfm_df)
        print(f"    [OK] Saved to: {reports['email']}")
        
        # Comprehensive report
        print("  [*] Generating comprehensive report...")
        reports['comprehensive'] = self.report_generator.generate_comprehensive_report(
            self.rfm_df, self.clv_df, self.churn_df, 
            self.segment_summary, self.roi_analysis if self.roi_analysis is not None else pd.DataFrame()
        )
        print(f"    [OK] Saved to: {reports['comprehensive']}")
        
        print()
        print("=" * 70)
        print("ALL REPORTS GENERATED")
        print("=" * 70)
        print()
        
        return reports
    
    def print_summary(self):
        """Print analysis summary"""
        print("=" * 70)
        print("ANALYSIS SUMMARY")
        print("=" * 70)
        print()
        
        # Customer overview
        print(f"Total Customers: {len(self.customer_df):,}")
        print(f"Total Transactions: {len(self.transaction_df):,}")
        print()
        
        # Segment breakdown
        print("SEGMENT BREAKDOWN:")
        print("-" * 70)
        for segment, count in self.rfm_df['segment'].value_counts().items():
            pct = count / len(self.rfm_df) * 100
            segment_data = self.rfm_df[self.rfm_df['segment'] == segment]
            avg_clv = self.clv_df.merge(segment_data[['customer_id']], on='customer_id')['predicted_clv'].mean()
            print(f"  {segment:20s}: {count:5d} ({pct:5.1f}%) | Avg CLV: ${avg_clv:,.2f}")
        print()
        
        # Top insights
        print("KEY INSIGHTS:")
        print("-" * 70)
        
        # High-value customers
        top_customers = self.clv_df.nlargest(10, 'predicted_clv')
        print(f"  - Top 10 customers represent ${top_customers['predicted_clv'].sum():,.2f} in predicted CLV")
        
        # High-risk customers
        high_risk = self.churn_df[self.churn_df['churn_risk_score'] >= 70]
        if len(high_risk) > 0:
            high_risk_merged = high_risk.merge(
                self.customer_df[['customer_id', 'monetary']], on='customer_id'
            )
            print(f"  - {len(high_risk):,} customers have >=70% churn risk")
            print(f"    Representing ${high_risk_merged['monetary'].sum():,.2f} in historical LTV")
        
        # Channel ROI
        if self.roi_analysis is not None:
            best_channel = self.roi_analysis.iloc[0]
            worst_channel = self.roi_analysis.iloc[-1]
            print(f"  - Best channel: {best_channel['acquisition_channel']} "
                  f"({best_channel['ltv_cac_ratio']:.2f}x LTV:CAC)")
            print(f"  - Worst channel: {worst_channel['acquisition_channel']} "
                  f"({worst_channel['ltv_cac_ratio']:.2f}x LTV:CAC)")
        
        print()
        print("=" * 70)


def main():
    """Main execution function"""
    import sys
    
    # Check if data file provided
    if len(sys.argv) > 1:
        data_file = sys.argv[1]
        print(f"Loading data from {data_file}...")
        transaction_df = pd.read_csv(data_file)
        transaction_df['order_date'] = pd.to_datetime(transaction_df['order_date'])
    else:
        # Generate sample data
        print("No data file provided. Generating sample data...")
        transaction_df = generate_sample_data(n_customers=1000, n_transactions=5000)
        print(f"Generated {len(transaction_df)} transactions for {transaction_df['customer_id'].nunique()} customers")
        print()
    
    # Get CAC data if available
    cac_data = None
    if 'acquisition_channel' in transaction_df.columns:
        cac_data = generate_sample_cac_data()
    
    # Initialize and run engine
    engine = CLVSegmentationEngine(transaction_df, cac_data)
    engine.run_full_analysis()
    engine.print_summary()
    
    # Generate reports
    reports = engine.generate_reports()
    
    print("\n" + "=" * 70)
    print("SUCCESS! All analyses complete and reports generated.")
    print("=" * 70)
    print("\nGenerated Reports:")
    for report_type, report_path in reports.items():
        print(f"  - {report_type}: {report_path}")


if __name__ == "__main__":
    main()

