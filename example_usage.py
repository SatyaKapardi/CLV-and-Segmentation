"""
Example usage of the CLV & Segmentation Engine
Demonstrates how to use the engine with your own data
"""

import pandas as pd
from main import CLVSegmentationEngine
from sample_data_generator import generate_sample_data, generate_sample_cac_data

# Example 1: Using sample data
print("=" * 70)
print("EXAMPLE 1: Using Sample Data")
print("=" * 70)
print()

# Generate sample data
transaction_df = generate_sample_data(n_customers=500, n_transactions=2500)
cac_data = generate_sample_cac_data()

# Initialize engine
engine = CLVSegmentationEngine(transaction_df, cac_data)

# Run full analysis
engine.run_full_analysis()

# Print summary
engine.print_summary()

# Generate reports
reports = engine.generate_reports()

print("\n" + "=" * 70)
print("Reports generated:")
for report_type, report_path in reports.items():
    print(f"  - {report_type}: {report_path}")
print("=" * 70)

# Example 2: Using your own CSV file
print("\n" + "=" * 70)
print("EXAMPLE 2: Using Your Own CSV File")
print("=" * 70)
print()
print("""
# Load your data
transaction_df = pd.read_csv('your_transaction_data.csv')
transaction_df['order_date'] = pd.to_datetime(transaction_df['order_date'])

# Optional: Provide CAC data
cac_data = {
    'Google Ads': 8.0,
    'Facebook': 2.0,
    'Instagram': 3.5,
    'Organic': 0.5,
    'Email': 1.0,
    'Referral': 0.0,
    'Direct': 0.0
}

# Initialize and run
engine = CLVSegmentationEngine(transaction_df, cac_data)
engine.run_full_analysis()
engine.print_summary()

# Generate reports
reports = engine.generate_reports()
""")

# Example 3: Accessing individual components
print("\n" + "=" * 70)
print("EXAMPLE 3: Using Individual Modules")
print("=" * 70)
print()
print("""
from data_processor import DataProcessor
from rfm_segmentation import RFMSegmenter
from clv_predictor import CLVPredictor
from churn_scorer import ChurnScorer

# Process data
processor = DataProcessor(transaction_df)
customer_df = processor.process()

# RFM Segmentation
segmenter = RFMSegmenter(customer_df)
rfm_df = segmenter.segment()
segment_summary = segmenter.get_segment_summary()

# CLV Prediction
clv_predictor = CLVPredictor(customer_df, transaction_df)
clv_df = clv_predictor.predict()

# Churn Scoring
churn_scorer = ChurnScorer(customer_df, transaction_df)
churn_df = churn_scorer.score()

# Access results
print(f"Total customers: {len(customer_df)}")
print(f"Segments: {rfm_df['segment'].value_counts()}")
print(f"Average CLV: ${clv_df['predicted_clv'].mean():.2f}")
print(f"High-risk customers: {len(churn_df[churn_df['churn_risk_score'] >= 70])}")
""")

