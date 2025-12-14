# Customer Lifetime Value (CLV) & Segmentation Engine

A comprehensive Python analytics engine that segments customers, predicts lifetime value, scores churn risk, analyzes cohorts, profiles high-value customers, and optimizes acquisition channel ROI.

## Demo / Sample Outputs

### Example Analysis Run

```
======================================================================
CLV & SEGMENTATION ENGINE - FULL ANALYSIS
======================================================================

Step 1: Processing transaction data...
  [OK] Processed 994 customers

Step 2: Performing RFM segmentation...
  [OK] Segmented into 7 segments
  [OK] Segment distribution:
    - At-Risk: 355 customers (35.7%)
    - Hibernating: 289 customers (29.1%)
    - Promising: 130 customers (13.1%)
    - Loyal: 85 customers (8.6%)
    - Champions: 61 customers (6.1%)

Step 3: Predicting Customer Lifetime Value...
  [OK] Predicted CLV for 994 customers
  [OK] Average predicted CLV: $278.10
  [OK] Total predicted CLV: $276,432.92

Step 4: Calculating churn risk scores...
  [OK] Scored 994 customers
  [OK] High-risk customers (>=70%): 504
  [OK] Total at-risk LTV: $125,334.51

Step 5: Analyzing cohort retention...
  [OK] Analyzed 21 cohorts
  [OK] Average 3-month retention: 12.5%

Step 6: Profiling high-value customers...
  [OK] Profile insights generated
  [OK] Top channel: Referral (1.07x average LTV)

Step 7: Analyzing acquisition channel ROI...
  [OK] Analyzed 7 channels
  [OK] Best ROI channel: Direct (infx LTV:CAC)

======================================================================
ANALYSIS SUMMARY
======================================================================

Total Customers: 994
Total Transactions: 5,000

SEGMENT BREAKDOWN:
----------------------------------------------------------------------
  At-Risk             :   355 ( 35.7%) | Avg CLV: $228.95
  Hibernating         :   289 ( 29.1%) | Avg CLV: $337.52
  Promising           :   130 ( 13.1%) | Avg CLV: $227.94
  Loyal               :    85 (  8.6%) | Avg CLV: $264.40
  Champions           :    61 (  6.1%) | Avg CLV: $510.06
  Lost                :    51 (  5.1%) | Avg CLV: $86.33
  Big Spenders        :    23 (  2.3%) | Avg CLV: $434.31

KEY INSIGHTS:
----------------------------------------------------------------------
  - Top 10 customers represent $14,625.90 in predicted CLV
  - 504 customers have >=70% churn risk
    Representing $125,334.51 in historical LTV
  - Best channel: Direct (infx LTV:CAC)
  - Worst channel: Google Ads (32.71x LTV:CAC)

======================================================================
Generating reports...

  [*] Generating segmentation report...
    [OK] Saved to: reports/segmentation_report_20251214_131807.xlsx
  [*] Generating churn watch list...
    [OK] Saved to: reports/churn_watch_list_20251214_131807.xlsx
  [*] Generating channel reallocation plan...
    [OK] Saved to: reports/channel_reallocation_20251214_131807.xlsx
  [*] Generating email campaign targets...
    [OK] Saved to: reports/email_campaign_targets_20251214_131807.xlsx
  [*] Generating comprehensive report...
    [OK] Saved to: reports/comprehensive_report_20251214_131807.xlsx

======================================================================
ALL REPORTS GENERATED
======================================================================
```

### Generated Reports

The engine generates 5 comprehensive Excel reports:

1. **Segmentation Report**: Customer-level segments with RFM scores and segment summaries
2. **Churn Watch List**: High-risk customers (>=70% churn risk) with intervention strategies
3. **Channel Reallocation Plan**: Budget reallocation recommendations based on LTV:CAC ratios
4. **Email Campaign Targets**: Segment-specific customer lists for targeted campaigns
5. **Comprehensive Report**: All analyses combined in one file with top customers and at-risk lists

## What This Project Does

This engine solves the core problem that retailers treat all customers the same. It provides actionable insights to:

- **Identify valuable customers** and prioritize retention efforts
- **Predict churn risk** before customers leave
- **Optimize marketing spend** by identifying best-performing acquisition channels
- **Segment customers** into actionable groups with specific strategies
- **Profile high-value customers** to replicate successful acquisition patterns

### Key Features

#### 1. RFM Segmentation
Segments customers into 7 groups based on Recency, Frequency, and Monetary values:
- **Champions** (10%): High recency, frequency, monetary → VIP perks, early access
- **Loyal** (20%): Frequent buyers → retention emails, exclusive offers
- **Big Spenders** (8%): High $ but infrequent → reactivation campaigns
- **Promising** (15%): New but strong start → nurture sequence
- **At-Risk** (18%): Used to be good, declining → win-back offers
- **Hibernating** (15%): Haven't bought in 3-6 months → last chance promo
- **Lost** (14%): 6+ months inactive → remove from email lists

#### 2. CLV Prediction
Predicts future value of each customer over the next 24 months using machine learning or heuristic methods. Example: "Customer #12345 is worth $840 over next 24 months"

#### 3. Churn Risk Scoring
Calculates probability (0-100%) that each customer won't return. Example: "847 customers have >70% churn risk representing $312K LTV → intervention needed"

#### 4. Cohort Retention Analysis
Tracks how customers from different cohorts behave over time with retention curves. Example: "40% of customers repurchase within 90 days"

#### 5. High-Value Customer Profiling
Identifies traits that predict best customers (geography, first product, acquisition channel). Example: "Customers who buy Product X first have 3.2x higher LTV"

#### 6. Acquisition Channel ROI
Calculates LTV:CAC ratios and recommends budget reallocation. Example: "Google Ads: $8 CAC but $320 LTV → 40x return. Facebook: $2 CAC but $45 LTV → 22.5x return → shift budget"

## How to Run

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/SatyaKapardi/CLV-and-Segmentation.git
cd CLV-and-Segmentation
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

### Quick Start with Sample Data

Run the engine with automatically generated sample data:

```bash
python3 main.py
```

This will:
- Generate sample transaction data (1000 customers, 5000 transactions)
- Run all analyses
- Generate 5 Excel reports in the `reports/` directory

### Using Your Own Data

1. Prepare your CSV file with the following columns:

**Required columns:**
- `customer_id`: Unique customer identifier
- `order_date`: Date of purchase (YYYY-MM-DD format)
- `order_value`: Monetary value of order

**Optional columns:**
- `acquisition_channel`: Channel where customer was acquired (e.g., "Google Ads", "Facebook")
- `product_category`: Product category purchased
- `email_engaged`: Boolean indicating email engagement

2. Run with your data file:
```bash
python3 main.py your_transaction_data.csv
```

### Example Data Format

```csv
customer_id,order_date,order_value,acquisition_channel,product_category,email_engaged
CUST_00001,2024-01-15,125.50,Google Ads,Electronics,True
CUST_00001,2024-02-20,89.99,Google Ads,Electronics,False
CUST_00002,2024-01-10,45.00,Facebook,Clothing,True
```

### Programmatic Usage

You can also use the engine programmatically:

```python
from main import CLVSegmentationEngine
import pandas as pd

# Load your data
transaction_df = pd.read_csv('your_data.csv')
transaction_df['order_date'] = pd.to_datetime(transaction_df['order_date'])

# Optional: Provide CAC data
cac_data = {
    'Google Ads': 8.0,
    'Facebook': 2.0,
    'Organic': 0.5
}

# Initialize and run
engine = CLVSegmentationEngine(transaction_df, cac_data)
engine.run_full_analysis()
engine.print_summary()

# Generate reports
reports = engine.generate_reports()
```

### Generating Visualizations

Create charts and visualizations from analysis results:

```python
from visualizations import create_all_visualizations

# After running engine.run_full_analysis()
create_all_visualizations(engine, output_dir="visualizations")
```

This creates charts for:
- Segment distribution
- CLV distribution
- Churn risk distribution
- Channel ROI comparison
- RFM heatmap
- Segment CLV comparison

## Project Structure

```
CLV-and-Segmentation/
├── main.py                      # Main orchestration script
├── data_processor.py            # Data processing pipeline
├── rfm_segmentation.py          # RFM segmentation logic
├── clv_predictor.py             # CLV prediction models
├── churn_scorer.py              # Churn risk scoring
├── cohort_analyzer.py            # Cohort retention analysis
├── customer_profiler.py         # High-value customer profiling
├── channel_roi.py               # Acquisition channel ROI analysis
├── report_generator.py          # Report generation utilities
├── sample_data_generator.py     # Sample data generation
├── visualizations.py            # Visualization utilities
├── example_usage.py             # Usage examples
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Key Metrics Explained

### RFM Scores
- **R (Recency)**: Days since last purchase (1-5 scale, 5 = most recent)
- **F (Frequency)**: Number of orders (1-5 scale, 5 = most frequent)
- **M (Monetary)**: Total spend (1-5 scale, 5 = highest spend)

### CLV (Customer Lifetime Value)
Predicted total value a customer will generate over the next 24 months.

### Churn Risk Score
Probability (0-100%) that a customer won't return. Scores >=70% are considered high-risk.

### LTV:CAC Ratio
Lifetime Value to Customer Acquisition Cost ratio. Higher is better:
- 3:1 = Break-even
- 5:1 = Good
- 10:1+ = Excellent

## Output Reports

All reports are saved as Excel files in the `reports/` directory:

1. **segmentation_report_[timestamp].xlsx**
   - Customer-level segments with RFM scores
   - Segment summary statistics

2. **churn_watch_list_[timestamp].xlsx**
   - High-risk customers (>=70% churn risk)
   - Intervention strategies for each customer
   - Summary statistics

3. **channel_reallocation_[timestamp].xlsx**
   - Budget reallocation recommendations
   - Expected impact of changes
   - ROI analysis by channel

4. **email_campaign_targets_[timestamp].xlsx**
   - Segment-specific customer lists
   - Campaign messaging recommendations
   - Customer counts by segment

5. **comprehensive_report_[timestamp].xlsx**
   - All analyses combined
   - Top 100 customers by CLV
   - Top 100 at-risk customers

## Requirements

- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- scipy >= 1.10.0
- openpyxl >= 3.1.0
- xlsxwriter >= 3.1.0

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Author

SatyaKapardi

## Repository

https://github.com/SatyaKapardi/CLV-and-Segmentation
