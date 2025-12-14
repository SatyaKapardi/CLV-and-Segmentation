"""
Sample Data Generator
Generates synthetic transaction data for testing the CLV & Segmentation Engine
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_sample_data(n_customers: int = 1000, 
                        n_transactions: int = 5000,
                        start_date: datetime = None,
                        end_date: datetime = None) -> pd.DataFrame:
    """
    Generate sample transaction data
    
    Args:
        n_customers: Number of customers to generate
        n_transactions: Total number of transactions
        start_date: Start date for transactions (default: 2 years ago)
        end_date: End date for transactions (default: today)
    
    Returns:
        DataFrame with transaction data
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=730)  # 2 years ago
    if end_date is None:
        end_date = datetime.now()
    
    # Define acquisition channels
    channels = ['Google Ads', 'Facebook', 'Instagram', 'Organic', 'Email', 'Referral', 'Direct']
    
    # Define product categories
    products = ['Electronics', 'Clothing', 'Home & Garden', 'Books', 'Sports', 'Beauty', 'Toys']
    
    # Generate customer base
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    
    # Assign acquisition channels to customers
    customer_channels = {cid: random.choice(channels) for cid in customer_ids}
    
    # Generate transactions
    transactions = []
    
    for i in range(n_transactions):
        customer_id = random.choice(customer_ids)
        
        # Generate order date
        days_since_start = random.randint(0, (end_date - start_date).days)
        order_date = start_date + timedelta(days=days_since_start)
        
        # Generate order value (skewed distribution)
        base_value = np.random.lognormal(mean=3.5, sigma=1.0)
        order_value = max(10, round(base_value, 2))
        
        # Get customer's channel
        acquisition_channel = customer_channels[customer_id]
        
        # Product category (some customers prefer certain categories)
        product_category = random.choice(products)
        
        # Email engagement (higher for certain channels)
        email_engaged = random.random() < (0.4 if acquisition_channel in ['Email', 'Organic'] else 0.2)
        
        transactions.append({
            'customer_id': customer_id,
            'order_date': order_date,
            'order_value': order_value,
            'acquisition_channel': acquisition_channel,
            'product_category': product_category,
            'email_engaged': email_engaged
        })
    
    df = pd.DataFrame(transactions)
    
    # Sort by date
    df = df.sort_values('order_date').reset_index(drop=True)
    
    return df


def generate_sample_cac_data() -> dict:
    """
    Generate sample CAC (Customer Acquisition Cost) data by channel
    
    Returns:
        Dictionary mapping channels to CAC values
    """
    return {
        'Google Ads': 8.0,
        'Facebook': 2.0,
        'Instagram': 3.5,
        'Organic': 0.5,
        'Email': 1.0,
        'Referral': 0.0,  # Referral program cost
        'Direct': 0.0
    }


if __name__ == "__main__":
    # Generate sample data
    print("Generating sample transaction data...")
    df = generate_sample_data(n_customers=1000, n_transactions=5000)
    
    # Save to CSV
    output_file = "sample_transaction_data.csv"
    df.to_csv(output_file, index=False)
    print(f"Sample data saved to {output_file}")
    print(f"Generated {len(df)} transactions for {df['customer_id'].nunique()} customers")
    print(f"Date range: {df['order_date'].min()} to {df['order_date'].max()}")

