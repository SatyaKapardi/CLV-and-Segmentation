"""
Cohort Retention Analysis Module
Tracks how customers from different cohorts behave over time
"""

import pandas as pd
import numpy as np
from datetime import datetime
from operator import attrgetter
import matplotlib.pyplot as plt
import seaborn as sns


class CohortAnalyzer:
    """Analyzes customer cohort retention"""
    
    def __init__(self, transaction_df: pd.DataFrame):
        """
        Initialize cohort analyzer
        
        Args:
            transaction_df: Transaction history dataframe with customer_id and order_date
        """
        self.transaction_df = transaction_df.copy()
        self.transaction_df['order_date'] = pd.to_datetime(self.transaction_df['order_date'])
        self.cohort_df = None
    
    def analyze(self) -> pd.DataFrame:
        """Perform cohort retention analysis"""
        # Create cohort assignments
        self._assign_cohorts()
        
        # Calculate retention metrics
        self._calculate_retention()
        
        return self.cohort_df
    
    def _assign_cohorts(self):
        """Assign customers to cohorts based on first purchase month"""
        # Get first purchase date for each customer
        first_purchase = self.transaction_df.groupby('customer_id')['order_date'].min().reset_index()
        first_purchase.columns = ['customer_id', 'cohort_date']
        
        # Create cohort label (YYYY-MM)
        first_purchase['cohort'] = first_purchase['cohort_date'].dt.to_period('M').astype(str)
        
        # Merge back to transaction data
        self.transaction_df = self.transaction_df.merge(first_purchase[['customer_id', 'cohort', 'cohort_date']], 
                                                        on='customer_id', how='left')
    
    def _calculate_retention(self):
        """Calculate retention metrics by cohort"""
        # Calculate period number for each transaction (months since cohort start)
        self.transaction_df['period_number'] = (
            (self.transaction_df['order_date'].dt.to_period('M') - 
             self.transaction_df['cohort_date'].dt.to_period('M')).apply(attrgetter('n'))
        )
        
        # Create cohort-period matrix
        cohort_period = self.transaction_df.groupby(['cohort', 'period_number'])['customer_id'].nunique().reset_index()
        cohort_period.columns = ['cohort', 'period', 'customers']
        
        # Get cohort sizes (period 0)
        cohort_sizes = cohort_period[cohort_period['period'] == 0][['cohort', 'customers']]
        cohort_sizes.columns = ['cohort', 'cohort_size']
        
        # Merge and calculate retention rate
        cohort_period = cohort_period.merge(cohort_sizes, on='cohort', how='left')
        cohort_period['retention_rate'] = (cohort_period['customers'] / cohort_period['cohort_size'] * 100).round(1)
        
        self.cohort_df = cohort_period.sort_values(['cohort', 'period'])
    
    def get_retention_summary(self, periods: list = [1, 3, 6, 12]) -> pd.DataFrame:
        """
        Get retention summary for specific periods
        
        Args:
            periods: List of period numbers to summarize (e.g., [1, 3, 6, 12] for months)
        
        Returns:
            DataFrame with retention rates by cohort and period
        """
        if self.cohort_df is None:
            self.analyze()
        
        summary_list = []
        for period in periods:
            period_data = self.cohort_df[self.cohort_df['period'] == period].copy()
            period_data['period_label'] = f'{period} month{"s" if period > 1 else ""}'
            summary_list.append(period_data[['cohort', 'cohort_size', 'customers', 'retention_rate', 'period_label']])
        
        summary = pd.concat(summary_list, ignore_index=True)
        
        return summary.pivot_table(
            index='cohort',
            columns='period_label',
            values='retention_rate',
            aggfunc='first'
        ).fillna(0)
    
    def plot_retention_curves(self, max_periods: int = 12, figsize=(12, 6)):
        """
        Plot retention curves for each cohort
        
        Args:
            max_periods: Maximum number of periods to plot
            figsize: Figure size tuple
        """
        if self.cohort_df is None:
            self.analyze()
        
        # Filter to max_periods
        plot_df = self.cohort_df[self.cohort_df['period'] <= max_periods].copy()
        
        # Pivot for plotting
        retention_matrix = plot_df.pivot_table(
            index='cohort',
            columns='period',
            values='retention_rate',
            aggfunc='first'
        )
        
        # Plot
        plt.figure(figsize=figsize)
        for cohort in retention_matrix.index:
            plt.plot(retention_matrix.columns, retention_matrix.loc[cohort], 
                    marker='o', label=cohort, linewidth=2)
        
        plt.xlabel('Months Since First Purchase', fontsize=12)
        plt.ylabel('Retention Rate (%)', fontsize=12)
        plt.title('Cohort Retention Curves', fontsize=14, fontweight='bold')
        plt.legend(title='Cohort', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return plt.gcf()
    
    def get_best_cohorts(self, period: int = 3, top_n: int = 5) -> pd.DataFrame:
        """
        Get cohorts with best retention at a specific period
        
        Args:
            period: Period number to evaluate (default 3 months)
            top_n: Number of top cohorts to return
        
        Returns:
            DataFrame with top cohorts by retention rate
        """
        if self.cohort_df is None:
            self.analyze()
        
        period_data = self.cohort_df[self.cohort_df['period'] == period].copy()
        
        return period_data.nlargest(top_n, 'retention_rate')[
            ['cohort', 'cohort_size', 'customers', 'retention_rate']
        ]

