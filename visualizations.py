"""
Visualization Utilities for CLV & Segmentation Engine
Creates charts and visualizations from analysis results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


class Visualizations:
    """Creates visualizations from analysis results"""
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Initialize visualizations
        
        Args:
            style: Matplotlib style to use
        """
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_segment_distribution(self, rfm_df: pd.DataFrame, 
                                  figsize: tuple = (10, 6),
                                  save_path: Optional[str] = None):
        """Plot customer distribution by segment"""
        segment_counts = rfm_df['segment'].value_counts()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Bar chart
        segment_counts.plot(kind='bar', ax=ax1, color='steelblue')
        ax1.set_title('Customer Count by Segment', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Segment', fontsize=12)
        ax1.set_ylabel('Number of Customers', fontsize=12)
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
        
        # Pie chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(segment_counts)))
        ax2.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%',
                startangle=90, colors=colors)
        ax2.set_title('Segment Distribution (%)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_clv_distribution(self, clv_df: pd.DataFrame,
                             figsize: tuple = (12, 5),
                             save_path: Optional[str] = None):
        """Plot CLV distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        ax1.hist(clv_df['predicted_clv'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax1.axvline(clv_df['predicted_clv'].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: ${clv_df["predicted_clv"].mean():.2f}')
        ax1.axvline(clv_df['predicted_clv'].median(), color='green', linestyle='--', 
                   linewidth=2, label=f'Median: ${clv_df["predicted_clv"].median():.2f}')
        ax1.set_title('CLV Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted CLV ($)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Box plot
        ax2.boxplot(clv_df['predicted_clv'], vert=True, patch_artist=True,
                   boxprops=dict(facecolor='steelblue', alpha=0.7))
        ax2.set_title('CLV Box Plot', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Predicted CLV ($)', fontsize=12)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_churn_risk_distribution(self, churn_df: pd.DataFrame,
                                    figsize: tuple = (12, 5),
                                    save_path: Optional[str] = None):
        """Plot churn risk score distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        ax1.hist(churn_df['churn_risk_score'], bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax1.axvline(70, color='red', linestyle='--', linewidth=2, 
                   label='High Risk Threshold (70%)')
        ax1.set_title('Churn Risk Score Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Churn Risk Score (%)', fontsize=12)
        ax1.set_ylabel('Number of Customers', fontsize=12)
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Risk categories
        risk_categories = pd.cut(churn_df['churn_risk_score'], 
                                bins=[0, 30, 50, 70, 100],
                                labels=['Low (0-30%)', 'Medium (30-50%)', 
                                       'High (50-70%)', 'Very High (70-100%)'])
        risk_counts = risk_categories.value_counts().sort_index()
        
        colors = ['green', 'yellow', 'orange', 'red']
        ax2.bar(range(len(risk_counts)), risk_counts.values, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(risk_counts)))
        ax2.set_xticklabels(risk_counts.index, rotation=45, ha='right')
        ax2.set_title('Customers by Risk Category', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Number of Customers', fontsize=12)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_channel_roi(self, roi_df: pd.DataFrame,
                         figsize: tuple = (12, 6),
                         save_path: Optional[str] = None):
        """Plot channel ROI comparison"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # LTV:CAC Ratio
        roi_sorted = roi_df.sort_values('ltv_cac_ratio', ascending=True)
        ax1.barh(roi_sorted['acquisition_channel'], roi_sorted['ltv_cac_ratio'], 
                color='steelblue', alpha=0.7)
        ax1.axvline(3, color='red', linestyle='--', linewidth=2, label='Break-even (3:1)')
        ax1.set_title('LTV:CAC Ratio by Channel', fontsize=14, fontweight='bold')
        ax1.set_xlabel('LTV:CAC Ratio', fontsize=12)
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)
        
        # ROI Percentage
        roi_sorted_roi = roi_df.sort_values('roi_percent', ascending=True)
        colors_roi = ['green' if x > 0 else 'red' for x in roi_sorted_roi['roi_percent']]
        ax2.barh(roi_sorted_roi['acquisition_channel'], roi_sorted_roi['roi_percent'],
                color=colors_roi, alpha=0.7)
        ax2.axvline(0, color='black', linestyle='-', linewidth=1)
        ax2.set_title('ROI % by Channel', fontsize=14, fontweight='bold')
        ax2.set_xlabel('ROI (%)', fontsize=12)
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_rfm_heatmap(self, rfm_df: pd.DataFrame,
                        figsize: tuple = (10, 8),
                        save_path: Optional[str] = None):
        """Plot RFM score heatmap"""
        # Create RFM score matrix
        rfm_matrix = rfm_df.groupby(['r_score', 'f_score'])['m_score'].mean().reset_index()
        rfm_pivot = rfm_matrix.pivot(index='r_score', columns='f_score', values='m_score')
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(rfm_pivot, annot=True, fmt='.1f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Average M Score'}, ax=ax)
        ax.set_title('RFM Score Heatmap', fontsize=14, fontweight='bold')
        ax.set_xlabel('Frequency Score', fontsize=12)
        ax.set_ylabel('Recency Score', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_segment_clv_comparison(self, rfm_df: pd.DataFrame, clv_df: pd.DataFrame,
                                    figsize: tuple = (12, 6),
                                    save_path: Optional[str] = None):
        """Plot average CLV by segment"""
        merged = rfm_df.merge(clv_df, on='customer_id', how='left')
        segment_clv = merged.groupby('segment')['predicted_clv'].agg(['mean', 'median', 'std']).reset_index()
        segment_clv = segment_clv.sort_values('mean', ascending=False)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Bar chart with error bars
        x_pos = range(len(segment_clv))
        ax1.bar(x_pos, segment_clv['mean'], yerr=segment_clv['std'], 
               color='steelblue', alpha=0.7, capsize=5)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(segment_clv['segment'], rotation=45, ha='right')
        ax1.set_title('Average CLV by Segment', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Average Predicted CLV ($)', fontsize=12)
        ax1.grid(axis='y', alpha=0.3)
        
        # Box plot by segment
        segment_data = [merged[merged['segment'] == seg]['predicted_clv'].values 
                        for seg in segment_clv['segment']]
        ax2.boxplot(segment_data, labels=segment_clv['segment'], patch_artist=True,
                   boxprops=dict(facecolor='steelblue', alpha=0.7))
        ax2.set_title('CLV Distribution by Segment', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Predicted CLV ($)', fontsize=12)
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def create_all_visualizations(engine, output_dir: str = "visualizations"):
    """
    Create all visualizations from engine results
    
    Args:
        engine: CLVSegmentationEngine instance with completed analysis
        output_dir: Directory to save visualizations
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    viz = Visualizations()
    
    print("Creating visualizations...")
    
    # Segment distribution
    print("  [*] Segment distribution...")
    viz.plot_segment_distribution(
        engine.rfm_df,
        save_path=os.path.join(output_dir, "segment_distribution.png")
    )
    
    # CLV distribution
    print("  [*] CLV distribution...")
    viz.plot_clv_distribution(
        engine.clv_df,
        save_path=os.path.join(output_dir, "clv_distribution.png")
    )
    
    # Churn risk distribution
    print("  [*] Churn risk distribution...")
    viz.plot_churn_risk_distribution(
        engine.churn_df,
        save_path=os.path.join(output_dir, "churn_risk_distribution.png")
    )
    
    # Channel ROI (if available)
    if engine.roi_analysis is not None and len(engine.roi_analysis) > 0:
        print("  [*] Channel ROI...")
        viz.plot_channel_roi(
            engine.roi_analysis,
            save_path=os.path.join(output_dir, "channel_roi.png")
        )
    
    # RFM heatmap
    print("  [*] RFM heatmap...")
    viz.plot_rfm_heatmap(
        engine.rfm_df,
        save_path=os.path.join(output_dir, "rfm_heatmap.png")
    )
    
    # Segment CLV comparison
    print("  [*] Segment CLV comparison...")
    viz.plot_segment_clv_comparison(
        engine.rfm_df, engine.clv_df,
        save_path=os.path.join(output_dir, "segment_clv_comparison.png")
    )
    
    print(f"\nAll visualizations saved to {output_dir}/")
    plt.close('all')  # Close all figures to free memory

