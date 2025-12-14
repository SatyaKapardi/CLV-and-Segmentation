"""
Churn Risk Scoring Module
Calculates probability (0-100%) that each customer won't return
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Optional


class ChurnScorer:
    """Calculates churn risk scores for customers"""
    
    def __init__(self, customer_df: pd.DataFrame, transaction_df: pd.DataFrame,
                 churn_threshold_days: int = 90):
        """
        Initialize churn scorer
        
        Args:
            customer_df: Customer-level metrics dataframe
            transaction_df: Transaction history dataframe
            churn_threshold_days: Days without purchase to consider churned (default 90)
        """
        self.customer_df = customer_df.copy()
        self.transaction_df = transaction_df.copy()
        self.churn_threshold_days = churn_threshold_days
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def score(self, use_ml: bool = True) -> pd.DataFrame:
        """
        Calculate churn risk scores
        
        Args:
            use_ml: If True, use machine learning model. If False, use rule-based scoring.
        
        Returns:
            DataFrame with customer_id and churn_risk_score columns (0-100)
        """
        if use_ml and len(self.customer_df) >= 50:
            return self._score_ml()
        else:
            return self._score_rule_based()
    
    def _score_rule_based(self) -> pd.DataFrame:
        """Rule-based churn risk scoring"""
        df = self.customer_df.copy()
        
        # Base score from recency
        # More days since last purchase = higher churn risk
        df['recency_score'] = np.where(
            df['recency'] <= 30, 10,  # Low risk
            np.where(df['recency'] <= 60, 30,
            np.where(df['recency'] <= 90, 50,
            np.where(df['recency'] <= 180, 70, 90)))  # High risk
        )
        
        # Frequency penalty (fewer orders = higher risk)
        df['frequency_score'] = np.where(
            df['frequency'] >= 10, -10,  # Reduce risk
            np.where(df['frequency'] >= 5, -5,
            np.where(df['frequency'] >= 2, 0, 10))  # Increase risk
        )
        
        # Monetary penalty (lower spend = higher risk)
        df['monetary_score'] = np.where(
            df['monetary'] >= df['monetary'].quantile(0.75), -5,
            np.where(df['monetary'] >= df['monetary'].quantile(0.5), 0, 5)
        )
        
        # Declining trend (if frequency is low relative to customer age)
        df['months_active'] = df['customer_age_days'] / 30.0
        df['months_active'] = df['months_active'].clip(lower=1)
        df['orders_per_month'] = df['frequency'] / df['months_active']
        
        df['trend_score'] = np.where(
            df['orders_per_month'] < 0.5, 15,  # Declining trend
            np.where(df['orders_per_month'] < 1.0, 5, 0)
        )
        
        # Calculate final churn risk
        df['churn_risk_score'] = (df['recency_score'] + 
                                  df['frequency_score'] + 
                                  df['monetary_score'] + 
                                  df['trend_score'])
        
        # Clip to 0-100 range
        df['churn_risk_score'] = df['churn_risk_score'].clip(0, 100)
        
        return df[['customer_id', 'churn_risk_score']]
    
    def _score_ml(self) -> pd.DataFrame:
        """Machine learning-based churn risk scoring"""
        # Prepare features
        features_df = self._prepare_features()
        
        # Create target: is_churned (1 if recency > threshold, 0 otherwise)
        features_df['is_churned'] = (features_df['recency'] > self.churn_threshold_days).astype(int)
        
        # Split into train/test
        X = features_df[self.feature_columns]
        y = features_df['is_churned']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Predict probabilities for all customers
        X_all = features_df[self.feature_columns]
        X_all_scaled = self.scaler.transform(X_all)
        
        # Get probability of churn (class 1)
        churn_proba = self.model.predict_proba(X_all_scaled)[:, 1]
        features_df['churn_risk_score'] = churn_proba * 100  # Convert to 0-100 scale
        
        return features_df[['customer_id', 'churn_risk_score']]
    
    def _prepare_features(self) -> pd.DataFrame:
        """Prepare features for ML model"""
        df = self.customer_df.copy()
        
        # Calculate months active
        df['months_active'] = (df['customer_age_days'] / 30.0).clip(lower=1)
        df['monthly_spend_rate'] = df['monetary'] / df['months_active']
        df['orders_per_month'] = df['frequency'] / df['months_active']
        
        # Feature engineering
        features = [
            'recency', 'frequency', 'monetary', 'avg_order_value',
            'customer_age_days', 'monthly_spend_rate', 'orders_per_month'
        ]
        
        # Add avg_days_between_orders if available
        if 'avg_days_between_orders' in df.columns:
            features.append('avg_days_between_orders')
            df['avg_days_between_orders'] = df['avg_days_between_orders'].fillna(180)
        
        # Add email engagement if available
        if 'email_engagement_rate' in df.columns:
            features.append('email_engagement_rate')
            df['email_engagement_rate'] = df['email_engagement_rate'].fillna(0)
        
        self.feature_columns = features
        
        return df
    
    def get_high_risk_customers(self, churn_df: pd.DataFrame, 
                                customer_df: pd.DataFrame,
                                risk_threshold: float = 70.0) -> pd.DataFrame:
        """
        Get high-risk customers with intervention strategies
        
        Args:
            churn_df: DataFrame with churn_risk_score
            customer_df: Customer metrics dataframe
            risk_threshold: Minimum churn risk score to include (default 70)
        
        Returns:
            DataFrame with high-risk customers and their metrics
        """
        high_risk = churn_df[churn_df['churn_risk_score'] >= risk_threshold].copy()
        
        # Merge with customer data
        high_risk = high_risk.merge(
            customer_df[['customer_id', 'monetary', 'recency', 'frequency', 'segment']],
            on='customer_id',
            how='left'
        )
        
        # Add intervention strategy based on segment and risk level
        def get_intervention_strategy(row):
            risk = row['churn_risk_score']
            segment = row.get('segment', 'Unknown')
            
            if risk >= 90:
                return "Urgent: Last chance offer - 30% discount"
            elif risk >= 80:
                return "High priority: Win-back campaign - 20% discount + free shipping"
            elif risk >= 70:
                if segment in ['Champions', 'Loyal']:
                    return "VIP retention: Exclusive offer + loyalty points bonus"
                else:
                    return "Reactivation: Personalized offer based on purchase history"
            else:
                return "Monitor: Standard retention email"
        
        high_risk['intervention_strategy'] = high_risk.apply(get_intervention_strategy, axis=1)
        
        return high_risk.sort_values('churn_risk_score', ascending=False)

