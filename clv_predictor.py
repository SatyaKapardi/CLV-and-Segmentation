"""
Customer Lifetime Value (CLV) Prediction Module
Predicts future value of each customer over next 24 months
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Optional


class CLVPredictor:
    """Predicts Customer Lifetime Value"""
    
    def __init__(self, customer_df: pd.DataFrame, transaction_df: pd.DataFrame, 
                 prediction_months: int = 24):
        """
        Initialize CLV predictor
        
        Args:
            customer_df: Customer-level metrics dataframe
            transaction_df: Transaction history dataframe
            prediction_months: Number of months ahead to predict (default 24)
        """
        self.customer_df = customer_df.copy()
        self.transaction_df = transaction_df.copy()
        self.prediction_months = prediction_months
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def predict(self, use_ml: bool = True) -> pd.DataFrame:
        """
        Predict CLV for each customer
        
        Args:
            use_ml: If True, use machine learning model. If False, use simple heuristic.
        
        Returns:
            DataFrame with customer_id and predicted_clv columns
        """
        if use_ml and len(self.customer_df) >= 50:
            return self._predict_ml()
        else:
            return self._predict_heuristic()
    
    def _predict_heuristic(self) -> pd.DataFrame:
        """Simple heuristic-based CLV prediction"""
        df = self.customer_df.copy()
        
        # Calculate historical monthly spend rate
        df['months_active'] = df['customer_age_days'] / 30.0
        df['months_active'] = df['months_active'].clip(lower=1)  # At least 1 month
        
        df['monthly_spend_rate'] = df['monetary'] / df['months_active']
        
        # Predict future value based on:
        # 1. Historical monthly spend rate
        # 2. Recency (decay factor for inactive customers)
        # 3. Frequency (higher frequency = more likely to continue)
        
        # Decay factor based on recency (customers who bought recently are more likely to continue)
        df['recency_decay'] = np.where(
            df['recency'] <= 30, 1.0,  # Active in last month
            np.where(df['recency'] <= 90, 0.7,  # Active in last 3 months
            np.where(df['recency'] <= 180, 0.4,  # Active in last 6 months
            0.2))  # Inactive for 6+ months
        )
        
        # Frequency multiplier (more frequent buyers are more likely to continue)
        df['frequency_multiplier'] = np.where(
            df['frequency'] >= 10, 1.2,
            np.where(df['frequency'] >= 5, 1.1,
            np.where(df['frequency'] >= 2, 1.0, 0.8))
        )
        
        # Predicted CLV = monthly_spend_rate * prediction_months * decay * frequency_multiplier
        df['predicted_clv'] = (df['monthly_spend_rate'] * 
                               self.prediction_months * 
                               df['recency_decay'] * 
                               df['frequency_multiplier'])
        
        # Ensure minimum CLV of 0
        df['predicted_clv'] = df['predicted_clv'].clip(lower=0)
        
        return df[['customer_id', 'predicted_clv']]
    
    def _predict_ml(self) -> pd.DataFrame:
        """Machine learning-based CLV prediction"""
        # Prepare features
        features_df = self._prepare_features()
        
        # Create target: future value (if we have enough historical data)
        # For new customers, we'll use the heuristic method
        if 'future_value' in features_df.columns:
            # Split into train/test
            train_df = features_df[features_df['future_value'].notna()].copy()
            
            if len(train_df) >= 20:
                X = train_df[self.feature_columns]
                y = train_df['future_value']
                
                # Train model
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
                
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
                
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
                self.model.fit(X_train_scaled, y_train)
                
                # Predict for all customers
                X_all = features_df[self.feature_columns]
                X_all_scaled = self.scaler.transform(X_all)
                features_df['predicted_clv'] = self.model.predict(X_all_scaled)
            else:
                # Fallback to heuristic
                return self._predict_heuristic()
        else:
            # No historical future value data, use heuristic
            return self._predict_heuristic()
        
        # Ensure minimum CLV of 0
        features_df['predicted_clv'] = features_df['predicted_clv'].clip(lower=0)
        
        return features_df[['customer_id', 'predicted_clv']]
    
    def _prepare_features(self) -> pd.DataFrame:
        """Prepare features for ML model"""
        df = self.customer_df.copy()
        
        # Calculate months active
        df['months_active'] = (df['customer_age_days'] / 30.0).clip(lower=1)
        df['monthly_spend_rate'] = df['monetary'] / df['months_active']
        
        # Feature engineering
        features = [
            'recency', 'frequency', 'monetary', 'avg_order_value',
            'customer_age_days', 'monthly_spend_rate'
        ]
        
        # Add avg_days_between_orders if available
        if 'avg_days_between_orders' in df.columns:
            features.append('avg_days_between_orders')
            df['avg_days_between_orders'] = df['avg_days_between_orders'].fillna(180)
        
        # Add email engagement if available
        if 'email_engagement_rate' in df.columns:
            features.append('email_engagement_rate')
            df['email_engagement_rate'] = df['email_engagement_rate'].fillna(0)
        
        # Try to calculate future value for training (if we have enough historical data)
        # This simulates what future value would be based on past behavior
        if len(self.transaction_df) > 0:
            cutoff_date = self.transaction_df['order_date'].max() - pd.DateOffset(months=self.prediction_months)
            if cutoff_date < self.transaction_df['order_date'].max():
                past_df = self.transaction_df[self.transaction_df['order_date'] <= cutoff_date].copy()
                future_df = self.transaction_df[self.transaction_df['order_date'] > cutoff_date].copy()
                
                if len(future_df) > 0:
                    future_value = future_df.groupby('customer_id')['order_value'].sum().reset_index()
                    future_value.columns = ['customer_id', 'future_value']
                    df = df.merge(future_value, on='customer_id', how='left')
        
        self.feature_columns = features
        
        return df

