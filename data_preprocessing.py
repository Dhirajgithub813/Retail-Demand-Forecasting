"""
Data Preprocessing Module for Retail Demand Forecasting
Handles data cleaning, interpolation, and stationarity conversion
"""

import numpy as np
import pandas as pd
from scipy import signal
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Preprocesses retail demand time series data"""
    
    def __init__(self, data):
        self.original_data = data.copy()
        self.data = data.copy()
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def handle_missing_values(self, method='interpolation'):
        """
        Handle missing values using interpolation
        
        Args:
            method: 'interpolation', 'forward_fill', or 'backward_fill'
        """
        if method == 'interpolation':
            self.data = self.data.interpolate(method='linear', limit_direction='both')
        elif method == 'forward_fill':
            self.data = self.data.fillna(method='ffill').fillna(method='bfill')
        elif method == 'backward_fill':
            self.data = self.data.fillna(method='bfill').fillna(method='ffill')
        
        return self.data
    
    def check_stationarity(self, series, window=12):
        """
        Check and visualize stationarity using rolling statistics
        """
        rolling_mean = series.rolling(window=window).mean()
        rolling_std = series.rolling(window=window).std()
        
        return rolling_mean, rolling_std
    
    def differencing(self, periods=1):
        """
        Apply differencing to make data stationary
        
        Args:
            periods: Number of periods for differencing
        """
        self.data_diff = self.data.diff(periods=periods).dropna()
        return self.data_diff
    
    def detrending(self, order=1):
        """
        Apply detrending to remove trend component
        
        Args:
            order: Polynomial order (1=linear, 2=quadratic, etc.)
        """
        coeffs = np.polyfit(range(len(self.data)), self.data.values, order)
        trend = np.polyval(coeffs, range(len(self.data)))
        self.data_detrended = self.data.values - trend
        
        return pd.Series(self.data_detrended, index=self.data.index)
    
    def decompose_timeseries(self, period=12, model='additive'):
        """
        Decompose time series into components: Trend, Seasonal, Residual
        
        Args:
            period: Seasonal period (12 for monthly data)
            model: 'additive' or 'multiplicative'
        
        Returns:
            Dictionary with trend, seasonal, residual components
        """
        decomposition = seasonal_decompose(self.data, model=model, period=period)
        
        components = {
            'trend': decomposition.trend,
            'seasonal': decomposition.seasonal,
            'residual': decomposition.resid,
            'observed': decomposition.observed
        }
        
        return components
    
    def normalize_data(self, data=None):
        """
        Normalize data using MinMaxScaler
        """
        if data is None:
            data = self.data.values.reshape(-1, 1)
            normalized = self.scaler.fit_transform(data)
            return pd.Series(normalized.flatten(), index=self.data.index), self.scaler
        else:
            normalized = self.scaler.transform(data.reshape(-1, 1))
            return normalized.flatten()
    
    def inverse_normalize(self, normalized_data):
        """
        Convert normalized data back to original scale
        """
        return self.scaler.inverse_transform(normalized_data.reshape(-1, 1)).flatten()


def preprocess_retail_data(df, target_column='demand'):
    """
    Complete preprocessing pipeline for retail demand data
    
    Args:
        df: DataFrame with time series data
        target_column: Name of the demand column
    
    Returns:
        Preprocessed data and scaler
    """
    preprocessor = DataPreprocessor(df[target_column])
    
    # Step 1: Handle missing values
    cleaned_data = preprocessor.handle_missing_values(method='interpolation')
    
    # Step 2: Decompose time series
    components = preprocessor.decompose_timeseries(period=12, model='additive')
    
    # Step 3: Check and ensure stationarity
    differenced_data = preprocessor.differencing(periods=1)
    
    # Step 4: Normalize data
    normalized_data, scaler = preprocessor.normalize_data()
    
    return {
        'original': preprocessor.original_data,
        'cleaned': cleaned_data,
        'normalized': normalized_data,
        'differenced': differenced_data,
        'components': components,
        'scaler': scaler,
        'preprocessor': preprocessor
    }
