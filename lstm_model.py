"""
LSTM-based Time Series Forecasting Module
Implements LSTM networks for retail demand prediction
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Attention, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')


class LSTMForecaster:
    """LSTM-based time series forecaster"""
    
    def __init__(self, sequence_length=12, neurons=64):
        self.sequence_length = sequence_length
        self.neurons = neurons
        self.model = None
        self.history = None
        
    def create_sequences(self, data, seq_length):
        """
        Create sequences for LSTM training
        
        Args:
            data: Time series data
            seq_length: Sequence length for LSTM
            
        Returns:
            X, y arrays for training
        """
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length])
        return np.array(X), np.array(y)
    
    def build_standard_lstm(self, input_shape):
        """Build standard LSTM model"""
        model = Sequential([
            LSTM(self.neurons, activation='relu', return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(self.neurons//2, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def build_stacked_lstm(self, input_shape):
        """Build stacked LSTM model for better pattern capture"""
        model = Sequential([
            LSTM(128, activation='relu', return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, activation='relu', return_sequences=True),
            Dropout(0.2),
            LSTM(32, activation='relu', return_sequences=False),
            Dropout(0.1),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def build_attention_lstm(self, input_shape):
        """Build LSTM with Attention mechanism for focused forecasting"""
        inputs = Input(shape=input_shape)
        lstm1 = LSTM(64, return_sequences=True)(inputs)
        attention = Attention()([lstm1, lstm1])
        lstm2 = LSTM(32, return_sequences=False)(attention)
        dropout = Dropout(0.2)(lstm2)
        dense1 = Dense(16, activation='relu')(dropout)
        output = Dense(1)(dense1)
        
        model = Model(inputs=inputs, outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, model_type='standard'):
        """
        Train LSTM model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
            model_type: 'standard', 'stacked', or 'attention'
            
        Returns:
            Trained model and training history
        """
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        if model_type == 'standard':
            self.model = self.build_standard_lstm(input_shape)
        elif model_type == 'stacked':
            self.model = self.build_stacked_lstm(input_shape)
        elif model_type == 'attention':
            self.model = self.build_attention_lstm(input_shape)
        
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0
        )
        
        return self.model, self.history
    
    def predict(self, X_test):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict(X_test, verbose=0)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        return metrics, predictions


class EnsembleLSTMForecaster:
    """Ensemble of multiple LSTM models for robust forecasting"""
    
    def __init__(self, sequence_length=12):
        self.sequence_length = sequence_length
        self.models = []
        self.weights = None
        
    def train_ensemble(self, X_train, y_train, X_val, y_val, num_models=3, epochs=50):
        """
        Train ensemble of different LSTM architectures
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            num_models: Number of models in ensemble
            epochs: Training epochs
        """
        model_types = ['standard', 'stacked', 'attention']
        model_errors = []
        
        for i, model_type in enumerate(model_types[:num_models]):
            print(f"Training {model_type} LSTM model {i+1}/{num_models}...")
            
            forecaster = LSTMForecaster(sequence_length=self.sequence_length)
            model, _ = forecaster.train_model(X_train, y_train, X_val, y_val, 
                                             epochs=epochs, model_type=model_type)
            
            metrics, _ = forecaster.evaluate(X_val, y_val)
            model_errors.append(metrics['RMSE'])
            self.models.append(forecaster)
        
        # Calculate inverse weights based on RMSE
        model_errors = np.array(model_errors)
        self.weights = (1 / model_errors) / (1 / model_errors).sum()
        
        print(f"Ensemble weights: {self.weights}")
        
    def predict_ensemble(self, X_test):
        """Make ensemble predictions"""
        if not self.models:
            raise ValueError("Ensemble not trained yet")
        
        predictions = np.zeros(X_test.shape[0])
        
        for model, weight in zip(self.models, self.weights):
            pred = model.predict(X_test)
            predictions += weight * pred.flatten()
        
        return predictions
    
    def evaluate_ensemble(self, X_test, y_test):
        """Evaluate ensemble performance"""
        predictions = self.predict_ensemble(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        mape = mean_absolute_percentage_error(y_test, predictions)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        return metrics, predictions
