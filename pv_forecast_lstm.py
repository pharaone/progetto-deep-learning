"""
Photovoltaic Power Forecasting using LSTM
Deep Learning Project - A.A. 2025/26

This script implements an LSTM model to predict PV power production for the next 24 hours.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import os
from datetime import datetime
import json

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
# Note: MPS doesn't have manual_seed, but manual_seed affects CPU which MPS uses
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class PVForecastDataset(Dataset):
    """Dataset class for PV forecasting"""
    
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTMForecaster(nn.Module):
    """LSTM model for PV power forecasting"""
    
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2, output_length=24):
        super(LSTMForecaster, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_length = output_length
        
        # LSTM layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_length)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        x: (batch_size, seq_len, input_dim)
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state from the last layer
        # hidden shape: (num_layers, batch_size, hidden_dim)
        last_hidden = hidden[-1]  # (batch_size, hidden_dim)
        
        # Pass through fully connected layers
        out = self.fc1(last_hidden)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)  # (batch_size, output_length)
        
        return out


def load_data(pv_paths, weather_paths):
    """Carica e concatena più file di produzione PV e meteo"""
    print("Loading and merging datasets...")

    all_merged = []

    # Iteriamo sulle coppie di file (Anno 1, Anno 2, ecc.)
    for pv_p, wx_p in zip(pv_paths, weather_paths):
        # Caricamento PV (gestisce sia .xlsx che .csv)
        if pv_p.endswith('.csv'):
            pv_df = pd.read_csv(pv_p)
        else:
            pv_df = pd.read_excel(pv_p)

        if len(pv_df.columns) == 2:
            pv_df.columns = ['timestamp', 'pv_power']
        else:
            pv_df = pv_df.rename(columns={pv_df.columns[0]: 'timestamp', pv_df.columns[1]: 'pv_power'})

        pv_df['timestamp'] = pd.to_datetime(pv_df['timestamp'])

        # Caricamento Meteo
        if wx_p.endswith('.csv'):
            weather_df = pd.read_csv(wx_p)
        else:
            weather_df = pd.read_excel(wx_p)

        weather_df['dt_iso'] = pd.to_datetime(weather_df['dt_iso'], errors='coerce', utc=True).dt.tz_localize(None)

        # Merge del blocco attuale
        merged_block = pd.merge(pv_df, weather_df, left_on='timestamp', right_on='dt_iso', how='inner')
        all_merged.append(merged_block)

    # Concatenazione di tutti gli anni
    full_df = pd.concat(all_merged, axis=0).sort_values('timestamp').reset_index(drop=True)

    print(f"Data loaded: {len(full_df)} samples (Total for all years)")
    print(f"Date range: {full_df['timestamp'].min()} to {full_df['timestamp'].max()}")

    return full_df


def prepare_features(df):
    """Prepara le feature includendo le trasformazioni cicliche di ora e giorno"""
    weather_features = ['temp', 'dew_point', 'pressure', 'humidity',
                       'wind_speed', 'wind_deg', 'rain_1h', 'clouds_all',
                       'Dhi', 'Dni', 'Ghi']

    available_weather = [f for f in weather_features if f in df.columns]

    # 1. Creazione base feature
    features = df[['pv_power'] + available_weather].copy()

    # --- AGGIUNTA FEATURE CICLICHE ---
    # Ora del giorno (periodo 24 ore)
    hour = df['timestamp'].dt.hour
    features['sin_hour'] = np.sin(2 * np.pi * hour / 24)
    features['cos_hour'] = np.cos(2 * np.pi * hour / 24)

    # Giorno dell'anno (periodo 365.25 giorni)
    day_of_year = df['timestamp'].dt.dayofyear
    features['sin_day'] = np.sin(2 * np.pi * day_of_year / 365.25)
    features['cos_day'] = np.cos(2 * np.pi * day_of_year / 365.25)

    new_features = available_weather + ['sin_hour', 'cos_hour', 'sin_day', 'cos_day']
    # ---------------------------------

    features = features.ffill().bfill().fillna(0)

    if 'weather_description' in df.columns:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        features['weather_description_encoded'] = le.fit_transform(df['weather_description'].fillna('unknown'))
        new_features.append('weather_description_encoded')

    return features, new_features


def create_sequences(data, input_length=168, output_length=24):
    """
    Create sequences for training
    input_length: number of hours to look back (default 168 = 7 days)
    output_length: number of hours to predict (24)
    """
    sequences = []
    targets = []
    
    for i in range(len(data) - input_length - output_length + 1):
        seq = data[i:i+input_length]
        target = data[i+input_length:i+input_length+output_length, 0]  # Only PV power
        
        sequences.append(seq)
        targets.append(target)
    
    return np.array(sequences), np.array(targets)


def calculate_mase(y_true, y_pred, y_train):
    """Calculate Mean Absolute Scaled Error (MASE)"""
    mae = mean_absolute_error(y_true, y_pred)
    
    # Calculate naive forecast error (using previous value)
    naive_forecast = np.roll(y_train, 1)
    naive_mae = mean_absolute_error(y_train[1:], naive_forecast[1:])
    
    if naive_mae == 0:
        return np.inf
    
    mase = mae / naive_mae
    return mase


def train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001, device='cpu'):
    """Train the model"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=5)
    
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    early_stop_patience = 10
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(batch_x)
            
            # Calculate loss
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model_lstm.pth')
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        if patience_counter >= early_stop_patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
    
    # Load best model
    model.load_state_dict(torch.load('best_model_lstm.pth'))
    
    return train_losses, val_losses


def evaluate_model(model, test_loader, scaler_features, train_data_raw, device='cpu'):
    """
    Evaluate model on test set with correct inverse scaling.

    Args:
        scaler_features: Lo StandardScaler usato nel main per scalare tutte le feature.
        train_data_raw: La colonna 'pv_power' originale (non scalata) per il calcolo del MASE.
    """
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_x)

            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # 1. Recuperiamo i parametri di scaling della colonna 0 (PV Power) dallo StandardScaler
    # scaler_features.mean_[0] è la media della potenza PV
    # scaler_features.scale_[0] è la deviazione standard della potenza PV
    mean_pv = scaler_features.mean_[0]
    std_pv = scaler_features.scale_[0]

    # 2. Invertiamo manualmente la standardizzazione: x_orig = (x_scaled * std) + mean
    predictions_inv = (predictions * std_pv) + mean_pv
    targets_inv = (targets * std_pv) + mean_pv

    # 3. Vincolo Fisico: La produzione PV non può essere negativa
    predictions_inv[predictions_inv < 0] = 0

    # Calcolo Metriche
    mse = mean_squared_error(targets_inv, predictions_inv)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(targets_inv, predictions_inv)

    # Per il MASE usiamo i dati di train originali (non scalati)
    mase = calculate_mase(targets_inv, predictions_inv, train_data_raw)

    return predictions_inv, targets_inv, mse, rmse, mae, mase


def main():
    """Main function"""
    print("=" * 60)
    print("PV Power Forecasting with LSTM")
    print("=" * 60)
    
    # Configuration
    config = {
        'pv_path': 'pv_dataset.xlsx',
        'weather_path': 'wx_dataset.xlsx',
        'input_length': 168,  # 7 days of history
        'output_length': 24,  # 24 hours ahead
        'hidden_dim': 128,
        'num_layers': 2,
        'dropout': 0.5,
        'batch_size': 32,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'test_ratio': 0.15
    }
    
    # Device - prioritize MPS for Apple Silicon, then CUDA, then CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f"Using device: MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using device: CUDA")
    else:
        device = torch.device('cpu')
        print(f"Using device: CPU")
    
    # Load data
    pv_files = [
        'pv_dataset.xlsx - 07-10--06-11.xlsx',
        'pv_dataset.xlsx - 07-11--06-12.xlsx'
    ]
    wx_files = [
        'wx_dataset.xlsx - 07-10--06-11.xlsx',
        'wx_dataset.xlsx - 07-11--06-12.xlsx'
    ]

    # Carica i dati concatenati
    df = load_data(pv_files, wx_files)
    
    # Prepare features
    features, feature_names = prepare_features(df)
    print(f"Features used: {feature_names}")
    
    # Split data
    n = len(features)
    train_end = int(n * config['train_ratio'])
    val_end = train_end + int(n * config['val_ratio'])
    
    train_data = features.iloc[:train_end].values
    val_data = features.iloc[train_end:val_end].values
    test_data = features.iloc[val_end:].values
    
    # Scale data
    scaler_features = StandardScaler()
    scaler_pv = MinMaxScaler()
    
    # Fit scalers on training data
    train_features_scaled = scaler_features.fit_transform(train_data)
    train_pv_scaled = scaler_pv.fit_transform(train_data[:, 0:1])
    
    # Scale all data
    train_scaled = scaler_features.transform(train_data)
    val_scaled = scaler_features.transform(val_data)
    test_scaled = scaler_features.transform(test_data)
    
    # Create sequences
    print("\nCreating sequences...")
    X_train, y_train = create_sequences(train_scaled, config['input_length'], config['output_length'])
    X_val, y_val = create_sequences(val_scaled, config['input_length'], config['output_length'])
    X_test, y_test = create_sequences(test_scaled, config['input_length'], config['output_length'])
    
    print(f"Training sequences: {X_train.shape}")
    print(f"Validation sequences: {X_val.shape}")
    print(f"Test sequences: {X_test.shape}")
    
    # Create datasets
    train_dataset = PVForecastDataset(X_train, y_train)
    val_dataset = PVForecastDataset(X_val, y_val)
    test_dataset = PVForecastDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    
    # Create model
    input_dim = X_train.shape[2]
    
    model = LSTMForecaster(
        input_dim=input_dim,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        output_length=config['output_length']
    ).to(device)
    
    print(f"\nModel created:")
    print(f"  Input dimension: {input_dim}")
    print(f"  Output length: {config['output_length']}")
    print(f"  Hidden dimension: {config['hidden_dim']}")
    print(f"  Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    print("\nTraining model...")
    train_losses, val_losses = train_model(
        model, train_loader, val_loader,
        num_epochs=config['num_epochs'],
        lr=config['learning_rate'],
        device=device
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    # Nel main():
    predictions, targets, mse, rmse, mae, mase = evaluate_model(
        model,
        test_loader,
        scaler_features,  # Passa lo StandardScaler
        train_data[:, 0],  # Passa i dati originali non scalati della prima colonna
        device
    )
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MASE: {mase:.4f}")
    print("=" * 60)
    
    # Save predictions
    predictions_df = pd.DataFrame(predictions.reshape(-1, 24))
    predictions_df.to_csv('predictions_test_lstm.csv', index=False, header=False)
    print("\nPredictions saved to 'predictions_test_lstm.csv'")
    
    # Save model configuration
    config['seed'] = SEED
    config['num_params'] = sum(p.numel() for p in model.parameters())
    with open('model_config_lstm.json', 'w') as f:
        json.dump(config, f, indent=2)
    print("Model configuration saved to 'model_config_lstm.json'")
    
    # Save scalers
    import pickle
    with open('scalers_lstm.pkl', 'wb') as f:
        pickle.dump({'features': scaler_features, 'pv': scaler_pv}, f)
    print("Scalers saved to 'scalers_lstm.pkl'")
    
    print("\nTraining completed!")
    
    return mse, rmse, mae, mase


if __name__ == '__main__':
    main()


