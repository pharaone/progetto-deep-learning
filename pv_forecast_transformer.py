"""
Photovoltaic Power Forecasting using Transformer
Deep Learning Project - A.A. 2025/26

This script implements a Transformer model to predict PV power production for the next 24 hours.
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
import math
import pickle

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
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


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x


class TransformerForecaster(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=512, dropout=0.1, output_length=24, max_seq_len=200):
        super(TransformerForecaster, self).__init__()

        # --- STRATEGIA MATNet: Conv1D Embedding ---
        # Usiamo una convoluzione per proiettare l'input invece di un semplice strato lineare.
        # kernel_size=3 permette di guardare al timestamp precedente e successivo.
        self.conv_embedding = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        self.fc_out = nn.Linear(d_model, output_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)

        # 1. Prepariamo x per la convoluzione: (batch_size, input_dim, seq_len)
        x = x.transpose(1, 2)

        # 2. Applichiamo l'embedding convoluzionale
        x = self.conv_embedding(x)

        # 3. Riportiamo alla forma per il Transformer: (seq_len, batch_size, d_model)
        x = x.transpose(1, 2).transpose(0, 1)

        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        last_step = x[-1]  # (batch, d_model)
        mean_pool = torch.mean(x, dim=0)  # (batch, d_model)
        x = (last_step + mean_pool) / 2  # Media pesata tra storia e istante attuale

        x = self.dropout(x)
        output = self.fc_out(x)
        return output

def load_data(pv_paths, weather_paths):
    """Caricamento multi-anno implementato"""
    print("Loading and merging datasets...")
    all_merged = []

    for pv_p, wx_p in zip(pv_paths, weather_paths):
        # PV data
        if pv_p.endswith('.csv'): pv_df = pd.read_csv(pv_p)
        else: pv_df = pd.read_excel(pv_p)

        pv_df.columns = ['timestamp', 'pv_power'] if len(pv_df.columns) == 2 else pv_df.columns
        pv_df = pv_df.rename(columns={pv_df.columns[0]: 'timestamp', pv_df.columns[1]: 'pv_power'})
        pv_df['timestamp'] = pd.to_datetime(pv_df['timestamp'])

        # Weather data
        if wx_p.endswith('.csv'): weather_df = pd.read_csv(wx_p)
        else: weather_df = pd.read_excel(wx_p)

        weather_df['dt_iso'] = pd.to_datetime(weather_df['dt_iso'], errors='coerce', utc=True).dt.tz_localize(None)

        merged_block = pd.merge(pv_df, weather_df, left_on='timestamp', right_on='dt_iso', how='inner')
        all_merged.append(merged_block)

    full_df = pd.concat(all_merged, axis=0).sort_values('timestamp').reset_index(drop=True)
    print(f"Data loaded: {len(full_df)} samples. Range: {full_df['timestamp'].min()} to {full_df['timestamp'].max()}")
    return full_df


def prepare_features(df):
    """Inclusione feature cicliche implementata"""
    weather_features = ['temp', 'dew_point', 'pressure', 'humidity',
                       'wind_speed', 'wind_deg', 'rain_1h', 'clouds_all',
                       'Dhi', 'Dni', 'Ghi']
    available_weather = [f for f in weather_features if f in df.columns]
    features = df[['pv_power'] + available_weather].copy()

    # Feature Cicliche
    hour = df['timestamp'].dt.hour
    features['sin_hour'] = np.sin(2 * np.pi * hour / 24)
    features['cos_hour'] = np.cos(2 * np.pi * hour / 24)
    day_of_year = df['timestamp'].dt.dayofyear
    features['sin_day'] = np.sin(2 * np.pi * day_of_year / 365.25)
    features['cos_day'] = np.cos(2 * np.pi * day_of_year / 365.25)

    new_features = available_weather + ['sin_hour', 'cos_hour', 'sin_day', 'cos_day']
    features = features.ffill().bfill().fillna(0)

    if 'weather_description' in df.columns:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        features['weather_description_encoded'] = le.fit_transform(df['weather_description'].fillna('unknown'))
        new_features.append('weather_description_encoded')

    return features, new_features


def create_sequences(data, input_length=168, output_length=24):
    sequences, targets = [], []
    for i in range(len(data) - input_length - output_length + 1):
        sequences.append(data[i:i+input_length])
        targets.append(data[i+input_length:i+input_length+output_length, 0])
    return np.array(sequences), np.array(targets)


def calculate_mase(y_true, y_pred, y_train):
    mae = mean_absolute_error(y_true, y_pred)
    naive_mae = mean_absolute_error(y_train[1:], np.roll(y_train, 1)[1:])
    return mae / naive_mae if naive_mae != 0 else np.inf


def train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001, device='cpu'):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    patience_counter = 0
    early_stop_patience = 10

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                val_loss += criterion(outputs, batch_y).item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model_transformer.pth')
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        if patience_counter >= early_stop_patience:
            print(f'Early stopping at epoch {epoch+1}'); break

    model.load_state_dict(torch.load('best_model_transformer.pth'))
    return


def evaluate_model(model, test_loader, scaler_features, train_data_raw, device='cpu'):
    """Correzione scaler e vincolo non-negatività implementati"""
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_y.numpy())

    predictions = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Inverse scaling corretto
    mean_pv = scaler_features.mean_[0]
    std_pv = scaler_features.scale_[0]
    predictions_inv = (predictions * std_pv) + mean_pv
    targets_inv = (targets * std_pv) + mean_pv

    # Vincolo fisico: no produzione negativa
    predictions_inv[predictions_inv < 0] = 0

    mse = mean_squared_error(targets_inv, predictions_inv)
    mae = mean_absolute_error(targets_inv, predictions_inv)
    mase = calculate_mase(targets_inv, predictions_inv, train_data_raw)

    return predictions_inv, targets_inv, mse, np.sqrt(mse), mae, mase


def main():
    print("=" * 60)
    print("PV Power Forecasting with Transformer")
    print("=" * 60)

    config = {
        'pv_files': ['pv_dataset.xlsx - 07-10--06-11.xlsx', 'pv_dataset.xlsx - 07-11--06-12.xlsx'],
        'wx_files': ['wx_dataset.xlsx - 07-10--06-11.xlsx', 'wx_dataset.xlsx - 07-11--06-12.xlsx'],
        'input_length': 168,
        'output_length': 24,
        'd_model': 64,
        'nhead': 4,
        'num_layers': 2,
        'dim_feedforward': 512,
        'dropout': 0.3,
        'batch_size': 32,
        'num_epochs': 100,
        'learning_rate': 0.0001, # I Transformer preferiscono LR più basse
        'train_ratio': 0.7,
        'val_ratio': 0.15
    }

    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    df = load_data(config['pv_files'], config['wx_files'])
    features, feature_names = prepare_features(df)

    # Split
    n = len(features)
    train_end = int(n * config['train_ratio'])
    val_end = train_end + int(n * config['val_ratio'])

    train_raw = features.iloc[:train_end].values
    val_raw = features.iloc[train_end:val_end].values
    test_raw = features.iloc[val_end:].values

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    X_train, y_train = create_sequences(train_scaled, config['input_length'], config['output_length'])
    X_val, y_val = create_sequences(val_scaled, config['input_length'], config['output_length'])
    X_test, y_test = create_sequences(test_scaled, config['input_length'], config['output_length'])

    train_loader = DataLoader(PVForecastDataset(X_train, y_train), batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(PVForecastDataset(X_val, y_val), batch_size=config['batch_size'])
    test_loader = DataLoader(PVForecastDataset(X_test, y_test), batch_size=config['batch_size'])

    model = TransformerForecaster(
        input_dim=X_train.shape[2],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout'],
        output_length=config['output_length'],
        max_seq_len=config['input_length']
    ).to(device)

    train_model(model, train_loader, val_loader, num_epochs=config['num_epochs'], lr=config['learning_rate'], device=device)

    preds, targets, mse, rmse, mae, mase = evaluate_model(model, test_loader, scaler, train_raw[:, 0], device)

    print("\n" + "=" * 30 + "\nTest Results:\n" + "=" * 30)
    print(f"RMSE: {rmse:.4f}\nMAE: {mae:.4f}\nMASE: {mase:.4f}\n" + "=" * 30)

    # Salvataggio
    pd.DataFrame(preds.reshape(-1, 24)).to_csv('predictions_test_transformer.csv', index=False, header=False)
    with open('scalers_transformer.pkl', 'wb') as f: pickle.dump(scaler, f)
    print("Training completed and files saved!")

if __name__ == '__main__':
    main()