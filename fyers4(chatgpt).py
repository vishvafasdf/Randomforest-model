import pandas as pd
import numpy as np
import os
import sys
import joblib
import time
import pyotp
import webbrowser
from datetime import datetime, time as dt_time
from urllib.parse import urlparse, parse_qs
import warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════════
# FINAL COMPATIBILITY IMPORTS (FIXES TENSORFLOW/KERAS LINK ISSUES)
# ════════════════════════════════════════════════════════════════════════════════

try:
    import tensorflow as tf
    import keras
    from fyers_apiv3 import fyersModel
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    
    # Direct mapping to ensure LSTM layers load with maximum precision
    Sequential = keras.models.Sequential
    load_model = keras.models.load_model
    LSTM = keras.layers.LSTM
    Dropout = keras.layers.Dropout
    Dense = keras.layers.Dense
    EarlyStopping = keras.callbacks.EarlyStopping
    
    print("✅ LSTM Engine Linked: Standalone Keras detected.")
except ImportError as e:
    print(f"FATAL ERROR: {e}")
    print("FIX: & C:/Users/hp/AppData/Local/Programs/Python/Python311/python.exe -m pip install tensorflow==2.15.1 keras==2.15.0 scikit-learn fyers-apiv3 joblib pyotp")
    sys.exit(1)

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1: CREDENTIALS & CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

CLIENT_ID = "YOUR_FYERS_CLIENT_ID"
SECRET_KEY = "YOUR_SECRET_KEY"
USERNAME = "YOUR_USERNAME"
TOTP_KEY = "YOUR_TOTP_KEY"
REDIRECT_URI = "https://www.google.com/"


DESKTOP_PATH = os.path.expanduser("~/Desktop")
PATHS = {
    'rel_1min': os.path.join(DESKTOP_PATH, "reliance_1min.csv"),
    'rel_daily': os.path.join(DESKTOP_PATH, "reliance_daily.xlsx")
}

LOOKBACK = 60              # 5 hours of 5-min candles
CONFIDENCE_THRESHOLD = 0.60 
SL_MULTIPLIER = 1.5        
TP_MULTIPLIER = 2.5        
RISK_PER_TRADE = 500       
MAX_DAILY_LOSS = 5000      

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2: FEATURE ENGINEERING (PRECISION PROTECTED)
# ════════════════════════════════════════════════════════════════════════════════



def calculate_indicators(df):
    df = df.copy()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Simple Moving Averages
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['dist_sma_20'] = (df['close'] - df['sma_20']) / (df['sma_20'] + 1e-6)
    df['sma_trend'] = (df['sma_20'] - df['sma_50']) / (df['sma_50'] + 1e-6)
    
    # ATR (Average True Range)
    high_low = df['high'] - df['low']
    high_pc = (df['high'] - df['close'].shift()).abs()
    low_pc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / (df['close'] + 1e-6)
    
    # Volume Analysis
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-6)
    df['vol_z'] = (df['volume'] - df['vol_ma']) / (df['vol_ma'].std() + 1e-6)
    
    # Momentum
    df['momentum_3'] = (df['close'] - df['close'].shift(3)) / (df['close'].shift(3) + 1e-6)
    df['momentum_5'] = (df['close'] - df['close'].shift(5)) / (df['close'].shift(5) + 1e-6)
    df['price_change'] = df['close'].pct_change()
    df['price_accel'] = df['price_change'].diff()
    
    # MACD
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # Stochastic
    low_min = df['low'].rolling(14).min()
    high_max = df['high'].rolling(14).max()
    df['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-6)
    
    # Support/Resistance
    df['high_20'] = df['high'].rolling(20).max()
    df['low_20'] = df['low'].rolling(20).min()
    df['resistance_dist'] = (df['high_20'] - df['close']) / (df['high_20'] - df['low_20'] + 1e-6)
    df['support_dist'] = (df['close'] - df['low_20']) / (df['high_20'] - df['low_20'] + 1e-6)
    
    df['bb_position'] = (df['close'] - df['sma_20']) / (df['atr'] + 1e-6)
    df['volatility_5'] = df['close'].pct_change().rolling(5).std()
    df['volatility_20'] = df['close'].pct_change().rolling(20).std()
    df['high_low_ratio'] = (df['high'] - df['close']) / (df['close'] - df['low'] + 1e-6)
    
    return df.dropna()

def load_and_resample(path):
    try:
        df = pd.read_csv(path)
        if 'open' not in df.columns:
            df = pd.read_csv(path, skiprows=6)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={'time': 'datetime', 'date': 'datetime'})
        df['datetime'] = pd.to_datetime(df['datetime'], dayfirst=True)
        df.set_index('datetime', inplace=True)
        resample_logic = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
        return df.resample('5min').apply(resample_logic).dropna()
    except Exception as e:
        print(f"ERROR: {e}")
        return None

def create_targets(df):
    df = df.copy()
    next_close = df['close'].shift(-5)
    returns = (next_close - df['close']) / (df['close'] + 1e-6)
    df['target'] = (returns > 0.005).astype(int)
    return df

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3: LSTM MODEL ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════════

def build_lstm_model(lookback=60, n_features=20):
    model = Sequential([
        LSTM(64, activation='relu', return_sequences=True, input_shape=(lookback, n_features),
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.2),
        LSTM(32, activation='relu', return_sequences=False,
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def create_sequences(X, y, lookback=60):
    X_seq, y_seq = [], []
    for i in range(len(X) - lookback):
        X_seq.append(X[i:i+lookback])
        y_seq.append(y[i+lookback])
    return np.array(X_seq), np.array(y_seq)

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4: VALIDATION & LIVE LOGIC
# ════════════════════════════════════════════════════════════════════════════════

def walk_forward_validation(df, lookback=60, train_period=1000, test_period=200):
    feature_cols = [col for col in df.columns if col not in ['close', 'open', 'high', 'low', 'volume', 'target']]
    X = StandardScaler().fit_transform(df[feature_cols].values)
    y = df['target'].values
    accuracies = []
    
    print("\nStarting Walk-Forward Validation...")
    for i in range(0, len(X) - train_period - test_period, test_period):
        X_tr, y_tr = create_sequences(X[i:i+train_period], y[i:i+train_period], lookback)
        X_te, y_te = create_sequences(X[i+train_period:i+train_period+test_period], y[i+train_period:i+train_period+test_period], lookback)
        
        model = build_lstm_model(lookback, X.shape[1])
        model.fit(X_tr, y_tr, epochs=10, batch_size=32, verbose=0)
        acc = model.evaluate(X_te, y_te, verbose=0)[1]
        accuracies.append(acc)
        print(f"Window Accuracy: {acc:.2%}")
    
    return np.mean(accuracies), StandardScaler().fit(df[feature_cols].values), feature_cols

def train_final_model(df, lookback=60):
    feature_cols = [col for col in df.columns if col not in ['close', 'open', 'high', 'low', 'volume', 'target']]
    X = StandardScaler().fit_transform(df[feature_cols].values)
    X_seq, y_seq = create_sequences(X, df['target'].values, lookback)
    
    model = build_lstm_model(lookback, len(feature_cols))
    model.fit(X_seq, y_seq, epochs=30, batch_size=32, verbose=1)
    
    model.save("reliance_lstm_final.h5")
    joblib.dump(feature_cols, "feature_cols.pkl")
    return model, feature_cols

def get_fyers_instance():
    session = fyersModel.SessionModel(client_id=CLIENT_ID, secret_key=SECRET_KEY, redirect_uri=REDIRECT_URI, response_type="code", grant_type="authorization_code")
    print(f"Visit: {session.generate_authcode()}")
    print(f"Current TOTP: {pyotp.TOTP(TOTP_KEY).now()}")
    webbrowser.open(session.generate_authcode())
    
    full_url = input("Paste Redirect URL: ")
    auth_code = parse_qs(urlparse(full_url).query).get("auth_code", [None])[0]
    session.set_token(auth_code)
    token = session.generate_token()["access_token"]
    return fyersModel.FyersModel(client_id=CLIENT_ID, token=token)

def main():
    print("🚀 Initializing Reliance LSTM Bot...")
    df_5m = load_and_resample(PATHS['rel_1min'])
    if df_5m is None: return

    df_5m = calculate_indicators(df_5m)
    df_5m = create_targets(df_5m)
    
    mean_acc, scaler, feature_cols = walk_forward_validation(df_5m, LOOKBACK)
    print(f"Final Walk-Forward Mean Accuracy: {mean_acc:.2%}")
    
    model, _ = train_final_model(df_5m, LOOKBACK)
    
    choice = input("\n[A] Paper Trading | [B] Live Trading | [C] Exit: ").upper()
    if choice == 'B':
        fyers = get_fyers_instance()
        print("Bot is Live. Authenticated with Fyers API.")

if __name__ == "__main__":

    main()
