import pandas as pd
import pandas_ta as ta
import numpy as np
import yfinance as yf
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tcn import TCN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from arch import arch_model

np.random.seed(42)
tf.random.set_seed(42)

# =============================================================================
# STOCK SETTINGS
# =============================================================================
interval = "1d"
ticker = "QCOM"
start_date = "2008-01-01"
end_date = "2025-10-31"
window_size = 64
N_COMPONENTS = 8 # How many "super-features" to distill
TCN_PARAM_GRID = { 'nb_filters': [32, 64, 128], 'kernel_size': [2, 3, 5] }
EPOCHS_PER_TRIAL = 200
EARLY_STOPPING_PATIENCE = 15

if interval == '1d':
  bars_per_day = 1
else:
  raise ValueError(f"Interval '{interval}' not supported.")

rolling_window_bars = 20 * bars_per_day

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_and_prep_features():
    """
    Loads all data and calculates all 16 features. Executed once since time consuming...
    """
    print(f"--- 1. Loading {ticker} & Context Data ---")
    tickers_list = [ticker, "^VVIX", "QQQ", "SOXX"]
    all_data = yf.download(
        tickers=tickers_list,
        start=start_date,
        end=end_date,
        interval=interval
    )

    if all_data.empty:
      raise ValueError(f"Failed to download data for {tickers_list}.")

    data = all_data['Close'][ticker].to_frame('Close')
    data['High'] = all_data['High'][ticker]
    data['Low'] = all_data['Low'][ticker]
    data['Open'] = all_data['Open'][ticker]
    data['Volume'] = all_data['Volume'][ticker]
    data['VVIX_Close'] = all_data['Close']['^VVIX']
    data['QQQ_Close'] = all_data['Close']['QQQ']
    data['SOXX_Close'] = all_data['Close']['SOXX']
    data = data.ffill()
    print(f"Global data loaded. Shape: {data.shape}")

    print("--- 2. Calculating 16 Quant + TA Features ---")
    features = pd.DataFrame(index=data.index)
    data['log_return'] = np.log(data['Close'] / data['Close'].shift(1))
    data['qqq_log_return'] = np.log(data['QQQ_Close'] / data['QQQ_Close'].shift(1))
    data['soxx_log_return'] = np.log(data['SOXX_Close'] / data['SOXX_Close'].shift(1))

    features['realized_var'] = data['log_return'].rolling(window=rolling_window_bars).var()
    features['realized_skew'] = data['log_return'].rolling(window=rolling_window_bars).skew()
    features['realized_kurt'] = data['log_return'].rolling(window=rolling_window_bars).kurt()
    vol_ma = data['Volume'].rolling(window=rolling_window_bars).mean()
    features['detrended_volume'] = data['Volume'] / (vol_ma + 1e-6)
    is_decline = (data['log_return'] < 0).astype(int)
    features['vol_decline_interaction'] = features['detrended_volume'] * is_decline
    features['log_vvix'] = np.log(data['VVIX_Close'])
    features['log_return_1d'] = data['log_return']
    features['qqq_log_return_1d'] = data['qqq_log_return']
    features['soxx_log_return_1d'] = data['soxx_log_return']
    features['rel_str_qqq'] = (data['log_return'] - data['qqq_log_return']).rolling(window=rolling_window_bars).mean()
    features['rel_str_soxx'] = (data['log_return'] - data['soxx_log_return']).rolling(window=rolling_window_bars).mean()
    ta_return_bars = int(10 * bars_per_day)
    ta_atr_bars = int(14 * bars_per_day)
    ta_macd_fast = int(12 * bars_per_day)
    ta_macd_slow = int(26 * bars_per_day)
    ta_macd_signal = int(9 * bars_per_day)
    ta_vol_ma_bars = int(20 * bars_per_day)
    macd = data.ta.macd(fast=ta_macd_fast, slow=ta_macd_slow, signal=ta_macd_signal)
    features['MACD'] = macd[f'MACD_{ta_macd_fast}_{ta_macd_slow}_{ta_macd_signal}']
    atr = data.ta.atr(length=ta_atr_bars)
    features['atr_ratio'] = atr / (data['Close'] + 1e-6)
    features['hl_range'] = data['High'] - data['Low']
    features['return_10d'] = data['Close'].pct_change(ta_return_bars)
    vol_ma_ta = data['Volume'].rolling(window=ta_vol_ma_bars).mean()
    features['vol_ma_ratio'] = data['Volume'] / (vol_ma_ta + 1e-6)

    return data, features

def create_target_labels(data, look_forward_days, threshold):
    """Calculates and returns the buy, hold, sell (3-class) target labels"""
    look_forward_bars = look_forward_days * bars_per_day
    future_return = data['Close'].pct_change(look_forward_bars).shift(-look_forward_bars)

    def create_target(ret):
        if ret > threshold:
          return 2 # Buy
        elif ret < -threshold:
          return 1 # Sell
        else:
          return 0 # Hold

    return future_return.apply(create_target)

def create_windows(X_data, y_data, window_size):
    """Explodes 2D data into 3D TCN-ready windows"""
    X_win, y_win = [], []
    y_data_np = y_data.values
    for i in range(window_size, len(X_data)):
        X_win.append(X_data[i-window_size:i, :])
        y_win.append(y_data_np[i])
    return np.array(X_win), np.array(y_win)

def get_balanced_data(X_train_win, y_train_win):
    """Performs 3-class undersampling to balance data"""
    print("--- 7b. Balancing Training Data ---")
    class_0_indices = np.where(y_train_win == 0)[0]
    class_1_indices = np.where(y_train_win == 1)[0]
    class_2_indices = np.where(y_train_win == 2)[0]
    minority_size = min(len(class_0_indices), len(class_1_indices), len(class_2_indices))

    if minority_size < 10:
        print(f"WARNING: Minority class size is {minority_size}. Model may fail.")

        return None, None

    print(f"Balancing all classes to {minority_size} samples.")
    class_0_sampled = np.random.choice(class_0_indices, minority_size, replace=False)
    class_1_sampled = np.random.choice(class_1_indices, minority_size, replace=False)
    class_2_sampled = np.random.choice(class_2_indices, minority_size, replace=False)
    balanced_indices = np.concatenate([class_0_sampled, class_1_sampled, class_2_sampled])
    np.random.shuffle(balanced_indices)

    return X_train_win[balanced_indices], y_train_win[balanced_indices]

# Break out script 1 and script 2 for RAM considerations on Colab...

# =============================================================================
# Script 1: "Problem Finder" Run this script first to find the best problem definition.
# =============================================================================
def run_phase_1_problem_finder():

    # --- META-TUNING GRID ---
    META_GRID = {
        'look_forward_days': [3, 5, 10, 15],   # How many days to hold a trade
        'threshold': [0.015, 0.025, 0.035, 0.05], # What % move counts as "significant"
    }

    print("--- STARTING PHASE 1: PROBLEM FINDER ---")
    print("This will find the most predictable 'problem' using a fast Random Forest.")

    # 1. Load data and features
    data, features = load_and_prep_features()
    all_results = []

    # --- Meta-Loop ---
    for loop_look_forward_days in META_GRID['look_forward_days']:
        for loop_threshold in META_GRID['threshold']:

            params_str = f"Params: {loop_look_forward_days}d / {loop_threshold*100:.1f}%"
            print(f"\n--- Testing Problem: {params_str} ---")

            # 3. Create 3-Class Target Variable (y)
            data['target'] = create_target_labels(data, loop_look_forward_days, loop_threshold)
            print(data['target'].value_counts(normalize=True))

            # 4. Align X and y, and drop NaNs
            full_data = features.copy()
            full_data['target'] = data['target']
            full_data = full_data.dropna()
            y = full_data['target']
            X = full_data.drop('target', axis=1)

            # 5. Chronological Train/Test Split
            split_percent = 0.8
            split_idx = int(len(X) * split_percent)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            # 6. Scale Features & Apply PCA
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            pca = PCA(n_components=N_COMPONENTS)
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_test_pca = pca.transform(X_test_scaled)
            print(f"PCA Variance Explained: {pca.explained_variance_ratio_.sum() * 100:.2f}%")

            # 7. Balance the 2D Data (for Random Forest)
            y_train_df = y_train.to_frame()
            train_2d_balanced = pd.concat([pd.DataFrame(X_train_pca), y_train_df], axis=1)
            train_2d_balanced.columns = list(range(N_COMPONENTS)) + ['target']

            class_0_indices = train_2d_balanced[train_2d_balanced['target'] == 0].index
            class_1_indices = train_2d_balanced[train_2d_balanced['target'] == 1].index
            class_2_indices = train_2d_balanced[train_2d_balanced['target'] == 2].index

            minority_size = min(len(class_0_indices), len(class_1_indices), len(class_2_indices))
            if minority_size < 10:
                print("Skipping, minority class too small.")
                continue

            class_0_sampled = train_2d_balanced.loc[np.random.choice(class_0_indices, minority_size, replace=False)]
            class_1_sampled = train_2d_balanced.loc[np.random.choice(class_1_indices, minority_size, replace=False)]
            class_2_sampled = train_2d_balanced.loc[np.random.choice(class_2_indices, minority_size, replace=False)]

            train_balanced_final = pd.concat([class_0_sampled, class_1_sampled, class_2_sampled])
            X_train_rf = train_balanced_final.drop('target', axis=1)
            y_train_rf = train_balanced_final['target']

            # 8. Train proxy model -- fast
            print("Training Random Forest proxy...")
            rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf_model.fit(X_train_rf, y_train_rf)

            # 9. Evaluate model
            y_pred_rf = rf_model.predict(X_test_pca)
            accuracy = accuracy_score(y_test, y_pred_rf)
            print(f"Test Accuracy: {accuracy:.4f}")

            all_results.append({
                'params_str': params_str,
                'look_forward': loop_look_forward_days,
                'threshold': loop_threshold,
                'accuracy': accuracy
            })

    # --- 10. Print Leaderboard ---
    print("\n\n=======================================================")
    print("--- PHASE 1 LEADERBOARD (Most Predictable Problem) ---")
    print("=======================================================")

    sorted_results = sorted(all_results, key=lambda x: x['accuracy'], reverse=True)
    for i, res in enumerate(sorted_results):
        print(f"--- Rank #{i+1} ---")
        print(f"  Params: {res['params_str']}")
        print(f"  Accuracy: {res['accuracy']:.4f}\n")

    best_run = sorted_results[0]
    print("--- WINNING PROBLEM DEFINITION (use in Script 2) ---")
    print(f"Look Forward: {best_run['look_forward']}")
    print(f"Threshold: {best_run['threshold']}")

# =============================================================================
# SCRIPT 2: "Champion Trainer"
# =============================================================================

# --- CHAMPION SETTINGS ---
# WINNING Look Forward and Threshold from the Script 1 results
CHAMPION_SETTINGS = {
    'look_forward_days': 15,
    'threshold': 0.015,
    'confidence_grid': [0.4, 0.45, 0.5, 0.55] # Confidence deadbands to test
}

def run_phase_2_champion_trainer():

    print("--- STARTING PHASE 2: CHAMPION TCN TRAINER ---")

    # --- 1. Load Data & Features ---
    data, features = load_and_prep_features()

    # --- 2. Create the "Champion" Target Variable (y) ---
    loop_look_forward_days = CHAMPION_SETTINGS['look_forward_days']
    loop_threshold = CHAMPION_SETTINGS['threshold']
    look_forward_bars = loop_look_forward_days * bars_per_day

    print(f"--- 3. Creating Champion 3-Class Target (Lookforward: {loop_look_forward_days}d, Threshold: {loop_threshold*100}%) ---")
    data['target'] = create_target_labels(data, loop_look_forward_days, loop_threshold)
    print(data['target'].value_counts(normalize=True))

    # --- 4. Align X and y, and drop NaNs ---
    full_data = features.copy()
    full_data['target'] = data['target']
    full_data = full_data.dropna()
    y = full_data['target']
    X = full_data.drop('target', axis=1)

    # --- 5. Chronological Train/Test Split ---
    split_percent = 0.8
    split_idx = int(len(X) * split_percent)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # --- 6. Scale Features & Apply PCA ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    pca = PCA(n_components=N_COMPONENTS)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    print(f"PCA Variance Explained: {pca.explained_variance_ratio_.sum() * 100:.2f}%")

    # --- 7. Create 64-step Windows (on PCA data) ---
    # This is the HIGH-RAM part
    print("--- 7. Creating 64-step Windows (High-RAM) ---")
    (X_train_win, y_train_win) = create_windows(X_train_pca, y_train, window_size)
    (X_test_win, y_test_win) = create_windows(X_test_pca, y_test, window_size)
    print(f"X_train_win shape: {X_train_win.shape}")

    # --- 7b. Balance the 3D Training Data ---
    X_train_balanced, y_train_balanced = get_balanced_data(X_train_win, y_train_win)
    if X_train_balanced is None:
        print("Balancing failed. Exiting.")
        return

    # =============================================================================
    # ## Part 2: TCN Model Building & Training
    # =============================================================================
    print("\n--- 8. Starting Hyperparameter Tuning (Champion TCN) ---")
    timesteps = window_size
    num_features = N_COMPONENTS
    early_stopper = EarlyStopping(
        monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
        verbose=1, restore_best_weights=True
    )
    best_accuracy = 0
    best_model = None
    best_params = {}

    for filters in TCN_PARAM_GRID['nb_filters']:
        for kernel in TCN_PARAM_GRID['kernel_size']:
            print(f"  --- Testing TCN: filters={filters}, kernel_size={kernel} ---")
            inputs = Input(shape=(timesteps, num_features))
            x = TCN(nb_filters=filters, kernel_size=kernel,
                    dilations=[1, 2, 4, 8, 16], use_skip_connections=True,
                    dropout_rate=0.2, return_sequences=False)(inputs)
            outputs = Dense(3, activation='softmax')(x)
            model = Model(inputs, outputs)
            model.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])
            model.fit(
                X_train_balanced, y_train_balanced,
                epochs=EPOCHS_PER_TRIAL, batch_size=32,
                validation_data=(X_test_win, y_test_win),
                verbose=0, callbacks=[early_stopper]
            )
            loss, accuracy = model.evaluate(X_test_win, y_test_win, verbose=0)
            if accuracy > best_accuracy:
                print(f" New Best Model Found!! Accuracy: {accuracy:.4f} ")
                best_accuracy = accuracy
                best_model = model
                best_params = {'filters': filters, 'kernel': kernel}

    print(f"\n--- 9. Tuning Complete ---")
    print(f"Best Test Accuracy: {best_accuracy:.4f}")
    print(f"Best TCN Parameters: {best_params}")

    print("\nClassification Report for Best Model (0=Hold, 1=Sell, 2=Buy):")
    y_pred_prob = best_model.predict(X_test_win)
    y_pred_class_raw = np.argmax(y_pred_prob, axis=1)
    print(classification_report(y_test_win, y_pred_class_raw, zero_division=0))

    # =============================================================================
    # ## Part 3 & 4: 3-Class Backtester on Champion Strategy
    # =============================================================================
    print("\n--- 10. Preparing Data for Champion Backtest ---")

    # Get the correct returns for the trades
    forward_returns_full = data['Close'].pct_change(look_forward_bars).shift(-look_forward_bars)
    aligned_forward_returns = forward_returns_full.loc[y_test.index].values[window_size:]

    # Get daily returns for Buy & Hold
    daily_returns_full = data['Close'].pct_change(1)
    aligned_daily_returns = daily_returns_full.loc[y_test.index].values[window_size:]

    # Get dates
    aligned_dates = y_test.index[window_size:]

    # Get probabilities from the best model
    aligned_predictions_confidence = np.max(y_pred_prob, axis=1)

    # --- 11. Run Backtest Loop for Confidence ---
    print("--- 11. Running Backtest Loop (Tuning Confidence) ---")

    all_results = []

    for loop_confidence in CHAMPION_SETTINGS['confidence_grid']:

        # Apply Confidence Deadband
        aligned_predictions = np.zeros_like(y_pred_class_raw)
        buy_mask = (y_pred_class_raw == 2) & (aligned_predictions_confidence > loop_confidence)
        aligned_predictions[buy_mask] = 2
        sell_mask = (y_pred_class_raw == 1) & (aligned_predictions_confidence > loop_confidence)
        aligned_predictions[sell_mask] = 1

        # Clean NaNs
        backtest_mask = ~np.isnan(aligned_forward_returns) & ~np.isnan(aligned_daily_returns)
        returns_for_trades = aligned_forward_returns[backtest_mask]
        daily_returns_for_bh = aligned_daily_returns[backtest_mask]
        predictions_final = aligned_predictions[backtest_mask]
        dates_final = aligned_dates[backtest_mask]

        # Run Backtest
        positions = np.zeros_like(predictions_final)
        strategy_returns = np.zeros_like(predictions_final, dtype=float)

        # Keep track of trade entry points
        trade_log = [] # (date, type, price_at_trade_entry)

        # Calculate cumulative returns to plot signals correctly
        strat_cum_returns = np.cumsum(strategy_returns)

        for i in range(len(predictions_final) - look_forward_bars):
            if positions[i] == 0:
                current_cum_return = strat_cum_returns[i]
                if predictions_final[i] == 2: # BUY
                    positions[i:i + look_forward_bars] = 1
                    strategy_returns[i] = returns_for_trades[i]
                    trade_log.append( (dates_final[i], 'buy', current_cum_return) )
                elif predictions_final[i] == 1: # SELL
                    positions[i:i + look_forward_bars] = -1
                    strategy_returns[i] = -returns_for_trades[i]
                    trade_log.append( (dates_final[i], 'sell', current_cum_return) )

        buy_hold_returns = daily_returns_for_bh
        strategy_returns_sparse = strategy_returns[strategy_returns != 0]
        total_return_strat = np.sum(strategy_returns)

        # Calculate B&H stats the loop for comparison
        total_return_bh = np.sum(buy_hold_returns)
        if np.std(buy_hold_returns) > 0:
            daily_sharpe_bh = np.mean(buy_hold_returns) / np.std(buy_hold_returns)
            sharpe_ratio_bh = daily_sharpe_bh * np.sqrt(252)
        else:
            sharpe_ratio_bh = 0

        if np.std(strategy_returns) > 0:
            daily_sharpe_strat = np.mean(strategy_returns) / np.std(strategy_returns)
            sharpe_ratio_strat = daily_sharpe_strat * np.sqrt(252)
        else:
            sharpe_ratio_strat = 0

        all_results.append({
            'confidence': loop_confidence,
            'sharpe': sharpe_ratio_strat,
            'return': total_return_strat,
            'trades': len(strategy_returns_sparse),
            'plot_returns': np.cumsum(strategy_returns),
            'plot_bh': np.cumsum(buy_hold_returns),
            'trade_log': trade_log,
            'sharpe_bh': sharpe_ratio_bh,
            'return_bh': total_return_bh
        })

    # --- 12. Final Leaderboard ---
    print("\n\n=======================================================")
    print("--- PHASE 2 LEADERBOARD (Best Confidence) ---")
    print("=======================================================")
    sorted_results = sorted(all_results, key=lambda x: x['sharpe'], reverse=True)

    for i, res in enumerate(sorted_results):
        print(f"--- Rank #{i+1} ---")
        print(f"  Confidence: {res['confidence']:.0%}")
        print(f"  Strategy Sharpe: {res['sharpe']:.2f} (B&H Sharpe: {res['sharpe_bh']:.2f})")
        print(f"  Strategy Return: {res['return']:.2%} (B&H Return: {res['return_bh']:.2%})")
        print(f"  Trades Made: {res['trades']}\n")

    # --- Plot the WINNING strategy ---
    best_run = sorted_results[0]

    print("Plotting the #1 ranked strategy...")
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df = pd.DataFrame({
        'Strategy Returns': best_run['plot_returns'],
        'Buy & Hold Returns': best_run['plot_bh']
    }, index=dates_final)

    plot_df.plot(
        ax=ax,
        title=f"WINNER: Conf {best_run['confidence']:.0%} (Sharpe: {best_run['sharpe']:.2f}) vs. B&H (Sharpe: {best_run['sharpe_bh']:.2f})",
        legend=True
    )

    # Plot trade execution points
    trade_log = best_run['trade_log']
    buy_dates = [trade[0] for trade in trade_log if trade[1] == 'buy']
    buy_prices = [trade[2] for trade in trade_log if trade[1] == 'buy']
    sell_dates = [trade[0] for trade in trade_log if trade[1] == 'sell']
    sell_prices = [trade[2] for trade in trade_log if trade[1] == 'sell']

    ax.scatter(buy_dates, buy_prices, marker='^', color='green', s=100, label='Buy Signal', zorder=5)
    ax.scatter(sell_dates, sell_prices, marker='v', color='red', s=100, label='Sell Signal', zorder=5)

    ax.set_ylabel('Cumulative Returns')
    ax.set_xlabel('Date')
    ax.grid(True)
    ax.legend()
    fig.savefig('backtest_CHAMPION_results.png')
    print("Saved plot to backtest_CHAMPION_results.png")

# =============================================================================
# RUNNER
# =============================================================================
if __name__ == "__main__":

    #run_phase_1_problem_finder()
    run_phase_2_champion_trainer()

    print("\n--- Script Complete ---")