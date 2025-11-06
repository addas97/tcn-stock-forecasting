# Two-Phase TCN Stock Market Predictor

This project implements a sophisticated, end-to-end framework for forecasting stock market direction (Buy, Sell, or Hold) using deep learning.

The core idea is a unique **two-phase methodology**:
1.  **Phase 1: The "Problem Finder"** - Instead of blindly picking a prediction target (e.g., "predict the next day's price"), this phase uses a fast proxy model (`RandomForestClassifier`) to find the *most predictable problem definition*. It meta-tunes the "question" itself, testing various time horizons (e.g., "a 5% move in 10 days" vs. "a 2% move in 3 days") to find the one with the highest potential accuracy.
2.  **Phase 2: The "Champion Trainer"** - Once the "best problem" is identified, this phase trains a powerful, sequence-aware **Temporal Convolutional Network (TCN)** to solve it. This deep learning model analyzes a 64-day window of market features to generate a high-confidence forecast.

The framework handles everything from data ingestion and feature engineering to model training, hyperparameter tuning, and a full backtest with confidence-based signal filtering.

## 🚀 Key Features

* **Novel Two-Phase Pipeline:** Finds the most "solvable" market prediction problem *before* training a complex model.
* **Deep Learning Core:** Uses a **Temporal Convolutional Network (TCN)**, a model perfectly suited for capturing long-range dependencies in financial time-series data.
* **Advanced Feature Engineering:** Generates over 16 features, including:
    * **Quantitative:** Realized Variance, Skewness, and Kurtosis.
    * **Contextual:** Market/sector relative strength (vs. QQQ, SOXX) and volatility (VVIX).
    * **Technical Analysis:** MACD, ATR, Detrended Volume, and more via `pandas_ta`.
* **Dimensionality Reduction:** Uses **PCA** to distill 16+ features into 8 core "super-features," reducing noise and improving model efficiency.
* **Robust Training:** Includes class balancing (via undersampling) to handle the common "Hold"-heavy dataset.
* **Full Backtesting:** The final "Champion" model is backtested against a Buy & Hold benchmark, tuning for a *confidence threshold* to filter out low-quality signals.

## 📈 How It Works: The Pipeline

The script is broken into two distinct, runnable phases.

### Phase 1: Problem Finder
This script's goal is to find the most predictable setup.

1.  **Load Data:** Downloads historical data for the target ticker (e.g., `GOOG`) and contextual tickers (`^VVIX`, `QQQ`, `SOXX`).
2.  **Engineer Features:** Calculates all 16+ features.
3.  **Meta-Loop:** Iterates through a grid of `look_forward_days` and `threshold` percentages.
4.  **Create Labels:** For each combination, it creates a 3-class target (Buy/Sell/Hold).
5.  **Proxy Model:** Trains a fast `RandomForestClassifier` on each problem definition.
6.  **Leaderboard:** Prints a final report ranking the most accurate "problem" (e.g., "Predicting a 5% move over 10 days" might be Rank #1).

### Phase 2: Champion Trainer
This script uses the winning parameters from Phase 1 to train the "champion" TCN model.

1.  **Load & Prep:** Loads data using the single "best" problem definition.
2.  **Scale & PCA:** Scales the data and applies PCA (`n_components=8`).
3.  **Create Windows:** Converts the 2D data into 3D windows (e.g., `(samples, 64, 8)`) for the TCN.
4.  **Balance Data:** Undersamples the training set to ensure the model learns from Buy, Sell, and Hold signals equally.
5.  **TCN Hyper-Tuning:** Trains multiple TCN models, tuning `nb_filters` and `kernel_size`.
6.  **Evaluate:** Selects the best TCN based on test set accuracy and prints a classification report.
7.  **Backtest:** Runs a vector-based backtest on the champion model, tuning the signal `confidence` (0-1) to find the best risk-adjusted (Sharpe) returns.
8.  **Plot Results:** Saves a `backtest_CHAMPION_results.png` plot comparing the TCN strategy to Buy & Hold.

## 💻 Technology Stack

* **Core Model:** `tensorflow` (Keras)
* **TCN Layer:** `keras-tcn`
* **ML & Preprocessing:** `scikit-learn` (PCA, StandardScaler, RandomForest)
* **Data & TA:** `pandas`, `pandas_ta`, `numpy`
* **Data Source:** `yfinance`
* **Plotting:** `matplotlib`

## 🏃 How to Use

1.  Clone the repository:
    ```bash
    git clone [https://github.com/your-username/tcn-financial-forecasting.git](https://github.com/your-username/tcn-financial-forecasting.git)
    cd tcn-financial-forecasting
    ```

2.  Install the required libraries (a `requirements.txt` should be created):
    ```bash
    pip install pandas pandas_ta numpy yfinance tensorflow scikit-learn keras-tcn matplotlib arch
    ```

3.  **Run Phase 1 (Problem Finder):**
    * In the `if __name__ == "__main__":` block, make sure `run_phase_1_problem_finder()` is **uncommented**.
    * Run the script: `python your_script_name.py`
    * Observe the "PHASE 1 LEADERBOARD" output in your terminal. Note the winning `Look Forward` and `Threshold` values.

4.  **Configure Phase 2 (Champion Trainer):**
    * Open the script and update the `CHAMPION_SETTINGS` dictionary with the winning values from Phase 1.
    * Comment out `run_phase_1_problem_finder()` and **uncomment** `run_phase_2_champion_trainer()`.

5.  **Run Phase 2:**
    * Run the script again: `python your_script_name.py`
    * The script will now tune the TCN and run the final backtest.
    * Check your directory for `backtest_CHAMPION_results.png` to see the final equity curve.

## Disclaimer

This project is for educational and research purposes only. It is not financial advice. Past performance is not indicative of future results.
