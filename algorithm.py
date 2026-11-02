# =====================================================================
#  ALGORITHM  -  the complete training logic in ONE file
#
#  What this file does:
#    1. Reads the settings from configurations.txt
#    2. Loads every .csv that data-generator.py downloaded
#    3. Turns the raw candles into scale-free "features" (the columns
#       the model actually looks at)
#    4. Trains two basic machine-learning models, giving MORE RECENT
#       candles a HIGHER weight (exponential decay, see HALF_LIFE_DAYS):
#           - a regressor  -> expected % move over the next HORIZON
#           - a classifier -> probability that the price will be UP
#    5. Validates them on the most recent unseen part of the data
#    6. Saves the model + a small metadata file in the Model folder
#
#  prediction.py imports build_features() / predict_from_candles() from
#  here, so training and live prediction always use identical logic.
#
#  Everything you may want to tune is in the TUNING block just below.
# =====================================================================

import glob
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)

# ---------------------------------------------------------------
#  TUNING  (change these, then main.py retrains automatically)
# ---------------------------------------------------------------
HORIZON_MINUTES = 60      # how far ahead the model predicts (60 = next hour)
HALF_LIFE_DAYS = 60       # every 60 days of age, a candle counts half as much
HOLDOUT_FRACTION = 0.20   # newest 20% of the data is kept unseen for scoring
RETURN_LAGS = (1, 3, 6, 12, 36, 72)   # candles used for the return features
WARMUP = 100              # candles of history needed to compute one feature row
MIN_TRAIN_ROWS = 2000     # refuse to train on less data than this
MODEL_VERSION = 1         # bump it to force every model to retrain

# ---------------------------------------------------------------
#  Terminal colours (same convention as the other scripts)
# ---------------------------------------------------------------
os.system('')               # enables ANSI colour codes on Windows consoles
RESET = '\033[0m'
BOLD = '\033[1m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
MAGENTA = '\033[95m'

# ---------------------------------------------------------------
#  Paths / constants
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, 'configurations.txt')
MODEL_DIR = os.path.join(BASE_DIR, 'Model')
DATE_FORMAT = '%d-%m-%Y'
UNIT_MS = {'s': 1_000, 'm': 60_000, 'h': 3_600_000, 'd': 86_400_000}
REQUIRED_KEYS = ('trade', 'startDate', 'finishDate', 'interval')

CSV_COLUMNS = ['Open_Time', 'Open', 'High', 'Low', 'Close', 'Volume',
               'Close_Time', 'Quote_Volume', 'Trades', 'Taker_Buy_Base',
               'Taker_Buy_Quote']

# The columns the model really looks at (all scale-free, see build_features)
FEATURE_NAMES = (
    [f'ret_{lag}' for lag in RETURN_LAGS]
    + ['body', 'range', 'upper_wick', 'lower_wick',
       'vol_12', 'vol_48', 'volume_ratio', 'trades_ratio',
       'taker_ratio', 'taker_ratio_12', 'rsi_14',
       'dist_ma_12', 'dist_ma_96', 'hour_sin', 'hour_cos']
)


# ---------------------------------------------------------------
#  Configuration (same parsing rules as data-generator.py)
# ---------------------------------------------------------------
def load_config(config_path=CONFIG_FILE):
    """Reads trade / startDate / finishDate / interval from configurations.txt."""
    try:
        with open(config_path, 'r', encoding='utf-8') as config_file:
            raw_lines = config_file.readlines()
    except FileNotFoundError:
        raise SystemExit(f'ERROR: configurations.txt was not found '
                         f'(looked at: {config_path}).')

    values = {}
    for line_number, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue
        if '=' not in line:
            raise SystemExit(f'ERROR: configurations.txt line {line_number} has '
                             f"no '=' : {raw_line.strip()!r}")
        key, _, text = line.partition('=')
        values[key.strip()] = text.strip().strip('"').strip("'").strip()

    missing = [key for key in REQUIRED_KEYS if not values.get(key)]
    if missing:
        raise SystemExit('ERROR: configurations.txt is missing: ' + ', '.join(missing))
    for key in ('startDate', 'finishDate'):
        try:
            datetime.strptime(values[key], DATE_FORMAT)
        except ValueError:
            raise SystemExit(f"ERROR: {key} must look like dd-mm-yyyy "
                             f"(got {values[key]!r})")
    return values


def convert_interval(raw_interval):
    """'5-minute' -> ('5m', 300000)   (same rule as data-generator.py)"""
    digits = ''.join(ch for ch in raw_interval[:2] if ch.isdigit())
    unit_word = raw_interval.split('-', 1)[1] if '-' in raw_interval else raw_interval
    unit_letter = unit_word[0].lower() if unit_word else ''
    if not digits or unit_letter not in UNIT_MS:
        raise SystemExit(f"ERROR: cannot understand interval '{raw_interval}'")
    number = int(digits)
    return f'{number}{unit_letter}', number * UNIT_MS[unit_letter]


def horizon_candles(interval_ms):
    """How many candles ahead the model predicts (at least 1)."""
    return max(1, round(HORIZON_MINUTES * 60_000 / interval_ms))


# ---------------------------------------------------------------
#  Where the data and the model live
# ---------------------------------------------------------------
def data_root(cfg):
    return os.path.join(BASE_DIR, 'Data', cfg['trade'], cfg['interval'])


def expected_csvs(cfg):
    """Paths of every daily .csv the generator should have produced.
    Days that have not happened yet (UTC) are not expected."""
    start = datetime.strptime(cfg['startDate'], DATE_FORMAT).date()
    finish = datetime.strptime(cfg['finishDate'], DATE_FORMAT).date()
    last = min(finish, datetime.now(timezone.utc).date())
    root = data_root(cfg)
    paths = []
    day = start
    while day <= last:
        month_dir = os.path.join(root, str(day.year),
                                 f"{day.month}-{day.strftime('%B')}")
        paths.append(os.path.join(month_dir,
                                  f'{day.day:02d}-{day.month:02d}-{day.year}.csv'))
        day += timedelta(days=1)
    return paths


def list_csvs(cfg):
    return sorted(glob.glob(os.path.join(data_root(cfg), '**', '*.csv'),
                            recursive=True))


def model_paths(cfg):
    stem = f"{cfg['trade']}_{cfg['interval']}"
    return (os.path.join(MODEL_DIR, stem + '.joblib'),
            os.path.join(MODEL_DIR, stem + '.json'))


def current_signature(cfg):
    """Everything that, when changed, makes the saved model outdated:
    settings, tuning constants and the data files (count + total size)."""
    files = list_csvs(cfg)
    return {
        'model_version': MODEL_VERSION,
        'trade': cfg['trade'],
        'interval': cfg['interval'],
        'startDate': cfg['startDate'],
        'finishDate': cfg['finishDate'],
        'horizon_minutes': HORIZON_MINUTES,
        'half_life_days': HALF_LIFE_DAYS,
        'holdout_fraction': HOLDOUT_FRACTION,
        'csv_files': len(files),
        'csv_bytes': int(sum(os.path.getsize(path) for path in files)),
    }


def model_is_current(cfg):
    """Verifies through the saved files whether training can be skipped.
    Returns (True/False, reason text)."""
    model_file, meta_file = model_paths(cfg)
    if not (os.path.isfile(model_file) and os.path.isfile(meta_file)):
        return False, 'no saved model found'
    try:
        with open(meta_file, 'r', encoding='utf-8') as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False, 'metadata file is unreadable'
    saved = meta.get('signature', {})
    now = current_signature(cfg)
    for key, value in now.items():
        if saved.get(key) != value:
            return False, f"'{key}' changed ({saved.get(key)} -> {value})"
    return True, 'settings and data match the saved model'


# ---------------------------------------------------------------
#  Loading the .csv files
# ---------------------------------------------------------------
def load_data(cfg):
    """Reads every daily .csv into ONE time-sorted DataFrame."""
    files = list_csvs(cfg)
    if not files:
        raise SystemExit('ERROR: no .csv files found - run data-generator.py first.')
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        if len(frame):
            frames.append(frame)
    if not frames:
        raise SystemExit('ERROR: every .csv file is empty.')
    data = pd.concat(frames, ignore_index=True)
    data['Open_Time'] = pd.to_datetime(data['Open_Time'])
    data = (data.drop_duplicates('Open_Time')
                .sort_values('Open_Time')
                .reset_index(drop=True))
    for column in ('Open', 'High', 'Low', 'Close', 'Volume', 'Trades',
                   'Taker_Buy_Base'):
        data[column] = pd.to_numeric(data[column], errors='coerce')
    return data


# ---------------------------------------------------------------
#  FEATURES: the columns we consider most important
#
#  Raw prices are NOT used (the BTC price level changes all year, so
#  the model would learn nothing). Everything is a ratio / return.
#    returns     - momentum over several horizons          (Close)
#    candle shape- body and wicks of the candle    (Open High Low Close)
#    volatility  - how violent the recent moves were       (Close)
#    volume      - volume and trade count vs their average (Volume, Trades)
#    taker ratio - share of volume bought aggressively (Taker_Buy_Base)
#    rsi / MAs   - overbought-oversold and trend distance  (Close)
#    time of day - sessions have different behaviour       (Open_Time)
# ---------------------------------------------------------------
def build_features(candles, interval_ms):
    """candles: DataFrame with the CSV columns and a datetime Open_Time.
    Returns (features, contiguous):
      features   - one row of features per candle
      contiguous - True where the previous WARMUP candles have no gaps"""
    close = candles['Close']
    open_ = candles['Open']
    high = candles['High']
    low = candles['Low']
    volume = candles['Volume']
    trades = candles['Trades']
    taker_base = candles['Taker_Buy_Base']

    feats = pd.DataFrame(index=candles.index)
    ret_1 = close.pct_change()
    for lag in RETURN_LAGS:
        feats[f'ret_{lag}'] = close.pct_change(lag)

    top = np.maximum(open_, close)
    bottom = np.minimum(open_, close)
    feats['body'] = (close - open_) / open_
    feats['range'] = (high - low) / close
    feats['upper_wick'] = (high - top) / close
    feats['lower_wick'] = (bottom - low) / close

    feats['vol_12'] = ret_1.rolling(12).std()
    feats['vol_48'] = ret_1.rolling(48).std()
    feats['volume_ratio'] = volume / volume.rolling(48).mean()
    feats['trades_ratio'] = trades / trades.rolling(48).mean()

    taker_ratio = (taker_base / volume).where(volume > 0, 0.5)
    feats['taker_ratio'] = taker_ratio
    feats['taker_ratio_12'] = taker_ratio.rolling(12).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    relative_strength = gain / loss
    rsi = 100 - 100 / (1 + relative_strength)
    feats['rsi_14'] = rsi.where(loss > 0, 100.0).where(gain + loss > 0, 50.0)

    feats['dist_ma_12'] = close / close.rolling(12).mean() - 1
    feats['dist_ma_96'] = close / close.rolling(96).mean() - 1

    hour = (candles['Open_Time'].dt.hour
            + candles['Open_Time'].dt.minute / 60.0)
    feats['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    feats['hour_cos'] = np.cos(2 * np.pi * hour / 24)

    feats = feats.replace([np.inf, -np.inf], np.nan)[FEATURE_NAMES]
    span = candles['Open_Time'] - candles['Open_Time'].shift(WARMUP)
    contiguous = span == pd.Timedelta(milliseconds=WARMUP * interval_ms)
    return feats, contiguous


def make_dataset(candles, interval_ms, horizon):
    """Features X, targets y (future % move) and times for every usable row."""
    feats, contiguous = build_features(candles, interval_ms)
    future_close = candles['Close'].shift(-horizon)
    target = (future_close / candles['Close'] - 1) * 100          # in percent
    target_gap = candles['Open_Time'].shift(-horizon) - candles['Open_Time']
    target_ok = target_gap == pd.Timedelta(milliseconds=horizon * interval_ms)

    usable = contiguous & target_ok & target.notna() & feats.notna().all(axis=1)
    return (feats[usable].reset_index(drop=True),
            target[usable].reset_index(drop=True),
            candles.loc[usable, 'Open_Time'].reset_index(drop=True))


def recency_weights(times):
    """Exponential decay: newest candle = 1.0, one half-life older = 0.5,
    two half-lives older = 0.25 ... so recent data matters much more."""
    age_days = (times.max() - times).dt.total_seconds() / 86_400
    return np.power(0.5, age_days / HALF_LIFE_DAYS).to_numpy()


# ---------------------------------------------------------------
#  Models
# ---------------------------------------------------------------
def new_regressor():
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=42)


def new_classifier():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=42)


def fit_models(X, y, times):
    """Trains both models with recency weights. Returns (regressor, classifier)."""
    weights = recency_weights(times)
    regressor = new_regressor().fit(X, y, sample_weight=weights)
    classifier = new_classifier().fit(X, (y > 0).astype(int), sample_weight=weights)
    return regressor, classifier


def evaluate(regressor, classifier, X_test, y_test):
    """Scores the models on data they have never seen."""
    predicted = regressor.predict(X_test)
    nonzero = y_test != 0
    direction_accuracy = float(np.mean(np.sign(predicted[nonzero])
                                       == np.sign(y_test[nonzero])))
    prob_up = classifier.predict_proba(X_test)[:, 1]
    actual_up = (y_test > 0).to_numpy()
    classifier_accuracy = float(np.mean((prob_up >= 0.5) == actual_up))

    share_up = float(np.mean(actual_up))
    sure = (prob_up >= 0.55) | (prob_up <= 0.45)
    sure_accuracy = (float(np.mean((prob_up[sure] >= 0.5) == actual_up[sure]))
                     if sure.any() else None)
    return {
        'test_rows': int(len(y_test)),
        'direction_accuracy': direction_accuracy,
        'classifier_accuracy': classifier_accuracy,
        'baseline_accuracy': max(share_up, 1 - share_up),
        'confident_accuracy': sure_accuracy,
        'confident_share': float(np.mean(sure)),
        'mae_model': float(np.mean(np.abs(y_test - predicted))),
        'mae_zero': float(np.mean(np.abs(y_test))),
    }


# ---------------------------------------------------------------
#  TRAINING  (called by main.py)
# ---------------------------------------------------------------
def train(cfg):
    print(f'{BOLD}{MAGENTA}' + ' TRAINING '.center(78, '=') + RESET)
    interval_symbol, interval_ms = convert_interval(cfg['interval'])
    horizon = horizon_candles(interval_ms)

    print(f'{CYAN}Loading .csv files ...{RESET}')
    candles = load_data(cfg)
    print(f'{CYAN}Candles loaded      : {len(candles):,} '
          f'({candles["Open_Time"].iloc[0]} -> {candles["Open_Time"].iloc[-1]}){RESET}')

    X, y, times = make_dataset(candles, interval_ms, horizon)
    if len(X) < MIN_TRAIN_ROWS:
        raise SystemExit(f'ERROR: only {len(X)} usable rows (need {MIN_TRAIN_ROWS}). '
                         f'Download a longer date range or a smaller interval.')
    print(f'{CYAN}Usable training rows: {len(X):,} | features: {len(FEATURE_NAMES)} '
          f'| horizon: {horizon} candle(s) = {horizon * interval_ms // 60_000} min{RESET}')
    print(f'{CYAN}Recency weighting   : half-life {HALF_LIFE_DAYS} days '
          f'(oldest row weight {recency_weights(times).min():.4f}, newest 1.0){RESET}')

    # --- validation: train on the older part, test on the newest part ---
    cut = int(len(X) * (1 - HOLDOUT_FRACTION))
    train_end = max(1, cut - horizon)            # gap so targets never overlap
    X_train, y_train, t_train = X.iloc[:train_end], y.iloc[:train_end], times.iloc[:train_end]
    X_test, y_test = X.iloc[cut:], y.iloc[cut:]

    if (y_train > 0).nunique() < 2:
        raise SystemExit('ERROR: the training data never goes both up and down.')

    print(f'{CYAN}Validating on the newest {HOLDOUT_FRACTION:.0%} '
          f'({len(X_test):,} rows the model never saw) ...{RESET}')
    regressor, classifier = fit_models(X_train, y_train, t_train)
    metrics = evaluate(regressor, classifier, X_test, y_test)

    # --- final models: retrained on ALL the data ---
    print(f'{CYAN}Training the final models on all {len(X):,} rows ...{RESET}')
    regressor, classifier = fit_models(X, y, times)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_file, meta_file = model_paths(cfg)
    trained_at = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    signature = current_signature(cfg)
    bundle = {
        'regressor': regressor,
        'classifier': classifier,
        'features': list(FEATURE_NAMES),
        'trade': cfg['trade'],
        'interval': cfg['interval'],
        'interval_symbol': interval_symbol,
        'interval_ms': interval_ms,
        'horizon_candles': horizon,
        'metrics': metrics,
        'trained_at': trained_at,
        'data_end': str(candles['Open_Time'].iloc[-1]),
    }
    joblib.dump(bundle, model_file)
    with open(meta_file, 'w', encoding='utf-8') as handle:
        json.dump({'signature': signature, 'metrics': metrics,
                   'trained_at': trained_at, 'rows': int(len(X))}, handle, indent=2)

    # --- report ---
    print(f'{BOLD}{MAGENTA}' + ' VALIDATION RESULT (unseen newest data) '.center(78, '-') + RESET)
    print(f'{CYAN}Direction accuracy (regressor)  : {metrics["direction_accuracy"]:.1%}')
    print(f'Direction accuracy (classifier) : {metrics["classifier_accuracy"]:.1%}')
    print(f'Always-guess-majority baseline  : {metrics["baseline_accuracy"]:.1%}')
    if metrics['confident_accuracy'] is not None:
        print(f'When the classifier is confident: {metrics["confident_accuracy"]:.1%} '
              f'correct on {metrics["confident_share"]:.0%} of the rows')
    print(f'Average size error (model)      : {metrics["mae_model"]:.4f} %')
    print(f'Average size error (predict 0)  : {metrics["mae_zero"]:.4f} %{RESET}')
    edge = metrics['classifier_accuracy'] - metrics['baseline_accuracy']
    if edge > 0.01:
        print(f'{GREEN}The model beats the baseline by {edge:.1%} on unseen data.{RESET}')
    else:
        print(f'{YELLOW}The model does NOT clearly beat the baseline - short-term '
              f'crypto moves are very close to random.{RESET}')
    print(f'{GREEN}Model saved: {os.path.relpath(model_file, BASE_DIR)}{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)
    return bundle


# ---------------------------------------------------------------
#  Using the saved model (called by prediction.py)
# ---------------------------------------------------------------
def load_model(cfg):
    model_file, _meta = model_paths(cfg)
    if not os.path.isfile(model_file):
        raise SystemExit('ERROR: no trained model found - run main.py first.')
    return joblib.load(model_file)


def predict_from_candles(bundle, candles):
    """candles: the most recent CLOSED candles (at least WARMUP + 1, no gaps).
    Returns the model's forecast made from the last candle."""
    feats, contiguous = build_features(candles, bundle['interval_ms'])
    last = feats.iloc[[-1]][bundle['features']]
    if not bool(contiguous.iloc[-1]) or last.isna().values.any():
        raise ValueError('not enough clean recent candles to compute the features')
    pct_move = float(bundle['regressor'].predict(last)[0])
    prob_up = float(bundle['classifier'].predict_proba(last)[0, 1])
    return {
        'pct_move': pct_move,
        'prob_up': prob_up,
        'candle_open': candles['Open_Time'].iloc[-1],
    }


if __name__ == '__main__':
    train(load_config())
