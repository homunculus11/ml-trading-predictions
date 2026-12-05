# =====================================================================
#  LONG-TERM FORECAST ENGINE  (8-hour and 1-day horizons)
#
#  A clean-slate replacement for the 5-minute model:
#    - trains on years of hourly Binance candles (downloaded + cached)
#    - predicts direction and expected move 8h / 24h ahead
#    - evaluated chronologically (no look-ahead): accuracy vs baseline,
#      AUC, calibration error, and threshold-signal stats
#
#  Used by  train-longterm.py  (training) and  server.py  (serving).
#  All settings live in configurations.txt (longTerm* keys).
# =====================================================================

import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, 'configurations.txt')
CACHE_DIR = os.path.join(BASE_DIR, 'LongTerm')
MODEL_DIR = os.path.join(BASE_DIR, 'Models_LongTerm')
BINANCE_URL = 'https://api.binance.com/api/v3'
REQUEST_TIMEOUT = 20

DEFAULTS = {
    'longTermTrades': 'BTCUSDT, ETHUSDT',
    'longTermInterval': '1h',
    'longTermHistoryDays': '1095',
    'longTermHorizons': '8, 24',
    'longTermThreshold': '0.55',
    'longTermTestSize': '0.20',
}

INTERVAL_MS = {
    '15m': 15 * 60_000, '30m': 30 * 60_000, '1h': 3_600_000,
    '2h': 7_200_000, '4h': 14_400_000, '6h': 21_600_000,
    '8h': 28_800_000, '12h': 43_200_000, '1d': 86_400_000,
}


# ------------------------------------------------------------- settings
def load_settings():
    """Reads the longTerm* keys from configurations.txt (defaults if absent)."""
    values = dict(DEFAULTS)
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, _, val = line.partition('=')
                key = key.strip()
                if key in values:
                    values[key] = val.strip()
    except OSError:
        pass
    trades = [t.strip().upper() for t in values['longTermTrades'].split(',')
              if t.strip()]
    horizons = []
    for part in values['longTermHorizons'].split(','):
        part = part.strip().lower().rstrip('h')
        try:
            hours = int(float(part))
        except ValueError:
            continue
        if hours > 0 and hours not in horizons:
            horizons.append(hours)
    return {
        'trades': trades or ['BTCUSDT'],
        'interval': values['longTermInterval'].strip(),
        'history_days': max(180, int(float(values['longTermHistoryDays']))),
        'horizons': horizons or [8, 24],
        'threshold': float(values['longTermThreshold']),
        'test_size': min(0.4, max(0.1, float(values['longTermTestSize']))),
    }


def interval_ms(interval):
    return INTERVAL_MS.get(interval, 3_600_000)


def bars_for_hours(hours, interval):
    return max(1, round(hours * 3_600_000 / interval_ms(interval)))


# ------------------------------------------------------------- Binance I/O
def _fetch_klines(symbol, interval, start_ms=None, limit=1000):
    params = {'symbol': symbol, 'interval': interval, 'limit': str(limit)}
    if start_ms is not None:
        params['startTime'] = str(int(start_ms))
    last_error = None
    for _attempt in range(3):
        try:
            response = requests.get(BINANCE_URL + '/klines', params=params,
                                    timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.RequestException, ValueError) as error:
            last_error = error
            time.sleep(1)
    raise RuntimeError(f'Binance klines unreachable: {last_error}')


def _klines_to_frame(klines, interval='1h'):
    if not klines:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
    frame = pd.DataFrame(klines).iloc[:, :6]
    frame.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume']
    frame['open_time'] = frame['open_time'].astype('int64')
    for column in ('open', 'high', 'low', 'close', 'volume'):
        frame[column] = frame[column].astype('float64')
    # drop a still-forming candle: its close time is in the future
    now_ms = int(time.time() * 1000)
    step = interval_ms(interval)
    frame = frame[frame['open_time'] + step <= now_ms]
    frame = frame.drop_duplicates('open_time').sort_values('open_time')
    frame = frame.reset_index(drop=True)
    frame.index = pd.to_datetime(frame['open_time'], unit='ms', utc=True)
    return frame.drop(columns=['open_time'])


def _cache_path(symbol, interval):
    return os.path.join(CACHE_DIR, f'{symbol}_{interval}.csv')


def ensure_history(symbol, interval, days, progress=print):
    """Returns a DataFrame of hourly candles for `days` days, downloading
    only the missing tail on later runs (the CSV cache keeps it fast)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(symbol, interval)
    step = interval_ms(interval)
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - days * 86_400_000

    cached = pd.DataFrame()
    if os.path.isfile(path):
        try:
            cached = pd.read_csv(path)
            cached['open_time'] = cached['open_time'].astype('int64')
            cached = cached.drop_duplicates('open_time').sort_values('open_time')
        except (OSError, ValueError, KeyError):
            cached = pd.DataFrame()

    cursor = start_ms
    if not cached.empty:
        last = int(cached['open_time'].iloc[-1])
        cursor = max(start_ms, last + step)
        progress(f'  {symbol}: cache has {len(cached):,} bars, '
                 f'fetching from {datetime.fromtimestamp(cursor / 1000, timezone.utc):%Y-%m-%d %H:%M}')

    batches = []
    while cursor < now_ms:
        batch = _fetch_klines(symbol, interval, cursor, 1000)
        if not batch:
            break
        batches.append(batch)
        cursor = int(batch[-1][0]) + step
        if len(batch) < 1000:
            break

    fresh = _klines_to_frame([row for batch in batches for row in batch], interval)
    if not cached.empty and not fresh.empty:
        cached_frame = cached.copy()
        cached_frame.index = pd.to_datetime(cached_frame['open_time'], unit='ms', utc=True)
        combined = pd.concat([cached_frame.drop(columns=['open_time']), fresh])
    elif not fresh.empty:
        combined = fresh
    else:
        if cached.empty:
            raise RuntimeError(f'no candles returned for {symbol}')
        cached_frame = cached.copy()
        cached_frame.index = pd.to_datetime(cached_frame['open_time'], unit='ms', utc=True)
        combined = cached_frame.drop(columns=['open_time'])

    combined = combined[~combined.index.duplicated(keep='last')].sort_index()
    combined = combined[combined.index >= pd.to_datetime(start_ms, unit='ms', utc=True)]

    out = combined.rename_axis('timestamp').reset_index()
    out['open_time'] = out['timestamp'].astype('int64') // 1_000_000
    out = out[['open_time', 'open', 'high', 'low', 'close', 'volume']]
    out.to_csv(path, index=False)
    progress(f'  {symbol}: {len(combined):,} hourly bars cached '
             f'({combined.index[0]:%Y-%m-%d} to {combined.index[-1]:%Y-%m-%d})')
    return combined


# ------------------------------------------------------------- features
def _rsi(series, window):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df):
    """Vectorised 1h feature set: trend, momentum, volatility, volume,
    positioning and time-of-day seasonality. No look-ahead anywhere."""
    close, high, low, open_, volume = (df['close'], df['high'], df['low'],
                                       df['open'], df['volume'])
    feat = pd.DataFrame(index=df.index)
    log_close = np.log(close)

    for window in (1, 3, 6, 12, 24, 48, 72, 168):
        feat[f'ret_{window}'] = log_close.diff(window)

    hourly_ret = log_close.diff()
    for window in (24, 72, 168):
        feat[f'vol_{window}'] = hourly_ret.rolling(window).std()

    feat['rsi_14'] = _rsi(close, 14)
    feat['rsi_48'] = _rsi(close, 48)

    for window in (24, 72, 168, 336):
        feat[f'sma_{window}'] = close / close.rolling(window).mean() - 1

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    feat['macd_hist'] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    true_range = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    feat['atr_24'] = true_range.rolling(24).mean() / close

    high24, low24 = high.rolling(24).max(), low.rolling(24).min()
    feat['range_pos_24'] = (close - low24) / (high24 - low24)
    high168, low168 = high.rolling(168).max(), low.rolling(168).min()
    feat['dist_high_168'] = close / high168 - 1
    feat['dist_low_168'] = close / low168 - 1
    feat['dd_720'] = close / close.rolling(720).max() - 1

    for window in (24, 168):
        mean = volume.rolling(window).mean()
        std = volume.rolling(window).std()
        feat[f'vol_z_{window}'] = (volume - mean) / std.replace(0, np.nan)

    span = (high - low).replace(0, np.nan)
    feat['body'] = (close - open_) / span
    feat['upper_wick'] = (high - np.maximum(open_, close)) / span
    feat['lower_wick'] = (np.minimum(open_, close) - low) / span

    hours = feat.index.hour.to_numpy()
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)
    dows = feat.index.dayofweek.to_numpy()
    feat['dow_sin'] = np.sin(2 * np.pi * dows / 7)
    feat['dow_cos'] = np.cos(2 * np.pi * dows / 7)
    return feat


def make_dataset(df, hours, interval):
    """Feature matrix + forward-return label for a given horizon."""
    n_bars = bars_for_hours(hours, interval)
    features = build_features(df)
    forward = df['close'].shift(-n_bars) / df['close'] - 1
    dataset = features.copy()
    dataset['__fwd'] = forward
    dataset['__y'] = (forward > 0).astype('int64')
    dataset = dataset.dropna()
    return dataset, n_bars


# ------------------------------------------------------------- training
def _calibration_error(probs, labels, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = len(probs)
    error = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1 else probs <= 1)
        if mask.sum() == 0:
            continue
        gap = abs(probs[mask].mean() - labels[mask].mean())
        error += gap * mask.sum() / total
    return float(error)


def _signal_stats(probs, labels, returns, threshold, stride):
    """Non-overlapping long/short signal stats at a probability threshold."""
    out = {}
    for side, mask in (('long', probs >= threshold),
                       ('short', probs <= 1 - threshold)):
        idx = np.flatnonzero(mask)[::stride]
        if len(idx) == 0:
            out[side] = {'trades': 0}
            continue
        hits = labels[idx]
        rets = returns[idx]
        out[side] = {
            'trades': int(len(idx)),
            'hit_rate': float(hits.mean()),
            'avg_return': float(rets.mean()),
            'median_return': float(np.median(rets)),
        }
    return out


def train_symbol(symbol, hours, settings, progress=print):
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)
    from sklearn.metrics import roc_auc_score

    interval = settings['interval']
    progress(f'\n[{symbol} · {hours}h] downloading/caching hourly history…')
    df = ensure_history(symbol, interval, settings['history_days'], progress)
    if len(df) < 2000:
        raise RuntimeError(f'not enough history for {symbol}: {len(df)} bars')

    dataset, n_bars = make_dataset(df, hours, interval)
    if len(dataset) < 1000:
        raise RuntimeError(f'not enough usable rows for {symbol}: {len(dataset)}')

    feature_cols = [c for c in dataset.columns if not c.startswith('__')]
    split = int(len(dataset) * (1 - settings['test_size']))
    train = dataset.iloc[:max(0, split - n_bars)]      # purge the label gap
    test = dataset.iloc[split:]

    X_train, y_train = train[feature_cols], train['__y'].to_numpy()
    X_test, y_test = test[feature_cols], test['__y'].to_numpy()
    r_test = test['__fwd'].to_numpy()

    progress(f'[{symbol} · {hours}h] training on {len(train):,} rows, '
             f'testing on {len(test):,}…')
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=100, l2_regularization=1.0,
        random_state=42, early_stopping=False)
    reg = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=100, l2_regularization=1.0,
        random_state=42, early_stopping=False)
    clf.fit(X_train, y_train)
    reg.fit(X_train, train['__fwd'].to_numpy())

    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    accuracy = float((preds == y_test).mean())
    baseline = float(max(y_test.mean(), 1 - y_test.mean()))
    expected = reg.predict(X_test)
    zero_rmse = float(np.sqrt(np.mean(r_test ** 2)))
    model_rmse = float(np.sqrt(np.mean((expected - r_test) ** 2)))

    metrics = {
        'accuracy': accuracy,
        'baseline': baseline,
        'edge': accuracy - baseline,
        'auc': float(roc_auc_score(y_test, probs)) if len(set(y_test)) > 1 else 0.5,
        'calibration_error': _calibration_error(probs, y_test),
        'test_rows': int(len(test)),
        'test_from': f'{test.index[0]:%Y-%m-%d %H:%M}',
        'test_to': f'{test.index[-1]:%Y-%m-%d %H:%M}',
        'threshold': settings['threshold'],
        'signals': _signal_stats(probs, y_test, r_test,
                                 settings['threshold'], n_bars),
        'return_rmse': model_rmse,
        'zero_rmse': zero_rmse,
    }

    meta = {
        'symbol': symbol,
        'hours': hours,
        'bars': n_bars,
        'interval': interval,
        'features': feature_cols,
        'rows': int(len(dataset)),
        'train_rows': int(len(train)),
        'data_from': f'{dataset.index[0]:%Y-%m-%d %H:%M}',
        'data_to': f'{dataset.index[-1]:%Y-%m-%d %H:%M}',
        'trained_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
        'fwd_std': float(np.nanstd(dataset['__fwd'].to_numpy())),
        'metrics': metrics,
    }
    return {'clf': clf, 'reg': reg, 'meta': meta}


def save_symbol(symbol, hours, bundle):
    os.makedirs(MODEL_DIR, exist_ok=True)
    base = os.path.join(MODEL_DIR, f'{symbol}_{hours}h')
    joblib.dump(bundle, base + '.joblib')
    with open(base + '.json', 'w', encoding='utf-8') as handle:
        json.dump(bundle['meta'], handle, indent=2)
    return base + '.joblib'


def model_paths(symbol, hours):
    base = os.path.join(MODEL_DIR, f'{symbol}_{hours}h')
    return base + '.joblib', base + '.json'


_model_cache = {}


def load_bundle(symbol, hours):
    path, _meta_path = model_paths(symbol, hours)
    if not os.path.isfile(path):
        return None
    mtime = os.path.getmtime(path)
    key = (symbol, hours)
    cached = _model_cache.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    bundle = joblib.load(path)
    _model_cache[key] = (mtime, bundle)
    return bundle


def read_meta(symbol, hours):
    _path, meta_path = model_paths(symbol, hours)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def available_symbols(settings=None):
    if not os.path.isdir(MODEL_DIR):
        return []
    symbols = set()
    for name in os.listdir(MODEL_DIR):
        if name.endswith('.json'):
            meta = None
            try:
                with open(os.path.join(MODEL_DIR, name), 'r', encoding='utf-8') as handle:
                    meta = json.load(handle)
            except (OSError, ValueError):
                continue
            if meta and meta.get('symbol'):
                symbols.add(meta['symbol'])
    return sorted(symbols)


def available_horizons(symbol):
    horizons = []
    for hours in (8, 12, 24, 48, 72, 96, 168):
        if os.path.isfile(model_paths(symbol, hours)[0]):
            horizons.append(hours)
    return horizons


# ------------------------------------------------------------- prediction
def predict_latest(symbol, hours, settings=None):
    """Live forecast from the newest closed candle: probability, expected
    move, target price and target time."""
    settings = settings or load_settings()
    bundle = load_bundle(symbol, hours)
    if bundle is None:
        return {'ok': False, 'hours': hours,
                'error': f'no {hours}h model for {symbol} — run train-longterm.py'}
    meta = bundle['meta']
    interval = meta['interval']

    klines = _fetch_klines(symbol, interval, None, 1000)
    df = _klines_to_frame(klines)
    if len(df) < 900:
        return {'ok': False, 'hours': hours,
                'error': f'not enough live candles ({len(df)})'}

    features = build_features(df)
    row = features.iloc[[-1]].dropna()
    if row.empty:
        return {'ok': False, 'hours': hours,
                'error': 'live feature row is incomplete'}

    X = row[meta['features']]
    prob_up = float(bundle['clf'].predict_proba(X)[0, 1])
    expected_return = float(bundle['reg'].predict(X)[0])
    limit = 3 * float(meta.get('fwd_std', 0.05) or 0.05)
    expected_return = max(-limit, min(limit, expected_return))

    last_close = float(df['close'].iloc[-1])
    candle_close_time = df.index[-1] + pd.Timedelta(milliseconds=interval_ms(interval))
    target_time = candle_close_time + pd.Timedelta(hours=hours)
    target_price = last_close * (1 + expected_return)
    direction = 'UP' if prob_up >= 0.5 else 'DOWN'
    return {
        'ok': True,
        'hours': hours,
        'direction': direction,
        'prob_up': prob_up,
        'expected_return': expected_return,
        'price_now': last_close,
        'target_price': target_price,
        'last_candle_close': candle_close_time.strftime('%Y-%m-%d %H:%M'),
        'target_time': target_time.strftime('%Y-%m-%d %H:%M'),
        'confidence': abs(prob_up - 0.5) * 2,
        'metrics': meta['metrics'],
        'data_to': meta['data_to'],
        'trained_at': meta['trained_at'],
    }
