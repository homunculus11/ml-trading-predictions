# =====================================================================
#  PREDICTION  -  live test of the trained algorithm (terminal only)
#
#  What it does, every time it runs:
#    1. Calls the Binance API for the most recent candles
#    2. Drops the candle that is still open (it is not finished yet)
#    3. Asks the trained model for a forecast
#    4. Prints the price RIGHT NOW, then UP or DOWN and by how much
#
#  It can be run alone (python prediction.py) or from main.py.
# =====================================================================

import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

import algorithm as algo
from algorithm import (BOLD, CYAN, GREEN, MAGENTA, RED, RESET, YELLOW,
                       CSV_COLUMNS)

BINANCE_URL = 'https://api.binance.com/api/v3'
CANDLES_TO_FETCH = 300       # more than WARMUP, so every feature can be computed
REQUEST_TIMEOUT = 15
MAX_ATTEMPTS = 3
RETRY_DELAY = 1.0

QUOTE_SUFFIXES = ('USDT', 'USDC', 'BUSD', 'FDUSD', 'TUSD', 'EUR', 'TRY',
                  'GBP', 'BTC', 'ETH', 'BNB')


# ---------------------------------------------------------------
#  Small helpers
# ---------------------------------------------------------------
def quote_currency(symbol):
    for suffix in QUOTE_SUFFIXES:
        if symbol.endswith(suffix) and len(symbol) > len(suffix):
            return suffix
    return ''


def format_price(value):
    """More decimals for cheap coins, fewer for expensive ones."""
    decimals = 2 if abs(value) >= 100 else 4 if abs(value) >= 1 else 6
    return f'{value:,.{decimals}f}'


def api_get(path, params=None):
    """GET with a few automatic retries. Raises RuntimeError if all fail."""
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(BINANCE_URL + path, params=params,
                                    timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.RequestException, ValueError) as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                print(f'{RED}API call failed ({error}) - attempt {attempt}/'
                      f'{MAX_ATTEMPTS}, retrying ...{RESET}')
                time.sleep(RETRY_DELAY)
    raise RuntimeError(f'Binance API unreachable: {last_error}')


def fetch_closed_candles(symbol, interval_symbol):
    """The latest FINISHED candles as a DataFrame in the CSV column layout."""
    klines = api_get('/klines', {'symbol': symbol, 'interval': interval_symbol,
                                 'limit': CANDLES_TO_FETCH})
    if not isinstance(klines, list) or not klines:
        raise RuntimeError(f'Unexpected klines answer: {klines}')

    try:
        now_ms = int(api_get('/time')['serverTime'])
    except (RuntimeError, KeyError, TypeError, ValueError):
        now_ms = int(time.time() * 1000)

    closed = [k for k in klines if int(k[6]) < now_ms]     # drop the open candle
    if len(closed) < 2:
        raise RuntimeError('Binance returned almost no CLOSED candles - '
                           f'got {len(closed)}. Check the symbol/interval settings.')
    rows = []
    for k in closed:
        rows.append([
            pd.to_datetime(int(k[0]), unit='ms'),   # Open_Time (UTC)
            float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
            pd.to_datetime(int(k[6]), unit='ms'),   # Close_Time (UTC)
            float(k[7]), int(k[8]), float(k[9]), float(k[10]),
        ])
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def fetch_price_now(symbol):
    return float(api_get('/ticker/price', {'symbol': symbol})['price'])


# ---------------------------------------------------------------
#  The display
# ---------------------------------------------------------------
def run_prediction(cfg=None):
    """Returns True when a prediction was shown, False otherwise."""
    cfg = cfg or algo.load_config()
    bundle = algo.load_model(cfg)
    symbol = cfg['trade']
    quote = quote_currency(symbol)
    unit = f' {quote}' if quote else ''
    interval_ms = bundle['interval_ms']
    horizon = bundle['horizon_candles']
    horizon_minutes = horizon * interval_ms / 60_000

    print(f'{BOLD}{MAGENTA}' + ' LIVE PREDICTION '.center(78, '=') + RESET)
    print(f'{CYAN}Asking Binance for the latest {symbol} data ...{RESET}')
    try:
        candles = fetch_closed_candles(symbol, bundle['interval_symbol'])
        price_now = fetch_price_now(symbol)
        forecast = algo.predict_from_candles(bundle, candles)
    except (RuntimeError, ValueError) as error:
        print(f'{RED}ERROR - prediction not possible: {error}{RESET}')
        print(f'{YELLOW}Tip: check your internet connection. Binance is also '
              f'blocked in a few countries (it answers HTTP 451 there).{RESET}')
        return False

    pct_move = forecast['pct_move']
    prob_up = forecast['prob_up']
    going_up = pct_move >= 0
    colour = GREEN if going_up else RED
    arrow = 'UP' if going_up else 'DOWN'
    target_price = price_now * (1 + pct_move / 100)
    price_change = target_price - price_now

    last_close = candles['Close_Time'].iloc[-1]
    target_time = last_close + timedelta(seconds=1, minutes=horizon_minutes)
    minutes_left = (target_time.to_pydatetime().replace(tzinfo=timezone.utc)
                    - datetime.now(timezone.utc)).total_seconds() / 60

    print()
    print(f'{BOLD}{CYAN}  Price right now ({symbol}) : {format_price(price_now)}{unit}{RESET}')
    print(f'{CYAN}  Last closed candle ended at : {last_close:%Y-%m-%d %H:%M:%S} UTC{RESET}')
    print()
    print(f'{BOLD}{colour}  PREDICTION : {arrow} by {abs(pct_move):.3f}% '
          f'({price_change:+,.{2 if price_now >= 100 else 6}f}{unit}){RESET}')
    print(f'{colour}  Expected price : {format_price(target_price)}{unit} '
          f'around {target_time:%H:%M} UTC '
          f'(horizon: {horizon_minutes:.0f} min from the last closed candle'
          f'{f", ~{minutes_left:.0f} min from now" if minutes_left > 0 else ""}){RESET}')
    print(f'{colour}  Chance of UP / DOWN : {prob_up:.0%} / {1 - prob_up:.0%}{RESET}')
    if going_up != (prob_up >= 0.5):
        print(f'{YELLOW}  Mixed signals: the two models disagree, so this call '
              f'has LOW conviction.{RESET}')

    metrics = bundle['metrics']
    print()
    print(f'{CYAN}  Model trained at   : {bundle["trained_at"]} '
          f'(data until {bundle["data_end"]}){RESET}')
    print(f'{CYAN}  Accuracy on unseen data : {metrics["classifier_accuracy"]:.1%} '
          f'(a coin flip would be ~{metrics["baseline_accuracy"]:.0%}){RESET}')
    print(f'{YELLOW}  This is an experiment, not financial advice: short-term '
          f'crypto moves are close to random.{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)
    return True


if __name__ == '__main__':
    run_prediction()
