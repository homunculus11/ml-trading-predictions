# =====================================================================
#  Binance klines dataset generator  (terminal only, no GUI)
#
#  Folder structure created by this script:
#      <script dir>/Data/BTCUSDT/5-minute/2026/January/01-01-2026.csv
#
#  Every .csv contains the klines (candles) of one single day.
# - Folders / subfolders: checked first, created only if missing.
# - .csv files: ALWAYS deleted and rebuilt (data is redone every run).
# - Every failed API call is redone automatically (do-while style).
# =====================================================================

import os
import glob
import time
import calendar
from datetime import datetime, timezone

import pandas as pd
import requests

# ---------------------------------------------------------------
#  CONFIGURATION  (read automatically from configurations.txt)
#  The settings file must sit in the same folder as this script.
# ---------------------------------------------------------------
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'configurations.txt')
REQUIRED_KEYS = ('trade', 'startDate', 'finishDate', 'interval')


def load_config(config_path):
    """Reads every user setting from configurations.txt.

    Accepted lines:  key = value          (spaces around '=' are fine)
                     key = value  # note  (inline comments are ignored)
    Blank lines and lines starting with # are skipped.
    Quoted values like 'BTCUSDT' or "BTCUSDT" are accepted too.
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as config_file:
            raw_lines = config_file.readlines()
    except FileNotFoundError:
        raise SystemExit(
            f"ERROR: configurations.txt was not found next to this script "
            f"(looked at: {config_path})."
        )

    values = {}
    for line_number, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.split('#', 1)[0].strip()      # drop comments
        if not line:
            continue
        if '=' not in line:
            raise SystemExit(
                f"ERROR: configurations.txt line {line_number} has no '=' "
                f"(expected 'key = value'): {raw_line.strip()!r}"
            )
        key, _, text = line.partition('=')
        key = key.strip()
        text = text.strip().strip('"').strip("'").strip()
        if not key:
            raise SystemExit(
                f"ERROR: configurations.txt line {line_number} has an empty "
                f"key: {raw_line.strip()!r}"
            )
        if key in values:
            print(f"WARNING: configurations.txt line {line_number} redefines "
                  f"'{key}' (last value wins)")
        values[key] = text

    missing = [key for key in REQUIRED_KEYS if key not in values or not values[key]]
    if missing:
        raise SystemExit(
            f"ERROR: configurations.txt is missing the required setting(s): "
            f"{', '.join(missing)}"
        )

    for key in values:
        if key not in REQUIRED_KEYS:
            print(f"WARNING: configurations.txt contains unknown setting "
                  f"'{key}' (allowed: {', '.join(REQUIRED_KEYS)})")

    return values


_config = load_config(CONFIG_FILE)
trade = _config['trade']
startDate = _config['startDate']
finishDate = _config['finishDate']
interval = _config['interval']

# ---------------------------------------------------------------
#  API / general constants
# ---------------------------------------------------------------
BINANCE_KLINES_URL = 'https://api.binance.com/api/v3/klines'
API_PAGE_LIMIT = 1000        # max klines Binance returns per single API call
API_DELAY = 0.1              # seconds between every API call (rate limits)
RETRY_DELAY = 1.0            # seconds before retrying a failed API call
REQUEST_TIMEOUT = 15         # seconds
DATE_FORMAT = '%d-%m-%Y'     # startDate / finishDate format

CSV_COLUMNS = [
    'Open_Time',
    'Open',
    'High',
    'Low',
    'Close',
    'Volume',
    'Close_Time',
    'Quote_Volume',
    'Trades',
    'Taker_Buy_Base',
    'Taker_Buy_Quote',
]

# ---------------------------------------------------------------
#  Terminal colours (ANSI) - every print statement is colour coded:
#    GREEN   = permanent success prints
#    YELLOW  = folder already exists / warnings
#    RED     = failed API calls
#    CYAN    = temporary progress prints
#    MAGENTA = headers and final summaries
# ---------------------------------------------------------------
os.system('')               # enables ANSI colour codes on Windows consoles
RESET = '\033[0m'
BOLD = '\033[1m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
MAGENTA = '\033[95m'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UNIT_MS = {'s': 1_000, 'm': 60_000, 'h': 3_600_000, 'd': 86_400_000}


# ---------------------------------------------------------------
#  Helper: rewrite the interval  (e.g. '5-minute' -> '5m')
# ---------------------------------------------------------------
def convert_interval(raw_interval):
    """
    Takes the first two characters of the raw interval as the number
    (never more than 2 digits) and the first character of the
    second/minute/hour/day substring as the unit symbol.

        '5-minute'  -> ('5m',  300000)
        '15-second' -> ('15s', 15000)
        '3-minute'  -> ('3m',  180000)
        '30-minute' -> ('30m', 1800000)
        '4-hour'    -> ('4h',  14400000)
        '1-day'     -> ('1d',  86400000)
    """
    digits = ''.join(ch for ch in raw_interval[:2] if ch.isdigit())
    unit_word = raw_interval.split('-', 1)[1] if '-' in raw_interval else raw_interval
    unit_letter = unit_word[0].lower() if unit_word else ''

    if not digits or unit_letter not in UNIT_MS:
        raise ValueError(
            f"Cannot convert interval '{raw_interval}'. "
            "Expected formats look like '1-second', '15-second', "
            "'5-minute', '30-minute', '2-hour', '4-hour', '1-day'."
        )

    number = int(digits)
    return f'{number}{unit_letter}', number * UNIT_MS[unit_letter]


# ---------------------------------------------------------------
#  Helpers: folder handling and timestamps
# ---------------------------------------------------------------
def ensure_dir(path):
    """Checks first whether the folder already exists, creates it if not,
    and prints the path either way (permanent print statement)."""
    if os.path.isdir(path):
        print(f"{YELLOW}[exists]   Folder already identified: {path}{RESET}")
    else:
        os.makedirs(path, exist_ok=True)
        print(f"{GREEN}[created]  Folder successfully created: {path}{RESET}")


def remove_old_csvs(month_dir):
    """All .csv files inside the month folder are always deleted
    (the information inside is redone), no checking needed here."""
    removed = 0
    for old_file in glob.glob(os.path.join(month_dir, '*.csv')):
        os.remove(old_file)
        removed += 1
    if removed:
        print(f"{CYAN}Removed {removed} old .csv file(s) "
              f"from {month_dir} so they can be rebuilt{RESET}")


def ms_to_string(ms):
    """Binance millisecond timestamp -> readable UTC datetime string."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


# ---------------------------------------------------------------
#  One .csv file = the data of one single day
# ---------------------------------------------------------------
def generate_day_csv(stats, month_dir, year, month, day,
                     interval_symbol, interval_ms, candles_per_file):
    filename = f'{day:02d}-{month:02d}-{year}.csv'
    filepath = os.path.join(month_dir, filename)

    day_start_ms = int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)
    last_open_ms = day_start_ms + (candles_per_file - 1) * interval_ms

    cursor = day_start_ms        # open time where the next request continues
    total_rows = 0               # operations in work for this .csv file
    header_written = False

    while cursor <= last_open_ms:
        remaining = ((last_open_ms - cursor) // interval_ms) + 1
        params = {
            'symbol': trade,
            'interval': interval_symbol,
            'startTime': cursor,
            'endTime': last_open_ms,
            'limit': min(API_PAGE_LIMIT, remaining),
        }

        # --- do-while style: the API call is redone until it succeeds ---
        while True:
            try:
                response = requests.get(BINANCE_KLINES_URL,
                                        params=params, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                klines = response.json()
                if not isinstance(klines, list):
                    raise ValueError(f'Unexpected API response: {klines}')
                break
            except (requests.exceptions.RequestException, ValueError) as error:
                stats['failed'] += 1
                print(f"{RED}Failed API call for {filename} "
                      f"(operations in work {total_rows}/{candles_per_file}) "
                      f": {error} -> retrying{RESET}")
                time.sleep(RETRY_DELAY)

        if not klines:          # Binance returned nothing -> stop this day safely
            break

        stats['success'] += len(klines)
        total_rows += len(klines)
        print(f"{CYAN}Successful API call for {filename} "
              f"(operations in work {total_rows}/{candles_per_file}){RESET}")

        # --- build the pandas DataFrame with the requested columns ---
        parsed_rows = []
        for k in klines:
            parsed_rows.append([
                ms_to_string(k[0]),     # Open_Time
                float(k[1]),            # Open
                float(k[2]),            # High
                float(k[3]),            # Low
                float(k[4]),            # Close
                float(k[5]),            # Volume
                ms_to_string(k[6]),     # Close_Time
                float(k[7]),            # Quote_Volume
                int(k[8]),              # Trades
                float(k[9]),            # Taker_Buy_Base
                float(k[10]),           # Taker_Buy_Quote
            ])
        day_frame = pd.DataFrame(parsed_rows, columns=CSV_COLUMNS)

        # --- append the text to the .csv file and print what was appended ---
        appended_text = day_frame.to_csv(index=False, header=not header_written)
        with open(filepath, 'a', encoding='utf-8', newline='') as csv_file:
            csv_file.write(appended_text)
        header_written = True

        # continue right after the last candle received in this batch
        cursor = int(klines[-1][0]) + interval_ms

        time.sleep(API_DELAY)   # respect the Binance rate limits between calls

    # --- permanent print statement: the .csv finished being completed ---
    if total_rows == candles_per_file:
        print(f"{GREEN}CSV finished with data: {filepath} "
              f"({total_rows} entries){RESET}")
    else:
        print(f"{YELLOW}WARNING: {filepath} finished with {total_rows}/{candles_per_file} "
              f"entries (incomplete or missing source data){RESET}")


# ---------------------------------------------------------------
#  Main
# ---------------------------------------------------------------
def main():
    start_dt = datetime.strptime(startDate, DATE_FORMAT)
    finish_dt = datetime.strptime(finishDate, DATE_FORMAT)
    if start_dt > finish_dt:
        raise ValueError('startDate must be before finishDate.')

    interval_symbol, interval_ms = convert_interval(interval)
    candles_per_file = 86_400_000 // interval_ms     # e.g. 5m -> 288 operations
    total_files = (finish_dt - start_dt).days + 1    # e.g. 302 .csv files
    total_expected_ops = total_files * candles_per_file

    # --- temporary print statements: precalculated values for the user ---
    banner = f'{BOLD}{MAGENTA}' + '=' * 78 + RESET
    print(banner)
    print(f'{BOLD}{MAGENTA}' + f' DATASET GENERATOR '.center(78, '=') + RESET)
    print(f'{CYAN}Trade configured     : {trade}')
    print(f'Date range           : {startDate} -> {finishDate}')
    print(f'Interval configured  : {interval}')
    print(f'Interval for the API : {interval_symbol}')
    print(f'.csv files to create : {total_files} (precalculated)')
    print(f'Operations per .csv  : {candles_per_file} (precalculated)')
    print(f'Expected total work  : {total_expected_ops:,} operations{RESET}')
    print(banner)

    stats = {'success': 0, 'failed': 0}

    month_cursor = datetime(start_dt.year, start_dt.month, 1)
    while True:
        year, month = month_cursor.year, month_cursor.month

        # --- folder layers: check first, create only if missing ---
        data_dir = os.path.join(BASE_DIR, 'Data')
        trade_dir = os.path.join(data_dir, trade)
        interval_dir = os.path.join(trade_dir, interval)
        year_dir = os.path.join(interval_dir, str(year))
        month_dir = os.path.join(year_dir, month_cursor.strftime('%B'))

        ensure_dir(data_dir)
        ensure_dir(trade_dir)
        ensure_dir(interval_dir)
        ensure_dir(year_dir)
        ensure_dir(month_dir)
        remove_old_csvs(month_dir)

        # --- which days of this month are inside the configured range ---
        month_last_day = calendar.monthrange(year, month)[1]
        first_day = start_dt.day if (year, month) == (start_dt.year, start_dt.month) else 1
        last_day = finish_dt.day if (year, month) == (finish_dt.year, finish_dt.month) else month_last_day

        for day in range(first_day, last_day + 1):
            generate_day_csv(stats, month_dir, year, month, day,
                             interval_symbol, interval_ms, candles_per_file)

        if (year, month) == (finish_dt.year, finish_dt.month):
            break
        if month == 12:
            month_cursor = datetime(year + 1, 1, 1)
        else:
            month_cursor = datetime(year, month + 1, 1)

    # --- permanent print statements: final totals (one number each) ---
    completed_text = f'Dataset for {trade} | {interval} | {startDate} -> {finishDate} completed'
    print(banner)
    print(f'{BOLD}{MAGENTA}' + completed_text.center(78) + RESET)
    print(f'{GREEN}Total successful API calls & CSV entries : {stats["success"]:,}{RESET}')
    print(f'{RED}Total failed API calls & CSV entries     : {stats["failed"]:,}{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)


if __name__ == '__main__':
    main()
