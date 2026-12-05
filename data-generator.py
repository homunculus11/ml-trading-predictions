# =====================================================================
#  Binance klines dataset generator  (terminal only, no GUI)
#
#  Folder structure created by this script:
#      <script dir>/Data/BTCUSDT/5-minute/2026/1-January/01-01-2026.csv
#
#  Every .csv contains the klines (candles) of one single day.
# - Folders / subfolders: checked first, created only if missing.
# - .csv files: downloaded when missing; an INCOMPLETE recent file (today's
#   growing file, or a recent failed download) is rewritten on the next run,
#   so the dataset always reaches the last closed candle. Old incomplete
#   files are kept and reported instead (the day may genuinely be shorter).
# - A month folder is skipped whole when every expected .csv is complete.
# - Only CLOSED candles are saved: the candle that is still open right now
#   has a provisional High/Low/Close and must never be frozen into a .csv.
# - A future finishDate is allowed and simply capped at today (UTC).
# - Every failed API call is retried a few times, then the run stops with
#   a clear message (already finished days are kept for the next run).
# - Terminal output has two kinds of messages:
#     PERMANENT (banner, warnings, final summary) stay on screen.
#     TEMPORARY (folders, api calls, finished csvs, retries) overwrite
#     each other on one single line, so only one is visible at a time.
# - Every temporary day message carries a progress prefix with the
#   capitalised format  [Day N/M | Entries: X]  (user-chosen styling).
# =====================================================================

import os
import sys
import time
import shutil
import calendar
from datetime import datetime, timedelta, timezone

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
MAX_API_ATTEMPTS = 6         # give up on a failing API call after this many tries
REQUEST_TIMEOUT = 15         # seconds
DATE_FORMAT = '%d-%m-%Y'     # startDate / finishDate format
REPAIR_WINDOW_DAYS = 2       # incomplete daily .csv files younger than this are
                             # rewritten; today's file is refreshed every run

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
#    GREEN   = success prints
#    YELLOW  = already-exists messages (folders, .csvs) / warnings
#    RED     = failed API calls
#    CYAN    = temporary progress prints
#    MAGENTA = headers and final summaries
#
#  Print behaviour:
#    PERMANENT messages (banner, warnings, final summary) stay on screen.
#    TEMPORARY messages (folders, api calls, finished csvs, retries)
#    overwrite each other on ONE line, so only the latest one is visible.
# ---------------------------------------------------------------
os.system('')               # enables ANSI colour codes on Windows consoles
RESET = '\033[0m'
BOLD = '\033[1m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
MAGENTA = '\033[95m'

CLEAR_LINE = '\033[2K'      # erases the whole current line (temporary messages)
TERMINAL_WIDTH = shutil.get_terminal_size((80, 20)).columns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UNIT_MS = {'s': 1_000, 'm': 60_000, 'h': 3_600_000, 'd': 86_400_000}

# Fixed English month names - strftime('%B') follows the system locale and
# would create different folder names on non-English computers.
MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
               'August', 'September', 'October', 'November', 'December']


# ---------------------------------------------------------------
#  Terminal print helpers (temporary vs permanent messages)
# ---------------------------------------------------------------
def print_temp(text, colour=CYAN):
    """Prints a temporary message that REPLACES the previous temporary
    message on the same line, so only one is visible at any time."""
    visible = text[:TERMINAL_WIDTH - 1]     # never wrap -> no line ghosts
    sys.stdout.write('\r' + CLEAR_LINE + colour + visible + RESET)
    sys.stdout.flush()


def end_temp_line():
    """Erases the current temporary message (called before permanent prints)."""
    sys.stdout.write('\r' + CLEAR_LINE)
    sys.stdout.flush()


def print_perm(text, colour=''):
    """Erases the temporary message, then prints a PERMANENT message
    that stays on screen."""
    end_temp_line()
    print(colour + text + RESET if colour else text)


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
    """Checks first whether the folder already exists, creates it if not.
    The result is shown as a TEMPORARY message (one line at a time)."""
    shown = os.path.relpath(path, BASE_DIR)
    if os.path.isdir(path):
        print_temp(f'[exists]   Folder already identified: {shown}', YELLOW)
    else:
        os.makedirs(path, exist_ok=True)
        print_temp(f'[created]  Folder successfully created: {shown}', GREEN)


def ms_to_string(ms):
    """Binance millisecond timestamp -> readable UTC datetime string."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def month_dir_name(month):
    """'11-November' style folder name, independent of the system locale."""
    return f'{month}-{MONTH_NAMES[month - 1]}'


def file_row_count(path):
    """Number of candle rows inside a .csv (newline count minus header).
    Reads the raw bytes, so it is fast even for big 1-second files."""
    try:
        with open(path, 'rb') as csv_file:
            return max(0, csv_file.read().count(b'\n') - 1)
    except OSError:
        return -1


# ---------------------------------------------------------------
#  One .csv file = the data of one single day
# ---------------------------------------------------------------
def generate_day_csv(stats, total_files, month_dir, year, month, day,
                     interval_symbol, interval_ms, candles_per_file):
    filename = f'{day:02d}-{month:02d}-{year}.csv'
    filepath = os.path.join(month_dir, filename)

    # prefix shown on every temporary message of this day
    # (formatting note: 'Day' and 'Entries' are deliberately capitalised)
    progress = (f"[Day {stats['files_done'] + 1}/{total_files} | "
                f"Entries: {stats['success']:,}] ")

    # --- skip / refresh rule ---------------------------------------------
    #   complete file          -> never touched again
    #   incomplete OLD file    -> kept, but reported (the day may genuinely
    #                             be shorter - e.g. a brand new listing)
    #   incomplete RECENT file -> rewritten (today's file grows all day, so
    #                             it is refreshed on every single run)
    day_date = datetime(year, month, day).date()
    repair_limit = (datetime.now(timezone.utc).date()
                    - timedelta(days=REPAIR_WINDOW_DAYS))
    if os.path.isfile(filepath):
        rows_on_disk = file_row_count(filepath)
        if rows_on_disk >= candles_per_file:
            print_temp(progress + f"[skipped] {filename} already exists - left as it is",
                       YELLOW)
            stats['skipped'] += 1
            stats['files_done'] += 1
            return
        if day_date < repair_limit:
            print_temp(progress + f"[kept]     {filename} is incomplete "
                                  f"({rows_on_disk}/{candles_per_file}) but too "
                                  f"old to refresh automatically", YELLOW)
            stats['partial_files'].append(filepath)
            stats['skipped'] += 1
            stats['files_done'] += 1
            return
        print_temp(progress + f"[refresh]  {filename} incomplete "
                              f"({rows_on_disk}/{candles_per_file}) - rewriting",
                   CYAN)
        os.remove(filepath)
        stats['refreshed'] += 1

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

        # --- do-while style: the API call is retried up to MAX_API_ATTEMPTS,
        #     then the whole run stops instead of looping forever ---
        for attempt in range(1, MAX_API_ATTEMPTS + 1):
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
                if attempt >= MAX_API_ATTEMPTS:
                    raise SystemExit(
                        f'ERROR: Binance API unreachable - {error}\n'
                        f'Gave up after {MAX_API_ATTEMPTS} attempts on {filename}. '
                        f'Check the internet connection and run the script again '
                        f'(already finished days are kept).')
                print_temp(progress + f"Failed API call for {filename} "
                                      f"(operations in work {total_rows}/{candles_per_file}) "
                                      f"attempt {attempt}/{MAX_API_ATTEMPTS} -> retrying",
                           RED)
                time.sleep(RETRY_DELAY)

        if not klines:          # Binance returned nothing -> stop this day safely
            break

        # --- keep CLOSED candles only: the candle that is still open right
        #     now has a provisional High/Low/Close and must never be frozen
        #     into the dataset (same rule as prediction.py) ---
        now_ms = int(time.time() * 1000)
        klines = [k for k in klines if int(k[6]) < now_ms]
        if not klines:
            break

        stats['success'] += len(klines)
        total_rows += len(klines)
        print_temp(progress + f"Successful API call for {filename} "
                              f"(operations in work {total_rows}/{candles_per_file})",
                   CYAN)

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

    # --- temporary print statement: the .csv finished being completed ---
    if total_rows == candles_per_file:
        print_temp(progress + f"CSV finished with data: {filename} "
                              f"({total_rows} entries)", GREEN)
    elif day_date == datetime.now(timezone.utc).date():
        # today's file can never be complete before midnight - normal,
        # so this is a calm temporary line and not a scary warning
        print_temp(progress + f"CSV updated for today: {filename} "
                              f"({total_rows} entries so far, grows during the day)",
                   CYAN)
        stats['today_files'] += 1
    else:
        # permanent: a partial file is a data-quality warning the user
        # must not miss, so it stays on screen and goes to the summary
        stats['partial_files'].append(filepath)
        print_perm(f"WARNING: {filepath} finished with {total_rows}/{candles_per_file} "
                   f"entries (incomplete or missing source data)", YELLOW)

    stats['files_done'] += 1


# ---------------------------------------------------------------
#  Main
# ---------------------------------------------------------------
def main():
    start_dt = datetime.strptime(startDate, DATE_FORMAT)
    finish_dt = datetime.strptime(finishDate, DATE_FORMAT)
    if start_dt > finish_dt:
        raise ValueError('startDate must be before finishDate.')

    # --- never ask Binance about days that have not happened yet: a future
    #     finishDate is allowed and simply capped at today (UTC) ---
    today_utc = datetime.now(timezone.utc).date()
    if finish_dt.date() > today_utc:
        print(f'{YELLOW}finishDate is in the future - capped at today '
              f'({today_utc:%d-%m-%Y}).{RESET}')
        finish_dt = datetime(today_utc.year, today_utc.month, today_utc.day)
    if start_dt.date() > today_utc:
        raise SystemExit('ERROR: startDate is in the future - nothing to download yet.')

    interval_symbol, interval_ms = convert_interval(interval)
    candles_per_file = 86_400_000 // interval_ms     # e.g. 5m -> 288 operations
    total_files = (finish_dt - start_dt).days + 1    # e.g. 302 .csv files
    total_expected_ops = total_files * candles_per_file

    # --- permanent print statements: precalculated values for the user ---
    banner = f'{BOLD}{MAGENTA}' + '=' * 78 + RESET
    print(f'{BOLD}{MAGENTA}' + f' DATASET GENERATOR '.center(78, '=') + RESET)
    print(f'{CYAN}Trade configured     : {trade}')
    print(f'Date range           : {startDate} -> {finishDate}')
    print(f'Interval configured  : {interval}')
    print(f'Interval for the API : {interval_symbol}')
    print(f'.csv files expected  : {total_files} (precalculated)')
    print(f'Operations per .csv  : {candles_per_file} (precalculated)')
    print(f'Expected total work  : {total_expected_ops:,} operations{RESET}')
    print(banner)

    stats = {'success': 0, 'failed': 0, 'files_done': 0, 'skipped': 0,
             'refreshed': 0, 'today_files': 0, 'partial_files': []}

    month_cursor = datetime(start_dt.year, start_dt.month, 1)
    while True:
        year, month = month_cursor.year, month_cursor.month

        # --- folder layers: check first, create only if missing ---
        data_dir = os.path.join(BASE_DIR, 'Data')
        trade_dir = os.path.join(data_dir, trade)
        interval_dir = os.path.join(trade_dir, interval)
        year_dir = os.path.join(interval_dir, str(year))
        month_dir = os.path.join(year_dir, month_dir_name(month_cursor.month))

        ensure_dir(data_dir)
        ensure_dir(trade_dir)
        ensure_dir(interval_dir)
        ensure_dir(year_dir)
        ensure_dir(month_dir)

        # --- which days of this month are inside the configured range ---
        month_last_day = calendar.monthrange(year, month)[1]
        first_day = start_dt.day if (year, month) == (start_dt.year, start_dt.month) else 1
        last_day = finish_dt.day if (year, month) == (finish_dt.year, finish_dt.month) else month_last_day

        # --- month check: a month whose every day is long gone (outside the
        #     repair window) is skipped when the files merely exist; a recent
        #     month is skipped only when every file is also COMPLETE, so
        #     today's file keeps being refreshed as the day goes on ---
        expected_names = [f'{day:02d}-{month:02d}-{year}.csv'
                          for day in range(first_day, last_day + 1)]
        month_end_date = datetime(year, month, month_last_day).date()
        repair_limit = today_utc - timedelta(days=REPAIR_WINDOW_DAYS)
        if all(os.path.isfile(os.path.join(month_dir, name))
               for name in expected_names):
            old_month = month_end_date < repair_limit
            if old_month or all(file_row_count(os.path.join(month_dir, name))
                                >= candles_per_file
                                for name in expected_names):
                stats['skipped'] += len(expected_names)
                stats['files_done'] += len(expected_names)
                print_temp(f'[skipped]  Month already complete, all {len(expected_names)} '
                           f'.csv exist: {os.path.relpath(month_dir, BASE_DIR)}', YELLOW)
            else:
                for day in range(first_day, last_day + 1):
                    generate_day_csv(stats, total_files, month_dir, year, month, day,
                                     interval_symbol, interval_ms, candles_per_file)
        else:
            for day in range(first_day, last_day + 1):
                generate_day_csv(stats, total_files, month_dir, year, month, day,
                                 interval_symbol, interval_ms, candles_per_file)

        if (year, month) == (finish_dt.year, finish_dt.month):
            break
        if month == 12:
            month_cursor = datetime(year + 1, 1, 1)
        else:
            month_cursor = datetime(year, month + 1, 1)

    # --- permanent print statements: final totals (one number each) ---
    end_temp_line()     # erase the last temporary message before the summary
    completed_text = f'Dataset for {trade} | {interval} | {startDate} -> {finishDate} completed'
    print(f'{BOLD}{MAGENTA}' + completed_text.center(78) + RESET)
    print(f'{GREEN}Total successful API calls & CSV entries : {stats["success"]:,}{RESET}')
    print(f'{RED}Total failed API calls & CSV entries     : {stats["failed"]:,}{RESET}')
    if stats['skipped']:
        print(f'{YELLOW}.csv files skipped (already complete)    : '
              f'{stats["skipped"]:,}{RESET}')
    if stats['refreshed']:
        print(f'{GREEN}.csv files refreshed (were incomplete)   : '
              f'{stats["refreshed"]:,}{RESET}')
    if stats['today_files']:
        print(f'{CYAN}Today\u2019s .csv updated with the candles closed so far{RESET}')
    if stats['partial_files']:
        print(f'{YELLOW}Incomplete .csv files                    : '
              f'{len(stats["partial_files"]):,}{RESET}')
        for partial_path in stats['partial_files'][:10]:
            print(f'{YELLOW}   - {partial_path}{RESET}')
        if len(stats['partial_files']) > 10:
            print(f'{YELLOW}   - ... and {len(stats["partial_files"]) - 10} more{RESET}')
    else:
        if stats['skipped']:
            print(f'{GREEN}All {total_files} .csv files are present '
                  f'({total_files - stats["skipped"]:,} generated, '
                  f'{stats["skipped"]:,} skipped){RESET}')
        else:
            print(f'{GREEN}All {total_files} .csv files completed with full data{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)


if __name__ == '__main__':
    main()