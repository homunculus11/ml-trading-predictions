# =====================================================================
#  DEMO TRADER  -  a paper account with $10 that follows the model
#                  through today's market, one 5-minute slot at a time
#
#  The rules of the game (terminal only, no real money anywhere):
#    - the account file demo_account.json starts at STARTING_BALANCE ($10)
#    - walk through every 5-minute candle of today (UTC), in order:
#        model says BUY  (up-chance >= BUY_PROB_THRESHOLD)
#            -> the FULL balance goes in at the close of the signal candle
#            -> everything is sold exactly 1 candle later (5 minutes)
#        model says SKIP -> no trade, move on to the next 5-minute slot
#    - every trade pays FEE_PCT_PER_SIDE on the way in and on the way out
#    - at the end the account is saved to demo_account.json with the
#      complete trade log, so the whole day can be inspected in a file
#
#  The model used here is a SECOND model (tag 'demo') with a 1-candle
#  horizon, trained by algorithm.train() on ALL available data - so it
#  always includes the latest few hours. It lives next to the main model
#  and never overwrites it.
#
#  Usage:   python demo-trader.py        or    python main.py --demo
# =====================================================================

import json
import os
from datetime import datetime, timezone

import pandas as pd

import algorithm as algo
from algorithm import BOLD, CYAN, GREEN, MAGENTA, RED, RESET, YELLOW
from prediction import format_price, quote_currency

# ---------------------------------------------------------------
#  TUNING - the rules of the demo account
# ---------------------------------------------------------------
STARTING_BALANCE = 10.0     # the demo account starts with 10 dollars
FEE_PCT_PER_SIDE = 0.1      # Binance spot fee per side (0.1% x2 per trade);
                            # set to 0 for a frictionless simulation
BUY_PROB_THRESHOLD = 0.55   # BUY only when the classifier gives the up-move
                            # at least this probability (confident calls only)
DEMO_TAG = 'demo'           # file tag of the second model used for trading
ACCOUNT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'demo_account.json')


def banner(text):
    print(f'{BOLD}{MAGENTA}' + f' {text} '.center(78, '=') + RESET)


def build_demo_model(cfg):
    """Loads the demo model, retraining it when it went stale
    (same RETRAIN_AFTER_MINUTES freshness rule as the main model)."""
    current, reason = algo.model_is_current(cfg, tag=DEMO_TAG)
    if current:
        print(f'{GREEN}Demo model already trained - {reason}. '
              f'Skipping training.{RESET}')
        return algo.load_model(cfg, tag=DEMO_TAG)
    print(f'{YELLOW}Demo model needs training: {reason}.{RESET}')
    return algo.train(cfg, horizon_candles_override=1, tag=DEMO_TAG)


def pick_sim_day(candles, today):
    """Today (UTC) when its candles are already on disk, otherwise the
    newest day that has data (e.g. an offline run right after midnight)."""
    dates = candles['Open_Time'].dt.date
    if (dates == today).any():
        return today, 'today (UTC, every 5-minute slot closed so far)'
    sim_day = dates.iloc[-1]
    return sim_day, (f'{sim_day} - the latest day on disk '
                     f'(no closed candle for today yet)')


def run_demo(cfg=None):
    """Walks the demo account through the day. Returns True on success."""
    cfg = cfg or algo.load_config()
    symbol = cfg['trade']
    quote = quote_currency(symbol)
    unit = f' {quote}' if quote else ''
    _symbol, interval_ms = algo.convert_interval(cfg['interval'])
    candle_minutes = int(interval_ms // 60_000)

    banner('DEMO - $10 PAPER ACCOUNT')
    print(f'{CYAN}Rules : BUY = up-chance >= {BUY_PROB_THRESHOLD:.0%} -> all-in, '
          f'exit after 1 candle ({candle_minutes} min) | fee '
          f'{FEE_PCT_PER_SIDE}% per side{RESET}')
    print(f'{CYAN}Loading every .csv (history + today) ...{RESET}')
    candles = algo.load_data(cfg)
    if len(candles) < algo.WARMUP + 2:
        print(f'{RED}ERROR: not enough candles on disk to compute features '
              f'({len(candles)} found, need {algo.WARMUP + 2}+).{RESET}')
        return False

    # --- the model that does the talking -------------------------------
    bundle = build_demo_model(cfg)
    horizon = bundle['horizon_candles']
    print(f'{CYAN}Demo model      : {os.path.basename(algo.model_paths(cfg, DEMO_TAG)[0])} '
          f'({horizon}-candle horizon = {bundle["horizon_minutes"]:.0f} min){RESET}')
    print(f'{CYAN}Trained at      : {bundle["trained_at"]} '
          f'(data until {bundle["data_end"]}){RESET}')
    metrics = bundle['metrics']
    print(f'{CYAN}Holdout accuracy: {metrics["classifier_accuracy"]:.1%} overall | '
          f'{(metrics["confident_accuracy"] or 0):.1%} on confident calls '
          f'({metrics["confident_share"]:.0%} of rows, coin flip '
          f'~{metrics["baseline_accuracy"]:.0%}){RESET}')

    # --- which day to walk through --------------------------------------
    today = datetime.now(timezone.utc).date()
    sim_day, day_note = pick_sim_day(candles, today)

    # --- every 5-minute slot of that day, exactly as the model saw it ---
    # A "slot" is one candle: the signal comes from the features of the
    # previous closed candle, the trade runs from its close to the close
    # of the slot candle (exactly the 1-candle target the model trains on).
    X, y, times = algo.make_dataset(candles, interval_ms, 1)
    if X.empty:
        print(f'{RED}ERROR: no usable feature rows - not enough clean '
              f'history on disk.{RESET}')
        return False
    target_times = times + pd.Timedelta(milliseconds=interval_ms)
    slot_mask = target_times.dt.date == sim_day
    if not slot_mask.any():
        print(f'{RED}ERROR: no tradeable slot found for {sim_day}.{RESET}')
        return False

    X_sim = X[slot_mask]
    gross_pct = y[slot_mask]                       # price move per slot, %
    signal_times = times[slot_mask]
    slot_times = target_times[slot_mask]

    close_price = candles.set_index('Open_Time')['Close']
    entry_prices = close_price.loc[signal_times].to_numpy()
    exit_prices = close_price.loc[slot_times].to_numpy()

    prob_up = bundle['classifier'].predict_proba(X_sim)[:, 1]
    pred_pct = bundle['regressor'].predict(X_sim)
    wants_buy = prob_up >= BUY_PROB_THRESHOLD

    # --- walk the day, slot by slot --------------------------------------
    fee = FEE_PCT_PER_SIDE / 100.0
    balance = STARTING_BALANCE
    trades = []
    skips = 0
    peak = balance
    max_drawdown = 0.0
    hours = {}                     # hour -> [slots, buys, pnl_pct_sum]

    for i in range(len(X_sim)):
        hour_key = slot_times.iloc[i].strftime('%H:00')
        stats_hour = hours.setdefault(hour_key, [0, 0, 0.0])
        stats_hour[0] += 1
        if not wants_buy[i]:
            skips += 1
            continue

        before = balance
        fee_buy = before * fee
        proceeds = (before - fee_buy) * (1 + gross_pct.iloc[i] / 100.0)
        fee_sell = proceeds * fee
        balance = proceeds - fee_sell
        fees_paid = fee_buy + fee_sell
        net_pct = (balance / before - 1) * 100
        win = balance > before
        stats_hour[1] += 1
        stats_hour[2] += net_pct
        trades.append({
            'slot_utc': str(slot_times.iloc[i]),
            'signal_time_utc': str(signal_times.iloc[i]),
            'prob_up_pct': round(float(prob_up[i]) * 100, 1),
            'predicted_pct': round(float(pred_pct[i]), 4),
            'entry_price': round(float(entry_prices[i]), 8),
            'exit_price': round(float(exit_prices[i]), 8),
            'gross_pct': round(float(gross_pct.iloc[i]), 4),
            'fees_usd': round(float(fees_paid), 4),
            'net_pct': round(float(net_pct), 4),
            'result': 'WIN' if win else 'LOSS',
            'balance_before_usd': round(float(before), 4),
            'balance_after_usd': round(float(balance), 4),
        })
        peak = max(peak, balance)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - balance) / peak)
        colour = GREEN if win else RED
        print(f'  {CYAN}[{slot_times.iloc[i]:%H:%M}]{RESET} {colour}BUY {RESET} '
              f'prob {prob_up[i]:>4.0%}  pred {pred_pct[i]:+.3f}%  '
              f'{format_price(entry_prices[i])} -> {format_price(exit_prices[i])}  '
              f'{colour}net {net_pct:+.2f}%{RESET}  '
              f'balance ${balance:,.2f}')

    # --- summary ----------------------------------------------------------
    buys = len(trades)
    wins = sum(1 for t in trades if t['result'] == 'WIN')
    losses = buys - wins
    fees_total = sum(t['fees_usd'] for t in trades)
    pnl_usd = balance - STARTING_BALANCE
    pnl_pct = (balance / STARTING_BALANCE - 1) * 100
    best = max((t['net_pct'] for t in trades), default=0.0)
    worst = min((t['net_pct'] for t in trades), default=0.0)
    buy_hold_pct = ((exit_prices[-1] / entry_prices[0] - 1) * 100
                    if buys or len(entry_prices) else 0.0)
    win_rate = wins / buys * 100 if buys else 0.0

    print()
    print(f'{CYAN}Simulated day   : {sim_day} ({day_note}){RESET}')
    print(f'{CYAN}Slots walked    : {len(X_sim)} '
          f'({slot_times.iloc[0]:%H:%M} -> {slot_times.iloc[-1]:%H:%M} UTC) '
          f'| buys: {buys} | skips: {skips}{RESET}')
    print(f'{MAGENTA}' + ' HOUR BY HOUR '.center(78, '-') + RESET)
    for hour_key in sorted(hours):
        slots, hour_buys, hour_pnl = hours[hour_key]
        colour = GREEN if hour_pnl >= 0 else RED
        print(f'  {hour_key}  slots {slots:>3} | buys {hour_buys:>3} | '
              f'pnl {colour}{hour_pnl:+.2f}%{RESET}')
    print(f'{MAGENTA}' + ' RESULT '.center(78, '-') + RESET)
    print(f'  Starting balance   : ${STARTING_BALANCE:,.2f}')
    print(f'  Final balance      : ${balance:,.2f}  '
          f'({pnl_usd:+,.2f} USD, {pnl_pct:+.2f}%)')
    print(f'  Wins / losses      : {wins} / {losses}  '
          f'({win_rate:.1f}% win rate)')
    print(f'  Fees paid          : ${fees_total:,.2f} '
          f'({FEE_PCT_PER_SIDE}% per side x {buys} trades x 2)')
    if buys:
        print(f'  Best / worst trade : {best:+.2f}% / {worst:+.2f}%')
    print(f'  Max drawdown       : {max_drawdown:.1%}')
    print(f'  Buy & hold instead : {buy_hold_pct:+.2f}% '
          f'(buying {symbol} once and doing nothing)')
    print(f'{GREEN}Account saved to   : {os.path.relpath(ACCOUNT_FILE, algo.BASE_DIR)}{RESET}')
    print(f'{YELLOW}NOTE: this demo model is trained on ALL data including '
          f'today, so today is NOT a fair forecast - treat it as a mechanics '
          f'demo of the buy/skip rules, not as expected profit.{RESET}')
    print(f'{YELLOW}This is a paper-trading experiment, not financial advice: '
          f'short-term crypto moves are close to random.{RESET}')
    print(f'{BOLD}{MAGENTA}' + '=' * 78 + RESET)

    # --- the account file --------------------------------------------------
    account = {
        'account_type': 'demo (paper trading, no real money)',
        'starting_balance_usd': STARTING_BALANCE,
        'balance_usd': round(float(balance), 4),
        'symbol': symbol,
        'simulated_day': f'{sim_day} (UTC)',
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
        'rules': {
            'buy_when': f'classifier up-probability >= {BUY_PROB_THRESHOLD:.0%}',
            'stake': 'full balance (all-in)',
            'exit': f'always after 1 candle ({candle_minutes} minutes)',
            'skip': 'no trade, wait for the next 5-minute slot',
            'fee_pct_per_side': FEE_PCT_PER_SIDE,
        },
        'model': {
            'file': os.path.basename(algo.model_paths(cfg, DEMO_TAG)[0]),
            'horizon': f'{horizon} candle ({bundle["horizon_minutes"]:.0f} min)',
            'trained_at': bundle['trained_at'],
            'data_end': bundle['data_end'],
            'holdout_classifier_accuracy': metrics['classifier_accuracy'],
            'holdout_confident_accuracy': metrics['confident_accuracy'],
            'holdout_baseline_accuracy': metrics['baseline_accuracy'],
        },
        'summary': {
            'slots_total': int(len(X_sim)),
            'slots_bought': int(buys),
            'slots_skipped': int(skips),
            'wins': int(wins),
            'losses': int(losses),
            'win_rate_pct': round(float(win_rate), 2),
            'fees_paid_usd': round(float(fees_total), 4),
            'pnl_usd': round(float(pnl_usd), 4),
            'pnl_pct': round(float(pnl_pct), 3),
            'best_trade_pct': round(float(best), 3),
            'worst_trade_pct': round(float(worst), 3),
            'max_drawdown_pct': round(float(max_drawdown * 100), 3),
            'buy_hold_pct': round(float(buy_hold_pct), 3),
        },
        'hourly': [
            {'hour_utc': hour_key, 'slots': hours[hour_key][0],
             'buys': hours[hour_key][1],
             'pnl_pct': round(float(hours[hour_key][2]), 3)}
            for hour_key in sorted(hours)
        ],
        'trades': trades,
    }
    with open(ACCOUNT_FILE, 'w', encoding='utf-8') as handle:
        json.dump(account, handle, indent=2)
    return True


if __name__ == '__main__':
    run_demo()
