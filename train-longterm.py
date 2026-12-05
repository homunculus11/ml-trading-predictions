# =====================================================================
#  TRAIN-LONGTERM  -  builds the 8h / 1-day forecasting models
#
#  Run:  python train-longterm.py
#
#  What it does
#    1. downloads (or tops up) years of hourly Binance candles for every
#       symbol in configurations.txt  (longTermTrades)
#    2. builds the feature set and trains two models per horizon:
#         - direction classifier   (P(close higher H hours later))
#         - expected-return regressor (target price)
#    3. evaluates them chronologically on a holdout tail (no look-ahead)
#       and saves the models to Models_LongTerm/
#
#  Everything is configured in configurations.txt; nothing here needs
#  editing to change symbols, horizons, history length or thresholds.
# =====================================================================

import sys

import longterm as lt


def main():
    settings = lt.load_settings()
    print('=' * 78)
    print('  LONG-TERM MODEL TRAINER')
    print(f'  symbols   : {", ".join(settings["trades"])}')
    print(f'  interval  : {settings["interval"]}')
    print(f'  horizons  : {", ".join(f"{h}h" for h in settings["horizons"])}')
    print(f'  history   : {settings["history_days"]} days')
    print(f'  threshold : {settings["threshold"]:.2f}   '
          f'test share: {settings["test_size"]:.0%}')
    print('=' * 78)

    failures = 0
    for symbol in settings['trades']:
        for hours in settings['horizons']:
            try:
                bundle = lt.train_symbol(symbol, hours, settings)
                path = lt.save_symbol(symbol, hours, bundle)
                m = bundle['meta']['metrics']
                print(f'  -> saved {path}')
                print(f'     accuracy {m["accuracy"]:.2%}  '
                      f'baseline {m["baseline"]:.2%}  '
                      f'edge {m["edge"]:+.2%}  AUC {m["auc"]:.3f}  '
                      f'cal.err {m["calibration_error"]:.3f}')
                for side in ('long', 'short'):
                    sig = m['signals'][side]
                    if sig.get('trades'):
                        print(f'     {side:5s} signal: {sig["trades"]} trades, '
                              f'hit {sig["hit_rate"]:.1%}, '
                              f'avg {sig["avg_return"]:+.2%}')
                    else:
                        print(f'     {side:5s} signal: none at this threshold')
            except Exception as error:              # noqa: BLE001
                failures += 1
                print(f'  !! {symbol} {hours}h failed: {error}')

    print('\nDone.' + ('' if not failures else f'  ({failures} failure(s))'))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
