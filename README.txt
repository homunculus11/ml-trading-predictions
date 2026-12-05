CRYPTO PREDICTOR - quick start
==============================

1. Install Python 3.9+ and the libraries (once):
       pip install -r requirements.txt

2. (Optional) edit configurations.txt - trade, dates, interval.
   TIP: finishDate can be a FUTURE date (e.g. 31-12-2026). Every script
   caps it at today (UTC) automatically, so the dataset keeps growing and
   the model always trains on the latest few hours as well.

3. Run everything:
       python main.py

   First run : downloads the data, trains the model, shows a prediction.
   Next runs : STEP 1 refreshes today's .csv only when a new candle has
               closed, STEP 2 retrains only when the model is more than
               RETRAIN_AFTER_MINUTES (15 min) behind the newest candle,
               then the live prediction runs.

4. Paper-trade the model with $10:
       python main.py --demo
       (or directly: python demo-trader.py)

   The demo creates a paper account with $10 (demo_account.json) and
   walks it through every 5-minute candle of today (UTC):
       model says BUY  (up-chance >= 55%) -> ALL-IN, exit after 5 minutes
       model says SKIP                   -> no trade, next 5-minute slot
   Every trade pays the real Binance spot fee (0.1% per side). At the end
   you get the full trade log in the console AND in demo_account.json:
   every buy, every skip, hour-by-hour PnL, win rate, fees, max drawdown
   and a buy & hold comparison. Re-running it overwrites the account file
   with a fresh simulation of the day.

Options:
   python main.py --retrain      force training again
   python main.py --download     run the data generator anyway
   python main.py --no-predict   only prepare data + model
   python main.py --demo         $10 demo simulation instead of prediction

Files:
   data-generator.py  downloads the candles from Binance into Data/
   data-deleter.py    interactive cleaner for the Data folder
   algorithm.py       the full training algorithm (tuning block at the top)
   prediction.py      live Binance call + UP/DOWN forecast
   demo-trader.py     the $10 paper account (tuning block at the top)
   main.py            runs the steps above, skipping what is already done
   demo_account.json  created by the demo: the $10 account + trade log
   Model/             created automatically (saved models + metadata)

WHAT WAS REWORKED (compared to the first version)
-------------------------------------------------
1. Fresh data for every prediction. finishDate may now be in the future;
   it is capped at today (UTC), today's .csv is refreshed whenever a new
   candle has closed, and the model retrains itself whenever the newest
   candle is more than RETRAIN_AFTER_MINUTES (algorithm.py, default 15)
   minutes newer than the data it was trained on. Predictions therefore
   always rest on a model that has seen the latest few hours.
2. Today's candle is never frozen mid-air. The generator now saves CLOSED
   candles only - the still-open candle has a provisional High/Low/Close
   and used to be written into the .csv with values it never kept.
3. Incomplete files repair themselves. A .csv whose candle count is below
   the expected number and younger than REPAIR_WINDOW_DAYS (2 days) is
   rewritten on the next run; older incomplete files are kept and listed
   (the day may genuinely be shorter).
4. No more infinite retry loop. A failing Binance API call is retried
   MAX_API_ATTEMPTS (6) times, then the run stops with a clear message;
   already-finished days are kept for the next attempt.
5. Locale-proof folder names. Month folders no longer rely on strftime
   ('%B'), which produces localized names on non-English systems.
6. A second model for the demo. demo-trader.py trains its own 1-candle
   (5-minute) horizon model tagged 'demo' - the 60-minute main model
   would be the wrong tool for 5-minute trades. It lives next to the
   main model and never overwrites it.
7. Honest freshness check. The old signature compared file counts and
   byte sizes, so a model could silently go stale; it now compares the
   newest candle on disk against the data the model was trained on.

Tuning quick reference
----------------------
algorithm.py    HORIZON_MINUTES (60), HALF_LIFE_DAYS (60),
                RETRAIN_AFTER_MINUTES (15), MODEL_VERSION, ...
demo-trader.py  STARTING_BALANCE ($10), FEE_PCT_PER_SIDE (0.1),
                BUY_PROB_THRESHOLD (0.55)
generator       MAX_API_ATTEMPTS (6), REPAIR_WINDOW_DAYS (2)

Be realistic: short-term crypto moves are very close to random, fees eat
5-minute scalping alive, and the demo model has seen today's data - the
simulation shows the mechanics, not a money printer. Not financial advice.
