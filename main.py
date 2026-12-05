# =====================================================================
#  MAIN  -  runs the whole pipeline, skipping whatever is already done
#
#      STEP 1  data       data-generator.py   (skipped when the data is
#                                              complete AND includes the
#                                              last closed candle)
#      STEP 2  training   algorithm.py        (skipped while the saved model
#                                              is fresher than
#                                              RETRAIN_AFTER_MINUTES)
#      STEP 3  prediction prediction.py       (always runs)
#              or demo-trader.py with --demo: a $10 paper account that
#              walks through every 5-minute slot of today
#
#  Usage:
#      python main.py               normal run
#      python main.py --retrain     force the training step
#      python main.py --download    run the data generator even if the
#                                   data looks fresh
#      python main.py --no-predict  only prepare data + model
#      python main.py --demo        run the $10 demo trading simulation
#                                   instead of the live prediction
# =====================================================================

import importlib.util
import os
import subprocess
import sys

try:
    import algorithm as algo
    import prediction

    # demo-trader.py keeps the hyphenated naming of this project, and Python
    # cannot 'import' hyphenated names - so it is loaded from its file path.
    _demo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'demo-trader.py')
    _demo_spec = importlib.util.spec_from_file_location('demo_trader', _demo_path)
    if _demo_spec is None or _demo_spec.loader is None:
        raise ImportError('demo-trader.py not found next to main.py')
    demo_trader = importlib.util.module_from_spec(_demo_spec)
    _demo_spec.loader.exec_module(demo_trader)
except ImportError as error:
    raise SystemExit(
        f'ERROR: a required library is missing ({error}).\n'
        f'Install everything with:  pip install -r requirements.txt'
    )

from algorithm import (BOLD, CYAN, GREEN, MAGENTA, RED, RESET, YELLOW)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(BASE_DIR, 'data-generator.py')


def banner(text):
    print(f'{BOLD}{MAGENTA}' + f' {text} '.center(78, '=') + RESET)


def step_data(cfg, force):
    """STEP 1 - verify the .csv files, download only when something is
    missing or the data no longer reaches the last closed candle."""
    banner('STEP 1/3  DATA')
    expected = algo.expected_csvs(cfg)
    missing = [path for path in expected if not os.path.isfile(path)]
    fresh = algo.data_is_fresh(cfg)
    newest = algo.newest_candle_time(cfg)
    print(f'{CYAN}Configured : {cfg["trade"]} | {cfg["interval"]} | '
          f'{cfg["startDate"]} -> {cfg["finishDate"]}{RESET}')
    print(f'{CYAN}.csv files : {len(expected) - len(missing)}/{len(expected)} '
          f'present | newest candle: '
          f'{newest if newest is not None else "none"} UTC{RESET}')

    if not missing and fresh and not force:
        print(f'{GREEN}Data complete and up to date (includes the last '
              f'closed candle) - skipping the download.{RESET}')
        return

    if force and not missing and fresh:
        print(f'{YELLOW}--download given: running the generator anyway.{RESET}')
    elif missing:
        print(f'{YELLOW}{len(missing)} .csv file(s) missing - running '
              f'data-generator.py (existing files are kept){RESET}')
    else:
        print(f'{YELLOW}Data is stale - the newest candle on disk is older '
              f'than the last closed candle. Refreshing with '
              f'data-generator.py ...{RESET}')

    result = subprocess.run([sys.executable, GENERATOR], cwd=BASE_DIR)
    if result.returncode != 0:
        raise SystemExit(f'{RED}ERROR: data-generator.py stopped with code '
                         f'{result.returncode}.{RESET}')

    still_missing = [p for p in algo.expected_csvs(cfg) if not os.path.isfile(p)]
    if still_missing:
        print(f'{YELLOW}WARNING: {len(still_missing)} .csv file(s) are still '
              f'missing (Binance returned no data for them).{RESET}')
    if not algo.data_is_fresh(cfg):
        print(f'{YELLOW}WARNING: the data still does not reach the last closed '
              f'candle (offline? Binance unreachable?){RESET}')


def step_training(cfg, force):
    """STEP 2 - train only if there is no up-to-date model."""
    banner('STEP 2/3  TRAINING')
    if not algo.list_csvs(cfg):
        raise SystemExit(f'{RED}ERROR: there is no data to train on.{RESET}')

    current, reason = algo.model_is_current(cfg)
    if current and not force:
        print(f'{GREEN}Model already trained - {reason}. Skipping training.{RESET}')
        return
    if force:
        print(f'{YELLOW}--retrain given: training again.{RESET}')
    else:
        print(f'{YELLOW}Training needed: {reason}.{RESET}')
    algo.train(cfg)


def main():
    args = set(sys.argv[1:])
    unknown = args - {'--retrain', '--download', '--no-predict', '--demo'}
    if unknown:
        raise SystemExit(f'Unknown option(s): {", ".join(sorted(unknown))}\n'
                         f'Allowed: --retrain  --download  --no-predict  --demo')

    cfg = algo.load_config()
    step_data(cfg, force='--download' in args)
    step_training(cfg, force='--retrain' in args)

    if '--no-predict' in args:
        print(f'{GREEN}Data and model are ready (prediction skipped).{RESET}')
        return
    if '--demo' in args:
        banner('STEP 3/3  DEMO - $10 PAPER ACCOUNT')
        demo_trader.run_demo(cfg)
        return
    banner('STEP 3/3  PREDICTION')
    prediction.run_prediction(cfg)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(f'\n{YELLOW}Stopped by the user.{RESET}')
