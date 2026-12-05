# =====================================================================
#  WEB SERVER  -  turns the existing pipeline into a live dashboard
#
#  Standard library only (no new dependencies). Run:  python server.py
#  then open http://127.0.0.1:8787
#
#  It never re-implements the logic: it imports and reuses
#    - algorithm.py   (settings, freshness checks, saved model, predict)
#    - prediction.py  (Binance fetchers)
#  and serves the files in docs/ next to this script.
# =====================================================================

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, 'docs')
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import algorithm as algo            # noqa: E402
import prediction as pred           # noqa: E402
import longterm as lt               # noqa: E402

HOST = '127.0.0.1'
START_PORT = 8787
BINANCE_URL = pred.BINANCE_URL

CONTENT_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.png': 'image/png',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
}

_config_mtime = 0.0
CFG = algo.load_config()
AvailableCache = {'mtime': 0.0, 'trades': []}


def fmt(value, decimals):
    return f'{value:,.{decimals}f}'


def refresh_config_if_changed():
    """Re-reads configurations.txt when the file changes on disk, so a
    trade / date / interval edit applies without restarting the server."""
    global _config_mtime, CFG
    try:
        mtime = os.path.getmtime(algo.CONFIG_FILE)
    except OSError:
        return
    if mtime != _config_mtime:
        _config_mtime = mtime
        try:
            CFG = algo.load_config()
        except SystemExit as error:
            print(f'WEB SERVER WARNING: {error} (keeping the previous settings)')


def cfg_for_trade(trade):
    cfg = dict(CFG)
    if trade:
        cfg['trade'] = trade
    return cfg


def available_trades():
    """All trades that have a trained MAIN model (ignores the demo models)."""
    try:
        mtime = os.path.getmtime(algo.MODEL_DIR)
    except OSError:
        return []
    if AvailableCache['mtime'] == mtime:
        return AvailableCache['trades']
    trades = []
    if os.path.isdir(algo.MODEL_DIR):
        for name in os.listdir(algo.MODEL_DIR):
            if not name.endswith('.json'):
                continue
            try:
                with open(os.path.join(algo.MODEL_DIR, name), 'r',
                          encoding='utf-8') as handle:
                    meta = json.load(handle)
                if meta.get('tag'):
                    continue          # demo/model variants are skipped
                trade = meta.get('signature', {}).get('trade')
                if trade and trade not in trades:
                    trades.append(trade)
            except (OSError, ValueError):
                continue
    trades.sort()
    AvailableCache['mtime'] = mtime
    AvailableCache['trades'] = trades
    return trades


_model_cache = {'path': None, 'mtime': 0.0, 'bundle': None}


def load_model_cached(cfg):
    """Loads the trained model once and reuses it while the file is unchanged
    (it is reloaded automatically after every retrain)."""
    model_file, _meta = algo.model_paths(cfg)
    if not os.path.isfile(model_file):
        return None
    mtime = os.path.getmtime(model_file)
    if _model_cache['path'] == model_file and _model_cache['mtime'] == mtime:
        return _model_cache['bundle']
    bundle = algo.load_model(cfg)
    _model_cache.update(path=model_file, mtime=mtime, bundle=bundle)
    return bundle


def fetch_json(path, params, attempts=3):
    """Binance GET with a few retries; raises RuntimeError when all fail."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(BINANCE_URL + path, params=params,
                                    timeout=pred.REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.RequestException, ValueError) as error:
            last_error = error
    raise RuntimeError(f'Binance API unreachable: {last_error}')


def candles_payload(trade, interval_symbol, limit=500):
    """Latest candles INCLUDING the open one (marked), for the live chart."""
    klines = fetch_json('/klines', {'symbol': trade,
                                    'interval': interval_symbol,
                                    'limit': str(limit)})
    if not isinstance(klines, list):
        raise RuntimeError(f'unexpected klines answer: {klines!r}')
    try:
        now_ms = int(fetch_json('/time', {}, attempts=1)['serverTime'])
    except (RuntimeError, KeyError, TypeError, ValueError):
        now_ms = int(__import__('time').time() * 1000)
    out = []
    for k in klines:
        out.append({
            't': int(k[0]),                       # open time ms (UTC)
            'o': float(k[1]), 'h': float(k[2]),
            'l': float(k[3]), 'c': float(k[4]),
            'v': float(k[5]),
            'open': int(k[6]) > now_ms,           # candle still forming
        })
    return out


def ticker_payload(trade):
    data = fetch_json('/ticker/24hr', {'symbol': trade})
    return {
        'price': float(data['lastPrice']),
        'change_pct': float(data['priceChangePercent']),
        'high': float(data['highPrice']),
        'low': float(data['lowPrice']),
        'volume': float(data['quoteVolume']),
    }


def predict_payload(trade):
    """Prediction.py's exact logic, returned as JSON instead of printed."""
    cfg = cfg_for_trade(trade)
    bundle = load_model_cached(cfg)
    if bundle is None:
        return {'ok': False,
                'error': 'No trained model for this trade yet - run main.py '
                         'first (STEP 2 trains it).'}
    try:
        candles = pred.fetch_closed_candles(trade, bundle['interval_symbol'])
        price_now = pred.fetch_price_now(trade)
        forecast = algo.predict_from_candles(bundle, candles)
    except (RuntimeError, ValueError) as error:
        return {'ok': False, 'error': f'Live data problem: {error}'}

    pct_move = forecast['pct_move']
    prob_up = forecast['prob_up']
    last_close = candles['Close_Time'].iloc[-1]
    target_price = price_now * (1 + pct_move / 100)
    horizon_minutes = bundle['horizon_candles'] * bundle['interval_ms'] / 60_000
    metrics = bundle['metrics']
    return {
        'ok': True,
        'trade': trade,
        'price_now': price_now,
        'pct_move': pct_move,
        'prob_up': prob_up,
        'target_price': target_price,
        'horizon_minutes': horizon_minutes,
        'last_closed_candle_end': str(last_close),
        'trained_at': bundle['trained_at'],
        'data_end': str(bundle['data_end']),
        'interval_symbol': bundle['interval_symbol'],
        'metrics': {
            'classifier_accuracy': metrics['classifier_accuracy'],
            'baseline_accuracy': metrics['baseline_accuracy'],
            'direction_accuracy': metrics['direction_accuracy'],
            'confident_accuracy': metrics['confident_accuracy'],
            'confident_share': metrics['confident_share'],
            'test_rows': metrics['test_rows'],
        },
        'mixed_signals': bool((pct_move >= 0) != (prob_up >= 0.5)),
    }


def model_payload(trade):
    """File-based status card: settings, freshness, accuracy of the saved model."""
    cfg = cfg_for_trade(trade)
    is_current, reason = algo.model_is_current(cfg)
    _model_file, meta_file = algo.model_paths(cfg)
    meta = {}
    if os.path.isfile(meta_file):
        try:
            with open(meta_file, 'r', encoding='utf-8') as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            pass
    newest = algo.newest_candle_time(cfg)
    return {
        'trade': trade,
        'interval': cfg['interval'],
        'start_date': cfg['startDate'],
        'finish_date': cfg['finishDate'],
        'is_current': bool(is_current),
        'reason': reason,
        'data_is_fresh': bool(algo.data_is_fresh(cfg)),
        'newest_candle': str(newest) if newest is not None else None,
        'csv_files': len(algo.list_csvs(cfg)),
        'metrics': meta.get('metrics'),
        'trained_at': meta.get('trained_at'),
        'data_end': meta.get('data_end'),
        'horizon_minutes': meta.get('horizon_minutes'),
        'rows': meta.get('rows'),
        'trades': available_trades(),
    }


def longterm_payload(trade):
    """Live 8h / 1-day forecasts + honest holdout metrics of the new engine."""
    settings = lt.load_settings()
    horizons = []
    for hours in settings['horizons']:
        try:
            item = lt.predict_latest(trade, hours, settings)
        except (RuntimeError, ValueError, KeyError) as error:
            item = {'ok': False, 'hours': hours, 'error': str(error)}
        meta = lt.read_meta(trade, hours) or {}
        item['meta'] = meta
        horizons.append(item)
    try:
        price = ticker_payload(trade)['price']
    except (RuntimeError, ValueError, KeyError):
        price = None
    return {
        'ok': True,
        'trade': trade,
        'price': price,
        'settings': {
            'interval': settings['interval'],
            'history_days': settings['history_days'],
            'horizons': settings['horizons'],
            'threshold': settings['threshold'],
        },
        'horizons': horizons,
        'symbols': lt.available_symbols(),
    }


def api(payload, trade_param=None):
    return payload, trade_param


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = 'CryptoPredictorDash/1.0'

    def log_message(self, fmt, *args):          # quieter console
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, rel_path, status=200):
        full = os.path.normpath(os.path.join(WEB_DIR, rel_path))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            self.send_json({'error': f'not found: {rel_path}'}, 404)
            return
        with open(full, 'rb') as handle:
            body = handle.read()
        self.send_response(status)
        self.send_header('Content-Type',
                         CONTENT_TYPES.get(os.path.splitext(full)[1].lower(),
                                           'application/octet-stream'))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        refresh_config_if_changed()

        trade = params.get('trade') or CFG['trade']

        if parsed.path == '/' or parsed.path == '/index.html':
            self.send_file('index.html')
        elif parsed.path.startswith('/api/config'):
            interval_symbol, interval_ms = algo.convert_interval(
                CFG['interval'])
            self.send_json({
                'trade': CFG['trade'],
                'interval': CFG['interval'],
                'interval_symbol': interval_symbol,
                'interval_ms': interval_ms,
                'start_date': CFG['startDate'],
                'finish_date': CFG['finishDate'],
                'trades': available_trades(),	            'trades': lt.available_symbols() or available_trades(),
	            'long_term': {'horizons': lt.load_settings()['horizons'],
	                          'interval': lt.load_settings()['interval']},
	        })
        elif parsed.path.startswith('/api/candles'):
            try:
                interval_symbol, _ms = algo.convert_interval(CFG['interval'])
                limit = max(50, min(1000, int(params.get('limit', 500))))
                data = candles_payload(trade, interval_symbol, limit)
                self.send_json({'ok': True, 'trade': trade,
                                'interval_symbol': interval_symbol,
                                'candles': data})
            except (RuntimeError, ValueError, KeyError) as error:
                self.send_json({'ok': False, 'error': str(error)}, 200)
        elif parsed.path.startswith('/api/ticker'):
            try:
                data = ticker_payload(trade)
                data['ok'] = True
                data['trade'] = trade
                self.send_json(data)
            except (RuntimeError, ValueError, KeyError) as error:
                self.send_json({'ok': False, 'error': str(error)}, 200)
        elif parsed.path.startswith('/api/predict'):
            self.send_json(predict_payload(trade))
        elif parsed.path.startswith('/api/model'):
            self.send_json(model_payload(trade))
        elif parsed.path.startswith('/api/longterm'):
            try:
                self.send_json(longterm_payload(trade))
            except (RuntimeError, ValueError, KeyError) as error:
                self.send_json({'ok': False, 'error': str(error)})
        else:
            rel = parsed.path.lstrip('/')
            self.send_file(rel)


def find_open_port():
    import socket
    for port in range(START_PORT, START_PORT + 10):
        try:
            with socket.socket() as probe:
                probe.bind((HOST, port))
            return port
        except OSError:
            continue
    raise SystemExit(f'ERROR: no free port found from {START_PORT}.')


def run():
    refresh_config_if_changed()
    port = os.environ.get('DASH_PORT', '') or find_open_port()
    server = ThreadingHTTPServer((HOST, int(port)), DashboardHandler)
    print('=' * 78)
    print(f'  CRYPTO PREDICTOR - PREMIUM DASHBOARD')
    print(f'  Backend : the same pipeline (configurations.txt -> algorithm.py)')
    print(f'  URL     : http://{HOST}:{port}   (Ctrl+C to stop)')
    print('=' * 78)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')


if __name__ == '__main__':
    run()
