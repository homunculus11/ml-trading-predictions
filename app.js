/* ======================================================================
   CRYPTO PREDICTOR — dashboard logic (long-term edition)
   Chart + ticker: live Binance 5-minute candles (/api/candles, /api/ticker)
   Forecast: longterm.py 8h / 24h models (/api/longterm)
   ====================================================================== */
'use strict';

const $ = (id) => document.getElementById(id);

// Works two ways: with server.py (live API) or as a static GitHub Pages site
// (Binance called straight from the browser, forecasts from api/*.json).
const API = '/api';
const STATIC_API = 'api';
const BINANCE = 'https://api.binance.com/api/v3';
let STATIC_MODE = false;   // true once we know there is no Python backend

let CONFIG = null;          // /api/config
let TRADE = null;           // currently selected trade
let INTERVAL_MS = 300000;   // chart candle size in ms
let candleCount = 300;

let chart = null, candleSeries = null, volumeSeries = null, targetSeries = null;
let lastBars = [];          // bars currently in the chart
let nextCloseAt = null;     // ms timestamp when the open candle closes
let lastTarget = null;      // { trade, price, hours } forecast target on chart
let lastSignal = {};        // { 'TRADE-hours': 'UP'|'DOWN' } for flip alerts
let chimeOn = null;         // flip-alert chime enabled (localStorage-backed)

let LT = null;              // last /api/longterm payload
let LT_HORIZON = null;      // selected horizon in hours

const PRICE_DIGITS = (v) => (Math.abs(v) >= 100 ? 2 : Math.abs(v) >= 1 ? 4 : 6);
const fmtPrice = (v) => Number(v).toLocaleString('en-US',
  { minimumFractionDigits: PRICE_DIGITS(v), maximumFractionDigits: PRICE_DIGITS(v) });
const fmtPct = (v, digits = 2) => `${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(digits)}%`;
const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace('T', ' ');

const compact = (n) => {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return Number(n).toFixed(2);
};

/* ------------------------------------------------------------- utilities */
async function getJSON(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`HTTP ${res.status} on ${url}`);
  return res.json();
}
const getStatic = (file) => getJSON(`${STATIC_API}/${file}`);

async function binance(path, params) {
  const query = new URLSearchParams(params).toString();
  const res = await fetch(`${BINANCE}${path}?${query}`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`HTTP ${res.status} on Binance`);
  return res.json();
}

const silent = (fn, ...args) => fn(...args).catch(() => null);

function setLive(state, label) {
  const pill = $('livePill');
  pill.classList.remove('on', 'err');
  if (state) pill.classList.add(state);
  $('liveLabel').textContent = label;
}

/* ------------------------------------------------- alerts: toast + chime */
function toast(title, body) {
  let host = document.getElementById('toastHost');
  if (!host) {
    host = document.createElement('div');
    host.id = 'toastHost';
    document.body.appendChild(host);
  }
  const el = document.createElement('div');
  el.className = 'toast';
  const b = document.createElement('b'); b.textContent = title;
  const s = document.createElement('span'); s.textContent = body;
  el.append(b, s);
  host.appendChild(el);
  requestAnimationFrame(() => el.classList.add('show'));
  setTimeout(() => {
    el.classList.remove('show');
    setTimeout(() => el.remove(), 400);
  }, 6500);
}

function chime() {
  if (!chimeOn) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    chime.ctx = chime.ctx || new Ctx();
    const ctx = chime.ctx;
    const now = ctx.currentTime;
    [880, 1174.7].forEach((freq, i) => {              // gentle two-tone ping
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, now + i * 0.18);
      g.gain.exponentialRampToValueAtTime(0.15, now + i * 0.18 + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.18 + 0.55);
      o.connect(g).connect(ctx.destination);
      o.start(now + i * 0.18); o.stop(now + i * 0.18 + 0.6);
    });
  } catch { /* autoplay policies etc. */ }
}

function initSoundToggle() {
  chimeOn = (localStorage.getItem('cpChime') ?? '1') !== '0';
  const btn = $('soundBtn');
  const paint = () => btn.classList.toggle('on', chimeOn);
  paint();
  btn.onclick = () => {
    chimeOn = !chimeOn;
    localStorage.setItem('cpChime', chimeOn ? '1' : '0');
    paint();
    if (chimeOn) chime();
  };
}

function tickCountdown() {
  const el = $('candleCd');
  if (!el) return;
  if (!nextCloseAt) { el.textContent = '—:—'; return; }
  const left = Math.max(0, nextCloseAt - Date.now()) / 1000;
  if (left <= 0) { el.textContent = 'closing…'; return; }
  const m = Math.floor(left / 60), s = Math.floor(left % 60);
  el.textContent = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

/* ----------------------------------------------------------------- chart */
function initChart() {
  chart = LightweightCharts.createChart($('chart'), {
    layout: {
      background: { type: 'solid', color: 'transparent' },
      textColor: '#9a9a9a',
      fontFamily: 'Consolas, monospace',
      fontSize: 11,
    },
    grid: {
      vertLines: { color: 'rgba(255,255,255,0.04)' },
      horzLines: { color: 'rgba(255,255,255,0.04)' },
    },
    rightPriceScale: { borderColor: 'rgba(255,255,255,0.10)' },
    timeScale: {
      borderColor: 'rgba(255,255,255,0.10)',
      timeVisible: true, secondsVisible: false,
      rightOffset: 8,
    },
    crosshair: {
      vertLine: { color: 'rgba(255,255,255,0.55)', style: 3, labelBackgroundColor: '#1c1c1c' },
      horzLine: { color: 'rgba(255,255,255,0.55)', style: 3, labelBackgroundColor: '#1c1c1c' },
    },
  });

  // Candles green/red (classic exchange convention) on the monochrome UI.
  candleSeries = chart.addCandlestickSeries({
    upColor: '#34d399', downColor: '#f87171',
    wickUpColor: '#34d399', wickDownColor: '#f87171',
    borderVisible: false,
  });

  volumeSeries = chart.addHistogramSeries({
    priceScaleId: '',
    priceFormat: { type: 'volume' },
  });
  volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

  // dashed forecast-target segment from the last candle into the horizon
  targetSeries = chart.addLineSeries({
    color: '#f2f2f2', lineWidth: 1,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    priceLineVisible: false, lastValueVisible: true,
    markerVisible: false, crosshairMarkerVisible: false,
    title: 'target',
  });

  chart.timeScale().fitContent();
  new ResizeObserver(() =>
    chart.applyOptions({ width: $('chart').clientWidth, height: $('chart').clientHeight })
  ).observe($('chart'));

  chart.subscribeCrosshairMove((param) => {
    const bar = param.seriesData.get(candleSeries);
    if (!bar) { $('ohlcBanner').textContent = ''; return; }
    const ms = (bar.time || 0) * 1000;
    const chg = (bar.close - bar.open) / bar.open * 100;
    const cls = chg >= 0 ? 'up' : 'down';
    $('ohlcBanner').innerHTML =
      `<span>${utc(ms)}</span>` +
      `<span>O <b>${fmtPrice(bar.open)}</b></span>` +
      `<span>H <b>${fmtPrice(bar.high)}</b></span>` +
      `<span>L <b>${fmtPrice(bar.low)}</b></span>` +
      `<span>C <b class="${cls}">${fmtPrice(bar.close)} (${fmtPct(chg)})</b></span>` +
      `<span>V <b>${compact(bar.volume ?? 0)}</b></span>`;
  });
}

function candlesToBars(candles) {
  return candles.map((c) => ({
    time: Math.floor(c.t / 1000),
    open: c.o, high: c.h, low: c.l, close: c.c,
    volume: c.v, isLive: c.open,
  }));
}

function renderCandles(candles) {
  const bars = candlesToBars(candles);
  const canUpdate = lastBars.length === bars.length
    && lastBars.length > 1
    && lastBars[0].time === bars[0].time;
  if (canUpdate) {
    candleSeries.update(bars[bars.length - 1]);
    volumeSeries.update(bars[bars.length - 1]);
  } else {
    lastBars = bars;
    const volumeBars = bars.map((b) => ({
      time: b.time, value: b.volume,
      color: b.close >= b.open ? 'rgba(52,211,153,0.40)' : 'rgba(248,113,113,0.40)',
    }));
    candleSeries.setData(bars);
    volumeSeries.setData(volumeBars);
    chart.timeScale().fitContent();
  }
  lastBars = bars;
  paintTarget();
}

function paintTarget() {
  if (!targetSeries) return;
  if (!lastTarget || lastTarget.trade !== TRADE || !lastBars.length) {
    targetSeries.setData([]);
    return;
  }
  const t = lastBars[lastBars.length - 1].time;
  const span = (lastTarget.hours || 8) * 3600;
  targetSeries.setData([
    { time: t, value: lastTarget.price },
    { time: t + span, value: lastTarget.price },
  ]);
}

async function refreshCandles() {
  try {
    let data = null;
    if (!STATIC_MODE) {
      try {
        data = await getJSON(`${API}/candles?trade=${TRADE}&limit=${candleCount}`);
        if (!data.ok) throw new Error(data.error);
      } catch (serverError) {
        data = null;
      }
    }
    if (!data) {
      // Static hosting: pull the same candles straight from Binance.
      const klines = await binance('/klines', {
        symbol: TRADE,
        interval: CONFIG.interval_symbol,
        limit: candleCount,
      });
      const now = Date.now();
      data = {
        ok: true,
        candles: klines.map((k) => ({
          t: k[0], o: +k[1], h: +k[2], l: +k[3], c: +k[4], v: +k[5],
          open: k[6] > now,
        })),
      };
    }
    renderCandles(data.candles);
    const last = data.candles[data.candles.length - 1];
    if (last) nextCloseAt = last.t + INTERVAL_MS;      // open candle closes at t+interval
    setLive('on', 'live');
  } catch (error) {
    setLive('err', 'check binance');
    $('ohlcBanner').innerHTML = `<span class="down">${error.message}</span>`;
  }
}

/* ---------------------------------------------------------------- ticker */
async function refreshTicker() {
  try {
    let t = null;
    if (!STATIC_MODE) {
      try {
        t = await getJSON(`${API}/ticker?trade=${TRADE}`);
        if (!t.ok) throw new Error(t.error);
      } catch (serverError) {
        t = null;
      }
    }
    if (!t) {
      const d = await binance('/ticker/24hr', { symbol: TRADE });
      t = {
        ok: true,
        price: +d.lastPrice,
        change_pct: +d.priceChangePercent,
        high: +d.highPrice,
        low: +d.lowPrice,
        volume: +d.quoteVolume,
      };
    }
    const priceEl = $('livePrice');
    const prev = priceEl.dataset.prev ? Number(priceEl.dataset.prev) : null;
    priceEl.textContent = fmtPrice(t.price);
    if (prev !== null && t.price !== prev) {
      priceEl.classList.remove('up', 'down');
      void priceEl.offsetWidth;             // restart the transition
      priceEl.classList.add(t.price > prev ? 'up' : 'down');
      setTimeout(() => priceEl.classList.remove('up', 'down'), 900);
    }
    priceEl.dataset.prev = String(t.price);
    $('liveChange').textContent = `24h ${fmtPct(t.change_pct)}`;
    $('liveChange').style.color = t.change_pct >= 0 ? 'var(--white)' : 'var(--grey)';

    // 24h stats strip
    const chgEl = $('statChg');
    chgEl.textContent = fmtPct(t.change_pct);
    chgEl.className = t.change_pct >= 0 ? 'up' : 'down';
    $('statHigh').textContent = fmtPrice(t.high);
    $('statLow').textContent = fmtPrice(t.low);
    $('statVol').textContent = compact(t.volume);
    setLive('on', 'live');
  } catch { setLive('err', 'check binance'); }
}

/* ------------------------------------------------------ long-term forecast */
async function refreshLongterm() {
  try {
    let d = null;
    if (!STATIC_MODE) {
      try {
        d = await getJSON(`${API}/longterm?trade=${TRADE}`);
        if (!d.ok) throw new Error(d.error || 'long-term engine unavailable');
        d.static = false;
      } catch (serverError) {
        d = null;
      }
    }
    if (!d) {
      // Static hosting: pre-generated forecast snapshot committed in api/.
      d = await getStatic(`longterm-${TRADE}.json`);
      d.static = true;
    }
    LT = d;
    const usable = d.horizons.filter((h) => h.ok);
    if (!usable.length) {
      $('predictError').hidden = false;
      $('predictError').textContent =
        d.horizons[0]?.error || 'No long-term models yet — run: python train-longterm.py';
      return;
    }
    if (!LT_HORIZON || !usable.some((h) => h.hours === LT_HORIZON)) {
      LT_HORIZON = usable[0].hours;
    }
    renderTabs();
    renderHorizon();
    checkFlips(usable);
  } catch (error) {
    $('predictError').hidden = false;
    $('predictError').textContent = `Forecast unavailable: ${error.message}`;
  }
}

function renderTabs() {
  const host = $('horizonTabs');
  host.innerHTML = '';
  for (const h of LT.horizons) {
    const b = document.createElement('button');
    b.textContent = h.hours >= 24 && h.hours % 24 === 0
      ? `${h.hours / 24}d` : `${h.hours}h`;
    b.className = h.hours === LT_HORIZON ? 'active' : '';
    b.disabled = !h.ok;
    b.title = h.ok ? `${h.hours}-hour forecast` : (h.error || 'model missing');
    b.onclick = () => { LT_HORIZON = h.hours; renderTabs(); renderHorizon(); };
    host.appendChild(b);
  }
}

function renderHorizon() {
  const h = LT.horizons.find((x) => x.hours === LT_HORIZON);
  if (!h || !h.ok) return;
  const m = h.metrics || {};
  const meta = h.meta || {};
  const up = h.direction === 'UP';
  $('predictError').hidden = true;

  const badge = $('dirBadge');
  badge.textContent = h.direction;
  badge.classList.remove('neutral', 'up', 'down');
  badge.classList.add(up ? 'up' : 'down');

  const move = $('pctMove');
  move.textContent = `${up ? '▲' : '▼'} ${Math.abs(h.expected_return * 100).toFixed(2)}%`;
  move.classList.remove('up', 'down'); move.classList.add(up ? 'up' : 'down');

  const diff = h.target_price - h.price_now;
  $('priceMove').textContent =
    `≈ ${fmtPrice(h.target_price)} (${diff >= 0 ? '+' : '-'}${fmtPrice(Math.abs(diff))}) in ${h.hours}h`;

  $('gaugeArc').style.strokeDashoffset = String(151 * (1 - h.prob_up));
  $('probNum').textContent = `${Math.round(h.prob_up * 100)}% UP`;

  $('nowPrice').textContent = fmtPrice(h.price_now);
  $('targetPrice').textContent = fmtPrice(h.target_price);
  $('targetTime').textContent = `${h.target_time} UTC`;
  $('horizonRow').textContent = `${h.hours}h ahead · ${meta.interval || '1h'} bars`;
  $('horizonTag').textContent = `${TRADE} · ${h.hours}h`;

  const note = $('snapshotNote');
  if (LT.static) {
    note.hidden = false;
    note.textContent =
      `Saved forecast from ${LT.generated_at || 'an earlier run'}. ` +
      'Prices and candles above are live from Binance.';
  } else {
    note.hidden = true;
  }

  // quality card
  $('qualityTag').textContent = `${h.hours}h model`;
  $('barAcc').style.width = `${Math.min(100, m.accuracy * 100)}%`;
  $('barAccV').textContent = `${(m.accuracy * 100).toFixed(1)}%`;
  $('barBase').style.width = `${Math.min(100, m.baseline * 100)}%`;
  $('barBaseV').textContent = `${(m.baseline * 100).toFixed(1)}%`;
  $('barSure').style.width = `${Math.min(100, Math.max(0, m.edge * 100) * 8)}%`;
  $('barSureV').textContent = `${m.edge >= 0 ? '+' : ''}${(m.edge * 100).toFixed(1)}pp`;
  $('testWindow').textContent = `${m.test_from} → ${m.test_to}`;
  $('testRows').textContent = Number(m.test_rows || 0).toLocaleString();
  $('aucRow').textContent = `${m.auc.toFixed(3)} / ${m.calibration_error.toFixed(3)}`;
  $('trainedAt').textContent = h.trained_at;

  const status = $('modelStatus');
  status.textContent = m.edge > 0 ? 'edge found' : 'no edge';
  status.classList.remove('ok', 'stale');
  status.classList.add(m.edge > 0 ? 'ok' : 'stale');

  // training-data card
  $('csvCount').textContent = `${Number(meta.rows || 0).toLocaleString()} rows`;
  $('cfgRange').textContent = `${TRADE} · ${meta.interval || '1h'}`;
  $('newestCandle').textContent =
    `${String(meta.data_from || '').slice(0, 10)} → ${String(meta.data_to || '').slice(0, 10)}`;
  $('freshState').textContent = Number(meta.train_rows || 0).toLocaleString();
  $('thresholdRow').textContent =
    `${(LT.settings.threshold * 100).toFixed(0)}% probability`;

  lastTarget = { trade: TRADE, price: h.target_price, hours: h.hours };
  paintTarget();
}

function checkFlips(usable) {
  for (const h of usable) {
    const key = `${TRADE}-${h.hours}`;
    const prev = lastSignal[key];
    if (prev && prev !== h.direction) {
      toast('Forecast flipped',
        `${TRADE} ${h.hours}h: ${prev} → ${h.direction} · ` +
        `${Math.abs(h.expected_return * 100).toFixed(2)}% · ${Math.round(h.prob_up * 100)}% confident`);
      chime();
    }
    lastSignal[key] = h.direction;
  }
}

/* ------------------------------------------------------------ chrome bits */
function renderSwitcher() {
  const nav = $('tradeSwitcher');
  nav.innerHTML = '';
  const trades = CONFIG.trades && CONFIG.trades.length ? CONFIG.trades : [CONFIG.trade];
  if (!trades.includes(TRADE)) TRADE = trades.includes(CONFIG.trade) ? CONFIG.trade : trades[0];
  for (const trade of trades) {
    const b = document.createElement('button');
    b.className = 'trade-chip' + (trade === TRADE ? ' active' : '');
    b.textContent = trade;
    b.onclick = () => switchTrade(trade);
    nav.appendChild(b);
  }
}

function switchTrade(trade) {
  if (trade === TRADE) return;
  TRADE = trade;
  lastBars = [];
  nextCloseAt = null;
  lastTarget = null;                   // don't leave the old trade's target on screen
  paintTarget();
  $('chartTitle').textContent = `${CONFIG.interval} candles`;
  $('chartTag').textContent = `${trade} · live`;
  renderSwitcher();
  silent(refreshCandles);
  silent(refreshTicker);
  silent(refreshLongterm);
}

function tickClock() {
  $('clock').textContent = new Date().toISOString().slice(0, 19).replace('T', ' ') + ' UTC';
}

function pickRange(count) {
  candleCount = count;
  document.querySelectorAll('#rangePick button')
    .forEach((b) => b.classList.toggle('active', Number(b.dataset.count) === count));
  lastBars = [];
  silent(refreshCandles);
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  initChart();
  try {
    try {
      CONFIG = await getJSON(`${API}/config`);
      CONFIG.static = false;
    } catch (serverError) {
      CONFIG = await getStatic('config.json');
      CONFIG.static = true;
      STATIC_MODE = true;
    }
  } catch (error) {
    setLive('err', 'server down');
    $('ohlcBanner').innerHTML = `<span class="down">cannot reach server.py — is it running? (${error.message})</span>`;
    return;
  }
  INTERVAL_MS = CONFIG.interval_ms;
  TRADE = CONFIG.trade;
  renderSwitcher();
  $('chartTitle').textContent = `${CONFIG.interval} candles`;
  $('chartTag').textContent = `${TRADE} · live`;
  $('horizonTag').textContent = `${TRADE} · —`;

  document.querySelectorAll('#rangePick button')
    .forEach((b) => { b.onclick = () => pickRange(Number(b.dataset.count)); });

  initSoundToggle();

  tickClock();
  setInterval(tickClock, 1000);
  tickCountdown();
  setInterval(tickCountdown, 1000);

  silent(refreshCandles);
  silent(refreshTicker);
  silent(refreshLongterm);

  setInterval(() => silent(refreshCandles), 5000);     // chart & open candle
  setInterval(() => silent(refreshTicker), 3000);      // price & 24h stats
  setInterval(() => silent(refreshLongterm), 60000);   // 8h / 1d forecasts

  setTimeout(refreshLongterm, 2000);                   // quick first forecast

  toast('Live dashboard connected', `${TRADE} · long-term ${CONFIG.long_term
    ? CONFIG.long_term.horizons.map((h) => `${h}h`).join(' / ') : '8h / 24h'} forecasts · alerts ${chimeOn ? 'on' : 'muted'}`);
}


boot();
