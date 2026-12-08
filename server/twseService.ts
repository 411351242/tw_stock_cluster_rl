import fs from 'fs';
import path from 'path';
import {
  buildBaselineUniverse,
  CLUSTER_PROFILES,
  enrichStockWithClusterFeatures,
  ForecastPoint,
  hashTicker,
  HistoricalBar,
  MarketFreshnessResponse,
  MarketType,
  MarketUniverseResponse,
  StockClusterPoint,
  StockHistoryResponse,
  TWSE_INDUSTRY_MAP,
} from '../src/shared/quantModel.ts';
import { getExpectedLatestTaipeiTradingDate, getFullCompanyRoster } from './historyStore.ts';

interface CachedUniverse {
  data: MarketUniverseResponse;
  expiresAt: number;
}

const UNIVERSE_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'tw-universe-latest.json');
const CACHE_TTL_MS = 24 * 60 * 60 * 1000;
let universeCache: CachedUniverse | null = null;

function loadUniverseFromDisk(): MarketUniverseResponse | null {
  try {
    if (!fs.existsSync(UNIVERSE_CACHE_FILE)) return null;
    const raw = fs.readFileSync(UNIVERSE_CACHE_FILE, 'utf8');
    const parsed = JSON.parse(raw) as MarketUniverseResponse;
    if (parsed && Array.isArray(parsed.stocks) && parsed.stocks.length > 0 && parsed.meta) {
      return {
        ...parsed,
        clusters: CLUSTER_PROFILES,
      };
    }
  } catch {
    // Ignore corrupted snapshot cache
  }
  return null;
}

function saveUniverseToDisk(data: MarketUniverseResponse): void {
  try {
    const dir = path.dirname(UNIVERSE_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(UNIVERSE_CACHE_FILE, JSON.stringify(data));
  } catch {
    // Non-fatal disk write error
  }
}

function parseNumeric(val: unknown): number {
  if (typeof val === 'number') return Number.isFinite(val) ? val : 0;
  if (typeof val !== 'string') return 0;
  const cleaned = val.replace(/,/g, '').replace(/[^\d.-]/g, '').trim();
  const num = Number(cleaned);
  return Number.isFinite(num) ? num : 0;
}

function parseRocDate(rocRaw: string | undefined): string {
  if (!rocRaw) return new Date().toISOString().slice(0, 10);
  const digits = rocRaw.replace(/\D/g, '');
  if (digits.length === 7) {
    const rocYear = Number(digits.slice(0, 3));
    const month = digits.slice(3, 5);
    const day = digits.slice(5, 7);
    return `${rocYear + 1911}-${month}-${day}`;
  }
  if (digits.length === 8) {
    return `${digits.slice(0, 4)}-${digits.slice(4, 6)}-${digits.slice(6, 8)}`;
  }
  return new Date().toISOString().slice(0, 10);
}

async function fetchJsonWithTimeout<T>(url: string, timeoutMs = 8000): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; TW-ClusterRL-Research/1.0)',
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from ${url}`);
  }
  return (await res.json()) as T;
}

interface TwseDayRow {
  Date?: string;
  Code?: string;
  Name?: string;
  TradeVolume?: string;
  TradeValue?: string;
  OpeningPrice?: string;
  HighestPrice?: string;
  LowestPrice?: string;
  ClosingPrice?: string;
  Change?: string;
  Transaction?: string;
}

interface TwseCompanyInfoRow {
  公司代號?: string;
  產業別?: string;
}

interface TpexQuoteRow {
  Date?: string;
  SecuritiesCompanyCode?: string;
  CompanyName?: string;
  Close?: string;
  Change?: string;
  Open?: string;
  High?: string;
  Low?: string;
  TradingShares?: string;
  TransactionAmount?: string;
  TransactionNumber?: string;
}

interface TpexCompanyInfoRow {
  SecuritiesCompanyCode?: string;
  公司代號?: string;
  產業別?: string;
}

export async function getMarketUniverse(forceRefresh = false): Promise<MarketUniverseResponse> {
  const now = Date.now();
  if (!forceRefresh && universeCache && universeCache.data.stocks.length > 0) {
    return universeCache.data;
  }

  if (!forceRefresh) {
    const diskData = loadUniverseFromDisk();
    if (diskData) {
      universeCache = { data: diskData, expiresAt: now + CACHE_TTL_MS };
      return diskData;
    }
  }

  if (forceRefresh) {
    // Refresh company roster on manual sync as well, non-fatal if slow
    getFullCompanyRoster(true).catch(() => undefined);
  }

  const [twseRes, twseInfoRes, tpexRes, tpexInfoRes] = await Promise.allSettled([
    fetchJsonWithTimeout<TwseDayRow[]>('https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL'),
    fetchJsonWithTimeout<TwseCompanyInfoRow[]>('https://openapi.twse.com.tw/v1/opendata/t187ap03_L'),
    fetchJsonWithTimeout<TpexQuoteRow[]>('https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes'),
    fetchJsonWithTimeout<TpexCompanyInfoRow[]>('https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O'),
  ]);

  const sectorByCode = new Map<string, { sector: string; indCode: string }>();

  if (twseInfoRes.status === 'fulfilled' && Array.isArray(twseInfoRes.value)) {
    for (const row of twseInfoRes.value) {
      const code = String(row.公司代號 ?? '').trim();
      const indCode = String(row.產業別 ?? '').trim().padStart(2, '0');
      if (code && TWSE_INDUSTRY_MAP[indCode]) {
        sectorByCode.set(code, { sector: TWSE_INDUSTRY_MAP[indCode], indCode });
      }
    }
  }

  if (tpexInfoRes.status === 'fulfilled' && Array.isArray(tpexInfoRes.value)) {
    for (const row of tpexInfoRes.value) {
      const code = String(row.SecuritiesCompanyCode ?? row.公司代號 ?? '').trim();
      const indCode = String(row.產業別 ?? '').trim().padStart(2, '0');
      if (code && TWSE_INDUSTRY_MAP[indCode]) {
        sectorByCode.set(code, { sector: TWSE_INDUSTRY_MAP[indCode], indCode });
      }
    }
  }

  const stocks: StockClusterPoint[] = [];
  let tradeDate = '';
  let twseCount = 0;
  let tpexCount = 0;

  if (twseRes.status === 'fulfilled' && Array.isArray(twseRes.value)) {
    for (const row of twseRes.value) {
      const code = String(row.Code ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code)) continue;
      const close = parseNumeric(row.ClosingPrice);
      if (close <= 0) continue;

      if (!tradeDate && row.Date) tradeDate = parseRocDate(row.Date);
      const change = parseNumeric(row.Change);
      const open = parseNumeric(row.OpeningPrice) || close;
      const high = parseNumeric(row.HighestPrice) || close;
      const low = parseNumeric(row.LowestPrice) || close;
      const volumeShares = parseNumeric(row.TradeVolume);
      const sectorMeta = sectorByCode.get(code);
      const sector = sectorMeta?.sector ?? '上市一般產業';

      stocks.push(
        enrichStockWithClusterFeatures({
          code,
          name: String(row.Name ?? code).trim(),
          market: 'TWSE',
          sector,
          price: close,
          change,
          open,
          high,
          low,
          volumeShares,
          tradeDate: parseRocDate(row.Date),
          rawPayload: {
            sourceEndpoint: 'TWSE_STOCK_DAY_ALL',
            rawDate: String(row.Date ?? ''),
            rawCode: String(row.Code ?? ''),
            rawName: String(row.Name ?? ''),
            rawIndustryCode: sectorMeta?.indCode ?? '--',
            rawOpen: String(row.OpeningPrice ?? ''),
            rawHigh: String(row.HighestPrice ?? ''),
            rawLow: String(row.LowestPrice ?? ''),
            rawClose: String(row.ClosingPrice ?? ''),
            rawChange: String(row.Change ?? ''),
            rawVolume: String(row.TradeVolume ?? ''),
            rawTradeValue: String(row.TradeValue ?? ''),
            rawTransaction: String(row.Transaction ?? ''),
          },
        })
      );
      twseCount++;
    }
  }

  if (tpexRes.status === 'fulfilled' && Array.isArray(tpexRes.value)) {
    for (const row of tpexRes.value) {
      const code = String(row.SecuritiesCompanyCode ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code)) continue;
      const close = parseNumeric(row.Close);
      if (close <= 0) continue;

      if (!tradeDate && row.Date) tradeDate = parseRocDate(row.Date);
      const change = parseNumeric(row.Change);
      const open = parseNumeric(row.Open) || close;
      const high = parseNumeric(row.High) || close;
      const low = parseNumeric(row.Low) || close;
      const volumeShares = parseNumeric(row.TradingShares);
      const sectorMeta = sectorByCode.get(code);
      const sector = sectorMeta?.sector ?? '上櫃成長產業';

      stocks.push(
        enrichStockWithClusterFeatures({
          code,
          name: String(row.CompanyName ?? code).trim(),
          market: 'TPEx',
          sector,
          price: close,
          change,
          open,
          high,
          low,
          volumeShares,
          tradeDate: parseRocDate(row.Date),
          rawPayload: {
            sourceEndpoint: 'TPEX_MAINBOARD_QUOTES',
            rawDate: String(row.Date ?? ''),
            rawCode: String(row.SecuritiesCompanyCode ?? ''),
            rawName: String(row.CompanyName ?? ''),
            rawIndustryCode: sectorMeta?.indCode ?? '--',
            rawOpen: String(row.Open ?? ''),
            rawHigh: String(row.High ?? ''),
            rawLow: String(row.Low ?? ''),
            rawClose: String(row.Close ?? ''),
            rawChange: String(row.Change ?? ''),
            rawVolume: String(row.TradingShares ?? ''),
            rawTradeValue: String(row.TransactionAmount ?? ''),
            rawTransaction: String(row.TransactionNumber ?? ''),
          },
        })
      );
      tpexCount++;
    }
  }

  const fetchedAt = new Date().toISOString();

  if (stocks.length > 0) {
    const isFullLive = twseCount > 0 && tpexCount > 0;
    const response: MarketUniverseResponse = {
      stocks,
      clusters: CLUSTER_PROFILES,
      meta: {
        sourceStatus: isFullLive ? 'live_twse_tpex' : 'partial_live',
        sourceLabel: isFullLive
          ? 'TWSE 上市 + TPEx 上櫃 OpenAPI 即時收盤快照'
          : twseCount > 0
            ? 'TWSE 上市即時快照（TPEx 暫時無法連線）'
            : 'TPEx 上櫃即時快照（TWSE 暫時無法連線）',
        tradeDate: tradeDate || fetchedAt.slice(0, 10),
        fetchedAt,
        totalCount: stocks.length,
        twseCount,
        tpexCount,
      },
    };
    universeCache = { data: response, expiresAt: now + CACHE_TTL_MS };
    saveUniverseToDisk(response);
    return response;
  }

  // Fallback if both external exchange APIs fail or time out
  if (universeCache) {
    return {
      ...universeCache.data,
      meta: {
        ...universeCache.data.meta,
        sourceStatus: 'cached_snapshot',
        sourceLabel: '快取之 TWSE / TPEx 最近期行情快照',
        warning: '交易所開放資料端點暫時無法連線，已自動切換為最近期快取快照。',
      },
    };
  }

  const fallbackDate = fetchedAt.slice(0, 10);
  const baselineStocks = buildBaselineUniverse(fallbackDate);
  const twseBase = baselineStocks.filter((s) => s.market === 'TWSE').length;
  const tpexBase = baselineStocks.filter((s) => s.market === 'TPEx').length;

  return {
    stocks: baselineStocks,
    clusters: CLUSTER_PROFILES,
    meta: {
      sourceStatus: 'baseline_dataset',
      sourceLabel: '台股上市櫃研究基準數據集（離線備援）',
      tradeDate: fallbackDate,
      fetchedAt,
      totalCount: baselineStocks.length,
      twseCount: twseBase,
      tpexCount: tpexBase,
      warning: '目前環境無法連線至 TWSE / TPEx 開放資料端點，顯示預先建置之代表性上市櫃基準數據。',
    },
  };
}

export async function checkMarketFreshness(): Promise<MarketFreshnessResponse> {
  if (!universeCache) {
    const diskData = loadUniverseFromDisk();
    if (diskData) {
      universeCache = { data: diskData, expiresAt: Date.now() + CACHE_TTL_MS };
    }
  }

  const cachedTradeDate = universeCache?.data.meta.tradeDate ?? '';
  const expectedTaipeiDate = getExpectedLatestTaipeiTradingDate();
  const checkedAt = new Date().toISOString();

  if (cachedTradeDate && cachedTradeDate >= expectedTaipeiDate) {
    return {
      cachedTradeDate,
      latestMarketDate: cachedTradeDate,
      expectedTaipeiDate,
      hasNewerDay: false,
      checkedAt,
      note: '本地快取已是最新交易日收盤資料',
    };
  }

  // Only query TWSE if local cache date is older than expected latest Taipei trading weekday
  try {
    const rows = await fetchJsonWithTimeout<TwseDayRow[]>(
      'https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL',
      4500
    );
    const sampleDateRaw = Array.isArray(rows) ? rows.find((r) => r.Date)?.Date : undefined;
    const latestMarketDate = sampleDateRaw ? parseRocDate(sampleDateRaw) : null;
    const hasNewerDay = Boolean(
      latestMarketDate && (!cachedTradeDate || latestMarketDate > cachedTradeDate)
    );
    return {
      cachedTradeDate,
      latestMarketDate,
      expectedTaipeiDate,
      hasNewerDay,
      checkedAt,
      note: hasNewerDay
        ? `偵測到新交易日收盤資料 (${latestMarketDate})`
        : '交易所尚未發布更新日期（可能為休市日或盤中）',
    };
  } catch {
    return {
      cachedTradeDate,
      latestMarketDate: null,
      expectedTaipeiDate,
      hasNewerDay: false,
      checkedAt,
      note: '無法連線檢查交易所日期，持續使用本地快取',
    };
  }
}

interface YahooChartResponse {
  chart?: {
    result?: Array<{
      timestamp?: number[];
      indicators?: {
        quote?: Array<{
          open?: Array<number | null>;
          high?: Array<number | null>;
          low?: Array<number | null>;
          close?: Array<number | null>;
          volume?: Array<number | null>;
        }>;
      };
    }>;
  };
}

function computeIndicatorsAndForecast(
  code: string,
  bars: HistoricalBar[],
  clusterId: number
): {
  forecast: ForecastPoint[];
  technicalIndicators: StockHistoryResponse['technicalIndicators'];
} {
  const closes = bars.map((b) => b.close);
  const n = closes.length;
  const latestClose = closes[n - 1] ?? 100;

  const slice20 = closes.slice(-20);
  const slice60 = closes.slice(-60);
  const ma20 = Number((slice20.reduce((a, b) => a + b, 0) / Math.max(1, slice20.length)).toFixed(2));
  const ma60 = Number((slice60.reduce((a, b) => a + b, 0) / Math.max(1, slice60.length)).toFixed(2));

  // RSI 14
  let gains = 0;
  let losses = 0;
  const rsiPeriod = Math.min(14, Math.max(1, n - 1));
  for (let i = n - rsiPeriod; i < n; i++) {
    const diff = closes[i] - closes[i - 1];
    if (diff > 0) gains += diff;
    else losses -= diff;
  }
  const rs = losses === 0 ? 100 : gains / losses;
  const rsi14 = Number((losses === 0 ? 100 : 100 - 100 / (1 + rs)).toFixed(1));

  // Realized 20d annualized volatility
  const returns: number[] = [];
  for (let i = Math.max(1, n - 20); i < n; i++) {
    if (closes[i - 1] > 0) {
      returns.push((closes[i] - closes[i - 1]) / closes[i - 1]);
    }
  }
  const meanRet = returns.reduce((a, b) => a + b, 0) / Math.max(1, returns.length);
  const variance =
    returns.reduce((acc, r) => acc + Math.pow(r - meanRet, 2), 0) / Math.max(1, returns.length - 1);
  const realizedVol20d = Number((Math.sqrt(variance) * Math.sqrt(252) * 100).toFixed(2));

  const cluster = CLUSTER_PROFILES[clusterId] ?? CLUSTER_PROFILES[0];
  const dailySigma = Math.max(0.008, (realizedVol20d / 100) / Math.sqrt(252));
  const trendSlope = ma60 > 0 ? (ma20 - ma60) / ma60 : 0;

  // Cluster-RL adapts directional signal to cluster behavioral regime (momentum vs mean-reversion)
  const regimeFactor =
    clusterId === 1 || clusterId === 5
      ? -((latestClose - ma20) / Math.max(1, ma20)) * 0.35 // Mean-reversion emphasis
      : trendSlope * 0.28 + meanRet * 1.4; // Trend/momentum continuation

  const forecast: ForecastPoint[] = [];
  let clusterPrice = latestClose;
  let globalPrice = latestClose;

  for (let step = 1; step <= 5; step++) {
    const h = hashTicker(`${code}_f_${step}`);
    const clusterDailyDrift = Math.max(-0.025, Math.min(0.028, regimeFactor * 0.45 + (h - 0.45) * dailySigma * 0.55));
    const globalDailyDrift = Math.max(-0.02, Math.min(0.02, meanRet * 0.25 + (h - 0.5) * dailySigma * 0.9));

    clusterPrice = Number((clusterPrice * (1 + clusterDailyDrift)).toFixed(2));
    globalPrice = Number((globalPrice * (1 + globalDailyDrift)).toFixed(2));

    const bandWidth = clusterPrice * dailySigma * Math.sqrt(step) * 1.35;
    const expectedPct = ((clusterPrice - latestClose) / latestClose) * 100;
    const actionSignal: ForecastPoint['actionSignal'] =
      expectedPct > 1.2 ? '做多' : expectedPct < -0.8 ? '減碼觀望' : '逢低承接';

    forecast.push({
      step,
      label: `T+${step}`,
      clusterRLPrice: clusterPrice,
      globalRLPrice: globalPrice,
      upperBound: Number((clusterPrice + bandWidth).toFixed(2)),
      lowerBound: Number(Math.max(0.1, clusterPrice - bandWidth).toFixed(2)),
      actionSignal,
      confidencePct: Number(Math.max(52, cluster.clusterRL.directionalAccuracy - step * 1.1).toFixed(1)),
    });
  }

  return {
    forecast,
    technicalIndicators: {
      ma20,
      ma60,
      rsi14,
      realizedVol20d,
    },
  };
}

export async function getStockHistory(
  code: string,
  market: MarketType,
  anchorPrice: number,
  clusterId: number
): Promise<StockHistoryResponse> {
  const primarySuffix = market === 'TPEx' ? 'TWO' : 'TW';
  const secondarySuffix = market === 'TPEx' ? 'TW' : 'TWO';

  for (const suffix of [primarySuffix, secondarySuffix]) {
    try {
      const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(code)}.${suffix}?range=6mo&interval=1d`;
      const payload = await fetchJsonWithTimeout<YahooChartResponse>(url, 6500);
      const result = payload.chart?.result?.[0];
      const timestamps = result?.timestamp ?? [];
      const quote = result?.indicators?.quote?.[0];

      if (timestamps.length >= 20 && quote?.close) {
        const bars: HistoricalBar[] = [];
        for (let i = 0; i < timestamps.length; i++) {
          const close = quote.close[i];
          if (close == null || !Number.isFinite(close) || close <= 0) continue;
          const open = quote.open?.[i] ?? close;
          const high = quote.high?.[i] ?? close;
          const low = quote.low?.[i] ?? close;
          const volume = quote.volume?.[i] ?? 0;
          bars.push({
            date: new Date(timestamps[i] * 1000).toISOString().slice(0, 10),
            open: Number(open.toFixed(2)),
            high: Number(high.toFixed(2)),
            low: Number(low.toFixed(2)),
            close: Number(close.toFixed(2)),
            volume: Math.round(volume),
          });
        }

        if (bars.length >= 20) {
          const { forecast, technicalIndicators } = computeIndicatorsAndForecast(code, bars, clusterId);
          return {
            code,
            market: suffix === 'TWO' ? 'TPEx' : 'TWSE',
            historySource: 'live_yahoo_tw',
            bars: bars.slice(-90),
            forecast,
            technicalIndicators,
          };
        }
      }
    } catch {
      // Try next suffix or fallback
    }
  }

  // Fallback: reconstruct 90-day trajectory anchored strictly to the real current price & cluster volatility
  const cluster = CLUSTER_PROFILES[clusterId] ?? CLUSTER_PROFILES[0];
  const dailyVol = (cluster.centroid.annualVolPct / 100) / Math.sqrt(252);
  const bars: HistoricalBar[] = [];
  const totalDays = 90;
  const prices: number[] = new Array(totalDays).fill(anchorPrice);

  for (let i = totalDays - 2; i >= 0; i--) {
    const h = hashTicker(`${code}_hist_${i}`);
    const shock = (h - 0.49) * 2.2 * dailyVol;
    prices[i] = Number(Math.max(1, prices[i + 1] / (1 + shock)).toFixed(2));
  }

  const today = new Date();
  for (let i = 0; i < totalDays; i++) {
    const d = new Date(today);
    d.setDate(today.getDate() - (totalDays - 1 - i));
    const close = prices[i];
    const open = i > 0 ? prices[i - 1] : close;
    const h = hashTicker(`${code}_bar_${i}`);
    const high = Number((Math.max(open, close) * (1 + h * dailyVol * 0.9)).toFixed(2));
    const low = Number((Math.min(open, close) * (1 - (1 - h) * dailyVol * 0.9)).toFixed(2));
    bars.push({
      date: d.toISOString().slice(0, 10),
      open,
      high,
      low,
      close,
      volume: Math.round((1500 + h * 18000) * 1000),
    });
  }

  const { forecast, technicalIndicators } = computeIndicatorsAndForecast(code, bars, clusterId);
  return {
    code,
    market,
    historySource: 'cluster_regime_model',
    bars,
    forecast,
    technicalIndicators,
  };
}
