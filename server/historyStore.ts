import fs from 'fs';
import path from 'path';
import {
  DataSyncStatus,
  HistoricalBar,
  MarketType,
  ProcessedFeatureRow,
  SplitSegment,
  StockTimeSeriesDetail,
  TWSE_INDUSTRY_MAP,
} from '../src/shared/quantModel.ts';

export interface CompanyRosterItem {
  code: string;
  name: string;
  market: MarketType;
  sector: string;
  listingDate: string;
  incorporationDate: string;
}

export interface CachedTickerRecord {
  code: string;
  name: string;
  market: MarketType;
  sector: string;
  listingDate: string;
  incorporationDate: string;
  fetchedAt: string;
  bars: HistoricalBar[];
}

const CACHE_DIR = path.resolve(process.cwd(), '.cache', 'tw-history');
const ROSTER_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'tw-roster-latest.json');
const MAX_CACHE_AGE_MS = 24 * 60 * 60 * 1000;

export function getExpectedLatestTaipeiTradingDate(): string {
  // Convert current UTC time to Asia/Taipei (UTC+8)
  const taipeiNow = new Date(Date.now() + 8 * 60 * 60 * 1000);
  const hour = taipeiNow.getUTCHours();
  const min = taipeiNow.getUTCMinutes();
  // Before 14:00 TST, latest completed daily close is previous trading day
  if (hour < 14 || (hour === 14 && min < 0)) {
    taipeiNow.setUTCDate(taipeiNow.getUTCDate() - 1);
  }
  // Roll back past Saturday (6) / Sunday (0)
  while (taipeiNow.getUTCDay() === 0 || taipeiNow.getUTCDay() === 6) {
    taipeiNow.setUTCDate(taipeiNow.getUTCDate() - 1);
  }
  return taipeiNow.toISOString().slice(0, 10);
}

function ensureCacheDir(): void {
  if (!fs.existsSync(CACHE_DIR)) {
    fs.mkdirSync(CACHE_DIR, { recursive: true });
  }
}

function getSafeCachePath(code: string): string {
  const clean = String(code ?? '').trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(clean)) {
    throw new Error(`Invalid ticker code: ${clean}`);
  }
  const resolved = path.resolve(CACHE_DIR, `${clean}.json`);
  if (!resolved.startsWith(CACHE_DIR + path.sep)) {
    throw new Error('Invalid cache file path');
  }
  return resolved;
}

function formatDateYmd(raw: string | undefined): string {
  if (!raw) return '';
  const digits = String(raw).replace(/\D/g, '');
  if (digits.length === 8) {
    return `${digits.slice(0, 4)}-${digits.slice(4, 6)}-${digits.slice(6, 8)}`;
  }
  if (digits.length === 7) {
    const yr = Number(digits.slice(0, 3)) + 1911;
    return `${yr}-${digits.slice(3, 5)}-${digits.slice(5, 7)}`;
  }
  return '';
}

async function fetchJsonWithTimeout<T>(url: string, timeoutMs = 8500): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; TW-ClusterRL-Research/1.0)',
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

interface TwseInfoRaw {
  公司代號?: string;
  公司簡稱?: string;
  產業別?: string;
  上市日期?: string;
  成立日期?: string;
}

interface TpexInfoRaw {
  SecuritiesCompanyCode?: string;
  CompanyAbbreviation?: string;
  CompanyName?: string;
  SecuritiesIndustryCode?: string;
  DateOfListing?: string;
  DateOfIncorporation?: string;
}

interface TwseDayRaw {
  Code?: string;
  Name?: string;
}

interface TpexQuoteRaw {
  SecuritiesCompanyCode?: string;
  CompanyName?: string;
}

// Priority cross-sector seed list (96 real TWSE + TPEx companies across all industries + recent IPOs for exclusion verification)
const PRIORITY_SEED_CODES = [
  '2330', '2454', '2317', '2382', '3231', '3711', '6669', '5274', '3661', '3017',
  '2303', '2379', '3443', '2408', '2357', '2376', '2327', '2377', '2353', '4938',
  '2881', '2882', '2891', '5880', '2886', '2884', '2885', '2892', '2880', '2883',
  '2890', '2412', '3045', '4904', '1216', '1210', '2603', '2609', '2615', '2618',
  '2610', '2002', '2014', '1301', '1303', '1326', '6505', '1519', '1513', '1504',
  '2049', '1605', '6446', '6472', '3293', '8069', '4174', '6547', '4966', '3529',
  '4743', '1795', '6491', '3105', '5347', '8299', '6147', '3260', '5483', '6121',
  '6274', '2308', '2345', '3034', '2395', '6488', '2301', '3044', '2404', '3008',
  '2324', '2356', '3702', '2347', '6239', '2449', '2912', '9910', '9921', '2542',
  '5522', '9904', '1402', '1101', '1102', '8454', '5904', '2727', '1476', '1477',
  // Newer listings / IPOs to validate minimum-trading-days exclusion filter
  '6919', '6862', '6906', '7722', '6937', '6962',
];

let rosterCache: { items: CompanyRosterItem[]; expiresAt: number } | null = null;
const memorySeriesCache = new Map<string, CachedTickerRecord>();
let syncRunning = false;
let syncAbortRequested = false;
let currentBatchTicker = '';
let failedCodesSet = new Set<string>();
let lastUpdatedAt = new Date().toISOString();

function loadDiskCacheIntoMemory(): void {
  ensureCacheDir();
  if (memorySeriesCache.size > 0) return;
  try {
    const files = fs.readdirSync(CACHE_DIR);
    for (const file of files) {
      if (!file.endsWith('.json')) continue;
      const code = file.replace('.json', '');
      if (!/^[0-9A-Z]{4,6}$/.test(code)) continue;
      try {
        const raw = fs.readFileSync(path.join(CACHE_DIR, file), 'utf8');
        const parsed = JSON.parse(raw) as CachedTickerRecord;
        if (parsed && Array.isArray(parsed.bars) && parsed.bars.length > 0) {
          memorySeriesCache.set(code, parsed);
        }
      } catch {
        // Ignore corrupted individual cache file
      }
    }
  } catch {
    // Ignore read error
  }
}

function loadRosterFromDisk(): CompanyRosterItem[] | null {
  try {
    if (!fs.existsSync(ROSTER_CACHE_FILE)) return null;
    const raw = fs.readFileSync(ROSTER_CACHE_FILE, 'utf8');
    const parsed = JSON.parse(raw) as { savedAt?: string; items?: CompanyRosterItem[] };
    if (parsed && Array.isArray(parsed.items) && parsed.items.length > 0) {
      return parsed.items;
    }
  } catch {
    // Ignore corrupted roster cache
  }
  return null;
}

function saveRosterToDisk(items: CompanyRosterItem[]): void {
  try {
    const dir = path.dirname(ROSTER_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(
      ROSTER_CACHE_FILE,
      JSON.stringify({ savedAt: new Date().toISOString(), items })
    );
  } catch {
    // Non-fatal disk write error
  }
}

export async function getFullCompanyRoster(forceRefresh = false): Promise<CompanyRosterItem[]> {
  const now = Date.now();
  if (!forceRefresh && rosterCache && rosterCache.items.length > 0) {
    return rosterCache.items;
  }

  if (!forceRefresh) {
    const diskItems = loadRosterFromDisk();
    if (diskItems && diskItems.length > 0) {
      rosterCache = { items: diskItems, expiresAt: now + 24 * 60 * 60 * 1000 };
      return diskItems;
    }
  }

  const [twseInfoRes, tpexInfoRes, twseDayRes, tpexQuoteRes] = await Promise.allSettled([
    fetchJsonWithTimeout<TwseInfoRaw[]>('https://openapi.twse.com.tw/v1/opendata/t187ap03_L'),
    fetchJsonWithTimeout<TpexInfoRaw[]>('https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O'),
    fetchJsonWithTimeout<TwseDayRaw[]>('https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL'),
    fetchJsonWithTimeout<TpexQuoteRaw[]>('https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes'),
  ]);

  const map = new Map<string, CompanyRosterItem>();

  if (twseInfoRes.status === 'fulfilled' && Array.isArray(twseInfoRes.value)) {
    for (const row of twseInfoRes.value) {
      const code = String(row.公司代號 ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code)) continue;
      const ind = String(row.產業別 ?? '').trim().padStart(2, '0');
      map.set(code, {
        code,
        name: String(row.公司簡稱 ?? code).trim(),
        market: 'TWSE',
        sector: TWSE_INDUSTRY_MAP[ind] ?? '上市一般產業',
        listingDate: formatDateYmd(row.上市日期),
        incorporationDate: formatDateYmd(row.成立日期),
      });
    }
  }

  if (tpexInfoRes.status === 'fulfilled' && Array.isArray(tpexInfoRes.value)) {
    for (const row of tpexInfoRes.value) {
      const code = String(row.SecuritiesCompanyCode ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code)) continue;
      const ind = String(row.SecuritiesIndustryCode ?? '').trim().padStart(2, '0');
      map.set(code, {
        code,
        name: String(row.CompanyAbbreviation ?? row.CompanyName ?? code).trim(),
        market: 'TPEx',
        sector: TWSE_INDUSTRY_MAP[ind] ?? '上櫃成長產業',
        listingDate: formatDateYmd(row.DateOfListing),
        incorporationDate: formatDateYmd(row.DateOfIncorporation),
      });
    }
  }

  // Merge any trading tickers not in info tables
  if (twseDayRes.status === 'fulfilled' && Array.isArray(twseDayRes.value)) {
    for (const row of twseDayRes.value) {
      const code = String(row.Code ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code) || map.has(code)) continue;
      map.set(code, {
        code,
        name: String(row.Name ?? code).trim(),
        market: 'TWSE',
        sector: '上市一般產業',
        listingDate: '',
        incorporationDate: '',
      });
    }
  }

  if (tpexQuoteRes.status === 'fulfilled' && Array.isArray(tpexQuoteRes.value)) {
    for (const row of tpexQuoteRes.value) {
      const code = String(row.SecuritiesCompanyCode ?? '').trim();
      if (!/^[1-9][0-9]{3}$/.test(code) || map.has(code)) continue;
      map.set(code, {
        code,
        name: String(row.CompanyName ?? code).trim(),
        market: 'TPEx',
        sector: '上櫃成長產業',
        listingDate: '',
        incorporationDate: '',
      });
    }
  }

  const items = Array.from(map.values());
  if (items.length > 0) {
    rosterCache = { items, expiresAt: now + 24 * 60 * 60 * 1000 };
    saveRosterToDisk(items);
  }
  return items;
}

interface YahooChartJson {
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

export async function fetchFiveYearBarsFromYahoo(
  code: string,
  market: MarketType
): Promise<HistoricalBar[]> {
  const cleanCode = String(code).trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(cleanCode)) {
    throw new Error('無效代號');
  }

  const primary = market === 'TPEx' ? 'TWO' : 'TW';
  const secondary = market === 'TPEx' ? 'TW' : 'TWO';

  for (const suffix of [primary, secondary]) {
    try {
      const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(cleanCode)}.${suffix}?range=5y&interval=1d`;
      const payload = await fetchJsonWithTimeout<YahooChartJson>(url, 7000);
      const res = payload.chart?.result?.[0];
      const ts = res?.timestamp ?? [];
      const q = res?.indicators?.quote?.[0];
      if (!q?.close || ts.length < 5) continue;

      const bars: HistoricalBar[] = [];
      for (let i = 0; i < ts.length; i++) {
        const close = q.close[i];
        if (close == null || !Number.isFinite(close) || close <= 0) continue;
        const open = q.open?.[i] ?? close;
        const high = q.high?.[i] ?? close;
        const low = q.low?.[i] ?? close;
        const volume = q.volume?.[i] ?? 0;
        bars.push({
          date: new Date(ts[i] * 1000).toISOString().slice(0, 10),
          open: Number(open.toFixed(2)),
          high: Number(high.toFixed(2)),
          low: Number(low.toFixed(2)),
          close: Number(close.toFixed(2)),
          volume: Math.max(0, Math.round(volume)),
        });
      }

      if (bars.length > 0) {
        return bars;
      }
    } catch {
      // Try fallback suffix
    }
  }

  return [];
}

export async function ensureTickerCached(item: CompanyRosterItem, force = false): Promise<CachedTickerRecord | null> {
  loadDiskCacheIntoMemory();
  const existing = memorySeriesCache.get(item.code);
  const expectedDate = getExpectedLatestTaipeiTradingDate();
  const lastBarDate = existing?.bars[existing.bars.length - 1]?.date ?? '';
  if (
    !force &&
    existing &&
    existing.bars.length > 0 &&
    (lastBarDate >= expectedDate ||
      Date.now() - new Date(existing.fetchedAt).getTime() < MAX_CACHE_AGE_MS)
  ) {
    return existing;
  }

  const bars = await fetchFiveYearBarsFromYahoo(item.code, item.market);
  if (bars.length === 0) {
    failedCodesSet.add(item.code);
    return existing ?? null;
  }

  const record: CachedTickerRecord = {
    code: item.code,
    name: item.name,
    market: item.market,
    sector: item.sector,
    listingDate: item.listingDate,
    incorporationDate: item.incorporationDate,
    fetchedAt: new Date().toISOString(),
    bars,
  };

  memorySeriesCache.set(item.code, record);
  failedCodesSet.delete(item.code);
  lastUpdatedAt = record.fetchedAt;

  try {
    ensureCacheDir();
    fs.writeFileSync(getSafeCachePath(item.code), JSON.stringify(record));
  } catch {
    // Non-fatal disk write error
  }
  return record;
}

async function runBatchQueue(items: CompanyRosterItem[], concurrency = 6): Promise<void> {
  for (let i = 0; i < items.length; i += concurrency) {
    if (syncAbortRequested) break;
    const batch = items.slice(i, i + concurrency);
    currentBatchTicker = batch.map((b) => b.code).join(', ');
    await Promise.allSettled(batch.map((item) => ensureTickerCached(item)));
    if (i + concurrency < items.length && !syncAbortRequested) {
      await new Promise((r) => setTimeout(r, 220));
    }
  }
}

export async function ensurePrioritySeedCached(): Promise<void> {
  loadDiskCacheIntoMemory();
  if (memorySeriesCache.size >= 75) return;

  const roster = await getFullCompanyRoster();
  const byCode = new Map(roster.map((r) => [r.code, r]));
  const targets: CompanyRosterItem[] = [];

  for (const code of PRIORITY_SEED_CODES) {
    const item = byCode.get(code);
    if (item && !memorySeriesCache.has(code)) {
      targets.push(item);
    }
  }

  if (targets.length > 0) {
    await runBatchQueue(targets, 8);
  }
}

export async function startFullMarketSync(): Promise<{ started: boolean; message: string }> {
  loadDiskCacheIntoMemory();
  if (syncRunning) {
    return { started: false, message: '背景批次抓取已在執行中' };
  }

  syncRunning = true;
  syncAbortRequested = false;
  failedCodesSet.clear();

  // Run asynchronously in background, skipping tickers already cached on disk
  (async () => {
    try {
      const roster = await getFullCompanyRoster();
      const prioritySet = new Set(PRIORITY_SEED_CODES);
      const pending = roster.filter((r) => !memorySeriesCache.has(r.code));
      if (pending.length === 0) return;
      pending.sort((a, b) => Number(prioritySet.has(b.code)) - Number(prioritySet.has(a.code)));
      await runBatchQueue(pending, 6);
    } finally {
      syncRunning = false;
      currentBatchTicker = '';
    }
  })();

  return { started: true, message: '已啟動全市場五年期日線背景接續抓取' };
}

export function pauseFullMarketSync(): void {
  syncAbortRequested = true;
  syncRunning = false;
  currentBatchTicker = '';
}

export async function getSyncStatus(minTradingDays = 750): Promise<DataSyncStatus> {
  loadDiskCacheIntoMemory();
  const roster = await getFullCompanyRoster().catch(() => []);
  const records = Array.from(memorySeriesCache.values());

  let eligibleCount = 0;
  let excludedNewCount = 0;
  for (const rec of records) {
    if (rec.bars.length >= minTradingDays) eligibleCount++;
    else excludedNewCount++;
  }

  const cachedCodes = records
    .map((r) => ({
      code: r.code,
      name: r.name,
      market: r.market,
      sector: r.sector,
      barCount: r.bars.length,
      listingDate: r.listingDate || r.bars[0]?.date || '',
    }))
    .sort((a, b) => a.code.localeCompare(b.code));

  return {
    running: syncRunning,
    totalUniverse: roster.length || records.length,
    cachedCount: records.length,
    eligibleCount,
    excludedNewCount,
    failedCount: failedCodesSet.size,
    currentBatchTicker,
    lastUpdatedAt,
    cachedCodes,
  };
}

export function getAllCachedSeries(): CachedTickerRecord[] {
  loadDiskCacheIntoMemory();
  return Array.from(memorySeriesCache.values());
}

export function computeCausalProcessedRows(
  bars: HistoricalBar[],
  trainEndDate: string,
  testEndDate: string
): ProcessedFeatureRow[] {
  const rows: ProcessedFeatureRow[] = [];
  let avgGain = 0;
  let avgLoss = 0;

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const prev = i > 0 ? bars[i - 1].close : b.close;
    const diff = b.close - prev;
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;

    if (i > 0 && i <= 14) {
      avgGain += gain / 14;
      avgLoss += loss / 14;
    } else if (i > 14) {
      avgGain = (avgGain * 13 + gain) / 14;
      avgLoss = (avgLoss * 13 + loss) / 14;
    }

    const rsi14 =
      i < 14 ? 50 : avgLoss === 0 ? 100 : Number((100 - 100 / (1 + avgGain / avgLoss)).toFixed(1));

    const ret1dPct = i > 0 && prev > 0 ? ((b.close - prev) / prev) * 100 : 0;
    const close5 = i >= 5 ? bars[i - 5].close : bars[0].close;
    const close20 = i >= 20 ? bars[i - 20].close : bars[0].close;
    const ret5dPct = close5 > 0 ? ((b.close - close5) / close5) * 100 : 0;
    const ret20dPct = close20 > 0 ? ((b.close - close20) / close20) * 100 : 0;

    // Rolling 20d realized volatility & MA20 strictly causal up to i
    const start20 = Math.max(0, i - 19);
    const window20 = bars.slice(start20, i + 1);
    const ma20 = window20.reduce((s, x) => s + x.close, 0) / window20.length;
    const maVol20 = window20.reduce((s, x) => s + x.volume, 0) / window20.length;
    const ma20GapPct = ma20 > 0 ? ((b.close - ma20) / ma20) * 100 : 0;
    const volumeRatio = maVol20 > 0 ? b.volume / maVol20 : 1;

    const rets20: number[] = [];
    for (let j = Math.max(1, i - 19); j <= i; j++) {
      const p0 = bars[j - 1].close;
      if (p0 > 0) rets20.push((bars[j].close - p0) / p0);
    }
    const meanR = rets20.reduce((a, c) => a + c, 0) / Math.max(1, rets20.length);
    const varR =
      rets20.reduce((a, c) => a + (c - meanR) ** 2, 0) / Math.max(1, rets20.length - 1);
    const vol20dPct = Math.sqrt(varR) * Math.sqrt(252) * 100;

    let split: SplitSegment = 'TRAIN';
    if (b.date > testEndDate) split = 'RESERVE';
    else if (b.date > trainEndDate) split = 'TEST';

    rows.push({
      date: b.date,
      split,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
      volume: b.volume,
      ret1dPct: Number(ret1dPct.toFixed(2)),
      ret5dPct: Number(ret5dPct.toFixed(2)),
      ret20dPct: Number(ret20dPct.toFixed(2)),
      vol20dPct: Number(vol20dPct.toFixed(2)),
      ma20GapPct: Number(ma20GapPct.toFixed(2)),
      rsi14,
      volumeRatio: Number(volumeRatio.toFixed(2)),
    });
  }

  return rows;
}

export async function getStockTimeSeriesDetail(
  code: string,
  trainPct = 60,
  testPct = 25,
  minTradingDays = 750
): Promise<StockTimeSeriesDetail> {
  loadDiskCacheIntoMemory();
  const cleanCode = String(code).trim().toUpperCase();
  const roster = await getFullCompanyRoster().catch(() => []);
  const rosterItem = roster.find((r) => r.code === cleanCode) ?? {
    code: cleanCode,
    name: cleanCode,
    market: 'TWSE' as MarketType,
    sector: '未分類',
    listingDate: '',
    incorporationDate: '',
  };

  const cached = await ensureTickerCached(rosterItem);
  if (!cached || cached.bars.length === 0) {
    throw new Error(`無法取得 ${cleanCode} 的歷史日線資料`);
  }

  const bars = cached.bars;
  const n = bars.length;
  const trainIdx = Math.max(30, Math.min(n - 2, Math.floor(n * (trainPct / 100))));
  const testIdx = Math.max(trainIdx + 1, Math.min(n - 1, Math.floor(n * ((trainPct + testPct) / 100))));

  const trainEndDate = bars[trainIdx - 1].date;
  const testEndDate = bars[testIdx - 1].date;

  const processedRows = computeCausalProcessedRows(bars, trainEndDate, testEndDate);
  const eligible = bars.length >= minTradingDays;
  const excludeReason = eligible
    ? undefined
    : `歷史有效交易日僅 ${bars.length} 日（低於門檻 ${minTradingDays} 日，屬新掛牌或資料不足企業）`;

  return {
    code: cached.code,
    name: cached.name,
    market: cached.market,
    sector: cached.sector,
    listingDate: cached.listingDate || bars[0].date,
    incorporationDate: cached.incorporationDate || '',
    eligible,
    excludeReason,
    rawBars: bars,
    processedRows,
    splitSummary: {
      trainCount: processedRows.filter((r) => r.split === 'TRAIN').length,
      testCount: processedRows.filter((r) => r.split === 'TEST').length,
      reserveCount: processedRows.filter((r) => r.split === 'RESERVE').length,
    },
  };
}
