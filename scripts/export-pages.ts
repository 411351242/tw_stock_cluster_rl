import 'dotenv/config';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { GoogleGenAI, Type } from '@google/genai';
import {
  CLUSTERING_ALGORITHMS,
  CLUSTER_PROFILES,
  CrossFactorJobStatus,
  CrossFactorMatrixResult,
  DataSyncStatus,
  MarketUniverseResponse,
  NLPSummaryResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
  StockDecisionTraceResponse,
  StockTimeSeriesDetail,
  evaluateH1Verdict,
} from '../src/shared/quantModel.ts';
import {
  ensurePrioritySeedCached,
  getStockTimeSeriesDetail,
  getSyncStatus,
} from '../server/historyStore.ts';
import {
  getCrossFactorJobStatus,
  getLatestCrossFactorMatrix,
  getLatestExperimentResult,
  runRealClusterVsGammaExperiment,
  startCrossFactorMatrixJob,
  traceStockDecisions,
} from '../server/rlEngine.ts';
import { getMarketUniverse } from '../server/twseService.ts';
import type { ExportedReportSnapshot, ExportedStockTraceBundle } from '../src/report/types.ts';

const ROOT_DIR = process.cwd();
const DOCS_DIR = path.resolve(ROOT_DIR, 'docs');
const DATA_DIR = path.join(DOCS_DIR, 'data');
const SERIES_DIR = path.join(DATA_DIR, 'series');
const TRACES_DIR = path.join(DATA_DIR, 'traces');

const ARGS = new Set(process.argv.slice(2));
const EXPORT_ALL = ARGS.has('--all');
const SKIP_NLP = ARGS.has('--skip-nlp');
const DEFAULT_MAX_STOCK_FILES = 250;

const CANDIDATE_SERVER_URLS = Array.from(
  new Set(
    [
      process.env.EXPORT_SOURCE_URL,
      `http://127.0.0.1:${Number(process.env.PORT) || 3000}`,
      'http://127.0.0.1:3000',
    ]
      .filter((u): u is string => Boolean(u))
      .map((u) => u.replace(/\/+$/, ''))
  )
);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchJson<T>(url: string, init?: RequestInit, timeoutMs = 8000): Promise<T> {
  const res = await fetch(url, {
    ...init,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status} (${url}): ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

async function resolveLiveServerUrl(): Promise<string | null> {
  for (const baseUrl of CANDIDATE_SERVER_URLS) {
    try {
      const res = await fetch(`${baseUrl}/api/rl/latest`, {
        signal: AbortSignal.timeout(2000),
      });
      if (!res.ok) continue;
      const ct = res.headers.get('content-type') || '';
      if (!ct.includes('application/json')) continue;
      const data = (await res.json()) as Partial<RealExperimentResult> | null;
      if (data && Array.isArray(data.stockResults) && Array.isArray(data.clusters)) {
        return baseUrl;
      }
    } catch {
      // Try next candidate
    }
  }
  return null;
}

async function generateOfflineNlpSummary(
  ai: GoogleGenAI,
  experiment: RealExperimentResult,
  crossMatrix: CrossFactorMatrixResult | null,
  clusterId: number,
  tradeDate: string
): Promise<NLPSummaryResponse | null> {
  const cluster = experiment.clusters.find((c) => c.clusterId === clusterId);
  if (!cluster) return null;

  const archMeta = RL_ARCHITECTURES[experiment.config.rlArchitecture] ?? RL_ARCHITECTURES.TD_Q_LEARNING;
  const algoMeta =
    CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm] ??
    CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;
  const h1Test = evaluateH1Verdict(cluster.testMetrics, cluster.gammaOnClusterTest);
  const h1Reserve = evaluateH1Verdict(cluster.reserveMetrics, cluster.gammaOnClusterReserve);
  const bestFitRow = crossMatrix?.bestFitByCluster.find((b) => b.clusterId === cluster.clusterId);
  const crossInfoLine = bestFitRow
    ? `因子 C（交叉檢定）最適配架構：「${bestFitRow.bestArchName}」（測試夏普 ${bestFitRow.bestTestSharpe} vs 未分群之對照模型 ${bestFitRow.gammaBestSharpe}，Δ=${bestFitRow.bestSharpeAlpha >= 0 ? '+' : ''}${bestFitRow.bestSharpeAlpha}）。`
    : '';

  const safeMovers = cluster.representativeStocks
    .slice(0, 6)
    .map((s) => `${s.code} ${s.name}`)
    .join('、');

  const prompt = `請針對台股「因子 A（分群方法）× 因子 B（有無分群策略：分群獨立訓練模型 vs. 未分群之對照模型，H₁ 檢定）× 因子 C（強化學習架構）」之實測結果，產出精煉的繁體中文假說檢定歸納與引文：

研究群組與個股：${cluster.modelName} · ${cluster.label}（${cluster.memberCount} 檔個股，代表：${safeMovers}）
因子 A（分群方法）：${algoMeta.label}（K=${experiment.config.clustering.k}，距離 ${experiment.config.clustering.distanceMetric}，標準化 ${experiment.config.clustering.standardization}，動能視窗 ${experiment.config.clustering.momentumWindowDays}日），全市場 Silhouette=${experiment.clusteringDiagnostics.avgSilhouette}，本群組 Silhouette=${cluster.centroid.avgSilhouette}
因子 C（強化學習架構，群組 1～${experiment.config.clustering.k} 模型與未分群之對照模型相同）：${archMeta.fullName}（${archMeta.citationRef}）
訓練集（${experiment.config.trainPct}%）：${experiment.splitBoundaries.trainStart}~${experiment.splitBoundaries.trainEnd}，特徵均值：波動 ${cluster.centroid.annualVolPct}%、動能 ${cluster.centroid.momentum60dPct}%、回撤 ${cluster.centroid.maxDrawdownPct}%、R²=${cluster.centroid.trendR2}
因子 B 測試集檢定（${experiment.splitBoundaries.testStart}~${experiment.splitBoundaries.testEnd}）：${h1Test.label}｜${cluster.modelName}（夏普 ${cluster.testMetrics.sharpeRatio}、報酬 ${cluster.testMetrics.cumulativeReturnPct}%、準確率 ${cluster.testMetrics.directionalAccuracy}%、RMSE ${cluster.testMetrics.rmsePct}%）vs 未分群之對照模型（夏普 ${cluster.gammaOnClusterTest.sharpeRatio}、報酬 ${cluster.gammaOnClusterTest.cumulativeReturnPct}%、準確率 ${cluster.gammaOnClusterTest.directionalAccuracy}%、RMSE ${cluster.gammaOnClusterTest.rmsePct}%）
因子 B 保留集檢定（${experiment.splitBoundaries.reserveStart}~${experiment.splitBoundaries.reserveEnd}）：${h1Reserve.label}｜${cluster.modelName}（夏普 ${cluster.reserveMetrics.sharpeRatio}、報酬 ${cluster.reserveMetrics.cumulativeReturnPct}%）vs 未分群之對照模型（夏普 ${cluster.gammaOnClusterReserve.sharpeRatio}、報酬 ${cluster.gammaOnClusterReserve.cumulativeReturnPct}%）
${crossInfoLine}
基準日 ${tradeDate}

請回覆 JSON（嚴禁誇大或掩飾負向差值，停用「Gamma」或「號模型」等代號，請一律使用「群組 1～K 模型」「未分群之對照模型」「群組」「個股」）：
1. executiveSummary: 約 100~140 字，以 H₁ 假說檢定判決為主軸，直接說明在鎖定因子 A（${algoMeta.label}, K=${experiment.config.clustering.k}）與因子 C（${archMeta.shortName}）下，測試集與保留集 H₁（分群獨立訓練模型是否優於未分群之對照模型）的具體結論與三因子成因。不要寫冗餘前言。
2. regimeDrivers: 3 點簡潔歸因（依序對應因子 A 邊界結構、因子 B 策略權重差異、因子 C 架構適配性，每點 ≤ 35 字）。
3. riskNote: 1 句核心結構偏移或樣本外風險提醒（≤ 45 字）。
4. formattedCitationAPA: 標準 APA 第七版格式引文（含 ${algoMeta.label}、${archMeta.shortName} 及 ${tradeDate} TWSE/TPEx/Yahoo Finance 資料）。
5. formattedCitationIEEE: 同實驗標準 IEEE 格式引文。`;

  const response = await ai.models.generateContent({
    model: 'gemini-4-hydrogen',
    contents: prompt,
    config: {
      systemInstruction:
        '你是一位資深台股量化研究員，專注於「因子 A（分群方法）× 因子 B（有無分群策略 H₁）× 因子 C（強化學習架構）」三因子實證檢定。只輸出凝練、客觀、完全忠於傳入數據且詞彙統一（分群獨立訓練模型、未分群之對照模型、群組、個股）之繁體中文 JSON。',
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          executiveSummary: { type: Type.STRING },
          regimeDrivers: { type: Type.ARRAY, items: { type: Type.STRING } },
          riskNote: { type: Type.STRING },
          formattedCitationAPA: { type: Type.STRING },
          formattedCitationIEEE: { type: Type.STRING },
        },
        required: [
          'executiveSummary',
          'regimeDrivers',
          'riskNote',
          'formattedCitationAPA',
          'formattedCitationIEEE',
        ],
      },
    },
  });

  const rawText = (response.text ?? '').trim();
  if (!rawText) return null;
  const parsed = JSON.parse(rawText) as Omit<NLPSummaryResponse, 'clusterId' | 'generatedAt' | 'modelName'>;
  return {
    clusterId: cluster.clusterId,
    executiveSummary: parsed.executiveSummary,
    regimeDrivers: Array.isArray(parsed.regimeDrivers) ? parsed.regimeDrivers.slice(0, 4) : [],
    riskNote: parsed.riskNote,
    formattedCitationAPA: parsed.formattedCitationAPA,
    formattedCitationIEEE: parsed.formattedCitationIEEE,
    generatedAt: new Date().toISOString(),
    modelName: 'gemini-4-hydrogen',
  };
}

function buildPrioritizedCodes(experiment: RealExperimentResult, maxCount: number): string[] {
  const ordered: string[] = [];
  const seen = new Set<string>();
  const add = (code: string) => {
    const clean = String(code ?? '').trim().toUpperCase();
    if (!clean || seen.has(clean)) return;
    seen.add(clean);
    ordered.push(clean);
  };

  const rows = experiment.stockResults ?? [];
  for (const anchor of ['2330', '2317', '2454', '2308', '2881', '2882']) {
    if (rows.some((s) => s.code === anchor)) add(anchor);
  }
  for (const cluster of experiment.clusters) {
    for (const rep of cluster.representativeStocks) add(rep.code);
  }
  for (const row of rows) {
    add(row.code);
    if (ordered.length >= maxCount) break;
  }

  return ordered.slice(0, maxCount);
}

async function main() {
  console.log('[export-pages] 1/4 Building static viewer with vite.pages.config.ts...');
  execSync('npx vite build --config vite.pages.config.ts', {
    cwd: ROOT_DIR,
    stdio: 'inherit',
  });

  const builtReportHtml = path.join(DOCS_DIR, 'report.html');
  const indexHtml = path.join(DOCS_DIR, 'index.html');
  if (!fs.existsSync(builtReportHtml)) {
    throw new Error('Expected docs/report.html after vite build, but it was not created.');
  }
  fs.renameSync(builtReportHtml, indexHtml);
  fs.writeFileSync(path.join(DOCS_DIR, '.nojekyll'), '');

  fs.mkdirSync(SERIES_DIR, { recursive: true });
  fs.mkdirSync(TRACES_DIR, { recursive: true });

  const liveServerUrl = await resolveLiveServerUrl();
  console.log(
    `[export-pages] 2/4 Loading research state (${liveServerUrl ? `live server ${liveServerUrl}` : 'local disk cache / engine'})...`
  );

  let universe: MarketUniverseResponse;
  let syncStatus: DataSyncStatus;
  let experiment: RealExperimentResult;
  let crossMatrix: CrossFactorMatrixResult | null = null;

  if (liveServerUrl) {
    [universe, syncStatus, experiment] = await Promise.all([
      fetchJson<MarketUniverseResponse>(`${liveServerUrl}/api/market/universe`, undefined, 15000),
      fetchJson<DataSyncStatus>(`${liveServerUrl}/api/data/sync-status`, undefined, 15000),
      fetchJson<RealExperimentResult>(`${liveServerUrl}/api/rl/latest`, undefined, 30000),
    ]);

    let crossStatus = await fetchJson<CrossFactorJobStatus>(
      `${liveServerUrl}/api/rl/cross-matrix/status`
    );
    if (!crossStatus.result) {
      if (!crossStatus.running) {
        console.log('[export-pages] Starting cross-factor matrix on live server...');
        crossStatus = await fetchJson<CrossFactorJobStatus>(
          `${liveServerUrl}/api/rl/cross-matrix/start`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(experiment.config),
          }
        );
      }
      const deadline = Date.now() + 120_000;
      while (crossStatus.running && Date.now() < deadline) {
        await sleep(300);
        crossStatus = await fetchJson<CrossFactorJobStatus>(
          `${liveServerUrl}/api/rl/cross-matrix/status`
        );
      }
    }
    crossMatrix = crossStatus.result;
  } else {
    await ensurePrioritySeedCached();
    universe = await getMarketUniverse(false);
    syncStatus = await getSyncStatus(750);
    experiment = getLatestExperimentResult() ?? (await runRealClusterVsGammaExperiment());
    crossMatrix = getLatestCrossFactorMatrix();
    if (!crossMatrix) {
      console.log('[export-pages] Computing 4xK cross-factor matrix from cached history...');
      let status = await startCrossFactorMatrixJob(experiment.config);
      const deadline = Date.now() + 120_000;
      while (status.running && Date.now() < deadline) {
        await sleep(150);
        status = getCrossFactorJobStatus();
      }
      crossMatrix = status.result;
    }
  }

  const tradeDate = universe.meta.tradeDate || experiment.splitBoundaries.reserveEnd;
  const maxStocks = EXPORT_ALL ? Number.POSITIVE_INFINITY : DEFAULT_MAX_STOCK_FILES;
  const targetCodes = buildPrioritizedCodes(experiment, maxStocks);

  console.log(
    `[export-pages] 3/4 Exporting per-stock series & decision traces (${targetCodes.length} of ${experiment.stockResults.length} eligible stocks)...`
  );

  const availableSeriesCodes: string[] = [];
  const availableTraceCodes: string[] = [];

  for (let i = 0; i < targetCodes.length; i++) {
    const code = targetCodes[i];
    try {
      let detail: StockTimeSeriesDetail;
      let testTrace: StockDecisionTraceResponse;
      let reserveTrace: StockDecisionTraceResponse;

      if (liveServerUrl) {
        const { trainPct, testPct, minTradingDays } = experiment.config;
        [detail, testTrace, reserveTrace] = await Promise.all([
          fetchJson<StockTimeSeriesDetail>(
            `${liveServerUrl}/api/data/series/${encodeURIComponent(code)}?trainPct=${trainPct}&testPct=${testPct}&minTradingDays=${minTradingDays}`
          ),
          fetchJson<StockDecisionTraceResponse>(
            `${liveServerUrl}/api/rl/trace/${encodeURIComponent(code)}?split=TEST`
          ),
          fetchJson<StockDecisionTraceResponse>(
            `${liveServerUrl}/api/rl/trace/${encodeURIComponent(code)}?split=RESERVE`
          ),
        ]);
      } else {
        detail = await getStockTimeSeriesDetail(
          code,
          experiment.config.trainPct,
          experiment.config.testPct,
          experiment.config.minTradingDays
        );
        testTrace = await traceStockDecisions(code, 'TEST');
        reserveTrace = await traceStockDecisions(code, 'RESERVE');
      }

      fs.writeFileSync(path.join(SERIES_DIR, `${code}.json`), JSON.stringify(detail));
      availableSeriesCodes.push(code);

      const traceBundle: ExportedStockTraceBundle = {
        TEST: testTrace,
        RESERVE: reserveTrace,
      };
      fs.writeFileSync(path.join(TRACES_DIR, `${code}.json`), JSON.stringify(traceBundle));
      availableTraceCodes.push(code);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(`[export-pages] Skipped ${code}: ${msg}`);
    }
  }

  const nlpSummaries: Record<string, NLPSummaryResponse> = {};
  if (!SKIP_NLP && process.env.GEMINI_API_KEY) {
    console.log('[export-pages] Generating optional Gemini NLP summaries for clusters...');
    const ai = liveServerUrl
      ? null
      : new GoogleGenAI({
          apiKey: process.env.GEMINI_API_KEY,
          httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
        });

    for (const cluster of experiment.clusters) {
      try {
        if (liveServerUrl) {
          const summary = await fetchJson<NLPSummaryResponse>(
            `${liveServerUrl}/api/nlp/summarize`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ clusterId: cluster.clusterId, tradeDate }),
            },
            30000
          );
          nlpSummaries[String(cluster.clusterId)] = summary;
        } else if (ai) {
          const summary = await generateOfflineNlpSummary(
            ai,
            experiment,
            crossMatrix,
            cluster.clusterId,
            tradeDate
          );
          if (summary) nlpSummaries[String(cluster.clusterId)] = summary;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[export-pages] NLP summary skipped for cluster ${cluster.clusterId}: ${msg}`);
        break;
      }
    }
  } else {
    console.log('[export-pages] Skipping Gemini NLP pre-generation (no GEMINI_API_KEY or --skip-nlp).');
  }

  const normalizedUniverse: MarketUniverseResponse = {
    ...universe,
    clusters: CLUSTER_PROFILES,
  };

  const snapshot: ExportedReportSnapshot = {
    schemaVersion: 1,
    exportedAt: new Date().toISOString(),
    tradeDate,
    universe: normalizedUniverse,
    syncStatus,
    experiment,
    crossMatrix,
    nlpSummaries,
    availableSeriesCodes,
    availableTraceCodes,
  };

  const snapshotPath = path.join(DATA_DIR, 'snapshot.json');
  fs.writeFileSync(snapshotPath, JSON.stringify(snapshot));

  const snapshotMb = (fs.statSync(snapshotPath).size / (1024 * 1024)).toFixed(2);
  console.log('[export-pages] 4/4 Export complete!');
  console.log(`  - Entry HTML: ${path.relative(ROOT_DIR, indexHtml)}`);
  console.log(`  - Snapshot:   ${path.relative(ROOT_DIR, snapshotPath)} (${snapshotMb} MB)`);
  console.log(`  - Series:     ${availableSeriesCodes.length} files in docs/data/series/`);
  console.log(`  - Traces:     ${availableTraceCodes.length} files in docs/data/traces/`);
  console.log(`  - NLP cache:  ${Object.keys(nlpSummaries).length} cluster summaries`);
}

main().catch((err) => {
  console.error('[export-pages] Failed:', err);
  process.exit(1);
});
