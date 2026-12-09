import 'dotenv/config';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import {
  CLUSTER_PROFILES,
  CrossFactorJobStatus,
  CrossFactorMatrixResult,
  DataSyncStatus,
  MarketUniverseResponse,
  NLPSummaryResponse,
  RealExperimentResult,
  StockDecisionTraceResponse,
  StockTimeSeriesDetail,
  StockTrainingProfileResponse,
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
  getStockTrainingProfile,
  runRealClusterVsGammaExperiment,
  startCrossFactorMatrixJob,
  traceStockDecisions,
} from '../server/rlEngine.ts';
import { summarizeClusterWithGeminiRetry } from '../server/geminiService.ts';
import {
  computeExperimentConfigHash,
  getCachedNlpSummariesForRun,
} from '../server/settingsStore.ts';
import { getMarketUniverse } from '../server/twseService.ts';
import type { ExportedReportSnapshot, ExportedStockTraceBundle } from '../src/report/types.ts';

const ROOT_DIR = process.cwd();
const DOCS_DIR = path.resolve(ROOT_DIR, 'docs');
const DATA_DIR = path.join(DOCS_DIR, 'data');
const SERIES_DIR = path.join(DATA_DIR, 'series');
const TRACES_DIR = path.join(DATA_DIR, 'traces');
const TRAINING_DIR = path.join(DATA_DIR, 'training');

const ARGS = new Set(process.argv.slice(2));
const EXPORT_ALL = ARGS.has('--all');
const SKIP_NLP = ARGS.has('--skip-nlp');
const DEFAULT_MAX_STOCK_FILES = 250;
const DEFAULT_MAX_TRAINING_FILES = 40;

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
        signal: AbortSignal.timeout(5000),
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

  fs.rmSync(SERIES_DIR, { recursive: true, force: true });
  fs.rmSync(TRACES_DIR, { recursive: true, force: true });
  fs.rmSync(TRAINING_DIR, { recursive: true, force: true });
  fs.mkdirSync(SERIES_DIR, { recursive: true });
  fs.mkdirSync(TRACES_DIR, { recursive: true });
  fs.mkdirSync(TRAINING_DIR, { recursive: true });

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
      `${liveServerUrl}/api/rl/cross-matrix/status`,
      undefined,
      60_000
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
          },
          60_000
        );
      }
      const deadline = Date.now() + 240_000;
      while (crossStatus.running && Date.now() < deadline) {
        await sleep(500);
        crossStatus = await fetchJson<CrossFactorJobStatus>(
          `${liveServerUrl}/api/rl/cross-matrix/status`,
          undefined,
          60_000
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
    `[export-pages] 3/4 Exporting per-stock series, decision traces & training profiles (${targetCodes.length} of ${experiment.stockResults.length} eligible stocks)...`
  );

  const availableSeriesCodes: string[] = [];
  const availableTraceCodes: string[] = [];
  const availableTrainingCodes: string[] = [];

  const maxTrainingStocks = EXPORT_ALL
    ? Number.POSITIVE_INFINITY
    : DEFAULT_MAX_TRAINING_FILES;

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

      if (availableTrainingCodes.length < maxTrainingStocks) {
        try {
          const trainingProfile = liveServerUrl
            ? await fetchJson<StockTrainingProfileResponse>(
                `${liveServerUrl}/api/rl/stock-training/${encodeURIComponent(code)}`,
                undefined,
                30_000
              )
            : await getStockTrainingProfile(code);
          fs.writeFileSync(
            path.join(TRAINING_DIR, `${code}.json`),
            JSON.stringify(trainingProfile)
          );
          availableTrainingCodes.push(code);
        } catch (trainErr) {
          const msg = trainErr instanceof Error ? trainErr.message : String(trainErr);
          console.warn(`[export-pages] Training profile skipped for ${code}: ${msg}`);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(`[export-pages] Skipped ${code}: ${msg}`);
    }
  }

  const configHash = computeExperimentConfigHash(experiment.config);
  const nlpSummaries: Record<string, NLPSummaryResponse> = {
    ...getCachedNlpSummariesForRun(experiment.runId, configHash),
  };

  if (!SKIP_NLP && process.env.GEMINI_API_KEY) {
    console.log('[export-pages] Generating/hydrating Gemini NLP summaries for clusters...');
    for (const cluster of experiment.clusters) {
      const key = String(cluster.clusterId);
      if (nlpSummaries[key]) continue;
      try {
        if (liveServerUrl) {
          const summary = await fetchJson<NLPSummaryResponse>(
            `${liveServerUrl}/api/nlp/summarize`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ clusterId: cluster.clusterId, tradeDate }),
            },
            60000
          );
          nlpSummaries[key] = summary;
        } else {
          const summary = await summarizeClusterWithGeminiRetry({
            experiment,
            clusterId: cluster.clusterId,
            crossMatrix,
            tradeDate,
          });
          nlpSummaries[key] = summary;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[export-pages] NLP summary skipped for cluster ${cluster.clusterId}: ${msg}`);
      }
    }
  } else {
    console.log('[export-pages] Skipping fresh Gemini NLP calls (--skip-nlp or no key); preserved cached summaries.');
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
    availableTrainingCodes,
  };

  const snapshotPath = path.join(DATA_DIR, 'snapshot.json');
  fs.writeFileSync(snapshotPath, JSON.stringify(snapshot));

  const snapshotMb = (fs.statSync(snapshotPath).size / (1024 * 1024)).toFixed(2);
  console.log('[export-pages] 4/4 Export complete!');
  console.log(`  - Entry HTML: ${path.relative(ROOT_DIR, indexHtml)}`);
  console.log(`  - Snapshot:   ${path.relative(ROOT_DIR, snapshotPath)} (${snapshotMb} MB)`);
  console.log(`  - Series:     ${availableSeriesCodes.length} files in docs/data/series/`);
  console.log(`  - Traces:     ${availableTraceCodes.length} files in docs/data/traces/`);
  console.log(`  - Training:   ${availableTrainingCodes.length} files in docs/data/training/`);
  console.log(`  - NLP cache:  ${Object.keys(nlpSummaries).length} cluster summaries`);
}

main().catch((err) => {
  console.error('[export-pages] Failed:', err);
  process.exit(1);
});
