import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  MarketType,
  RL_ARCHITECTURES,
  areClusteringConfigsEqual,
} from './src/shared/quantModel.ts';
import {
  checkMarketFreshness,
  getMarketUniverse,
  getStockHistory,
} from './server/twseService.ts';
import {
  ensurePrioritySeedCached,
  getStockTimeSeriesDetail,
  getSyncStatus,
  pauseFullMarketSync,
  startFullMarketSync,
} from './server/historyStore.ts';
import {
  getCrossFactorJobStatus,
  getLatestCrossFactorMatrix,
  getLatestExperimentResult,
  getStockTrainingProfile,
  invalidateCrossFactorMatrixCache,
  runClusteringDiagnosticsOnly,
  runRealClusterVsGammaExperiment,
  startCrossFactorMatrixJob,
  traceStockDecisions,
} from './server/rlEngine.ts';
import { GeminiServiceError, summarizeClusterWithGeminiRetry } from './server/geminiService.ts';
import {
  computeExperimentConfigHash,
  getCachedNlpSummariesForRun,
  invalidateStaleNlpCache,
  loadUserSettings,
  saveUserSettings,
} from './server/settingsStore.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolveServerPort(): number {
  const portFlagIdx = process.argv.indexOf('--port');
  if (portFlagIdx !== -1 && process.argv[portFlagIdx + 1]) {
    const parsed = Number(process.argv[portFlagIdx + 1]);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return Number(process.env.PORT) || 3000;
}

const app = express();
const PORT = resolveServerPort();

app.use(express.json({ limit: '512kb' }));

// Persistent user clustering & RL settings endpoints
app.get('/api/settings', (_req, res) => {
  res.json(loadUserSettings());
});

app.post('/api/settings', (req, res) => {
  try {
    const body = req.body ?? {};
    const prev = loadUserSettings();
    const saved = saveUserSettings({
      clusteringConfig: body.clusteringConfig ?? body.clustering,
      rlHyperparams: body.rlHyperparams,
      updatedAt: body.updatedAt,
    });
    if (!areClusteringConfigsEqual(prev.clusteringConfig, saved.clusteringConfig)) {
      invalidateCrossFactorMatrixCache();
      invalidateStaleNlpCache();
    }
    res.json(saved);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法儲存研究參數設定';
    res.status(400).json({ error: message });
  }
});

// Fetch merged TWSE + TPEx universe with cluster assignments (disk-cached, refreshes only on forceRefresh)
app.get('/api/market/universe', async (req, res) => {
  try {
    const forceRefresh = req.query.refresh === '1';
    const data = await getMarketUniverse(forceRefresh);
    res.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法取得台股上市櫃即時行情';
    res.status(500).json({ error: message, upstreamStatus: 502 });
  }
});

// Lightweight daily closing-date check (compares disk cache tradeDate vs TWSE latest date)
app.get('/api/market/check-freshness', async (_req, res) => {
  try {
    const freshness = await checkMarketFreshness();
    res.json(freshness);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法檢查交易所最新交易日';
    res.status(500).json({ error: message, upstreamStatus: 502 });
  }
});

// Fetch 90-day historical bars + 5-day RL forecast for a specific ticker
app.get('/api/market/history/:code', async (req, res) => {
  const rawCode = String(req.params.code ?? '').trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(rawCode)) {
    res.status(400).json({ error: '無效的台股證券代號格式' });
    return;
  }

  const rawMarket = req.query.market === 'TPEx' ? 'TPEx' : 'TWSE';
  const market: MarketType = rawMarket;
  const anchorPrice = Math.max(0.1, Number(req.query.price) || 100);
  const clusterId = Math.min(5, Math.max(0, Number(req.query.clusterId) || 0));

  try {
    const history = await getStockHistory(rawCode, market, anchorPrice, clusterId);
    res.json(history);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法取得個股歷史線圖';
    res.status(500).json({ error: message, upstreamStatus: 502 });
  }
});

// Fetch pre-cached Gemini summaries matching the current experiment runId & config
app.get('/api/nlp/cached', (_req, res) => {
  const experiment = getLatestExperimentResult();
  if (!experiment) {
    res.json({ runId: null, configHash: null, summaries: {} });
    return;
  }
  const configHash = computeExperimentConfigHash(experiment.config);
  const summaries = getCachedNlpSummariesForRun(experiment.runId, configHash);
  res.json({
    runId: experiment.runId,
    configHash,
    summaries,
  });
});

// Generate live NLP synthesis and formatted APA/IEEE citations via Gemini API (with backoff retry, fallback model, and caching)
app.post('/api/nlp/summarize', async (req, res) => {
  try {
    const { clusterId, avgChangePct, topMovers, tradeDate, forceRefresh } = req.body ?? {};
    const parsedClusterId = Math.trunc(Number(clusterId));
    if (!Number.isFinite(parsedClusterId) || parsedClusterId < 0 || parsedClusterId > 9) {
      res.status(400).json({ error: '指定的分群編號無效（需為 0~9）' });
      return;
    }

    let experiment = getLatestExperimentResult();
    if (!experiment) {
      experiment = await runRealClusterVsGammaExperiment();
    }

    const crossMatrix = getLatestCrossFactorMatrix();
    const payload = await summarizeClusterWithGeminiRetry({
      experiment,
      clusterId: parsedClusterId,
      crossMatrix,
      avgChangePct,
      topMovers,
      tradeDate,
      forceRefresh: Boolean(forceRefresh),
    });

    res.json(payload);
  } catch (err) {
    if (err instanceof GeminiServiceError) {
      // Avoid 403/502/503/504 because reverse proxy intercepts them with HTML pages
      const safeHttpStatus =
        err.statusCode === 403
          ? 401
          : err.statusCode >= 502 && err.statusCode <= 504
            ? 500
            : err.statusCode;
      res.status(safeHttpStatus).json({ error: err.message, upstreamStatus: err.statusCode });
      return;
    }
    const message = err instanceof Error ? err.message : 'Gemini NLP 摘要生成失敗';
    res.status(500).json({ error: message });
  }
});

// Get 5-year historical cache & full-market batch sync status
app.get('/api/data/sync-status', async (req, res) => {
  try {
    const minTradingDays = Math.max(250, Number(req.query.minTradingDays) || 750);
    await ensurePrioritySeedCached();
    const status = await getSyncStatus(minTradingDays);
    res.json(status);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法取得歷史資料同步狀態';
    res.status(500).json({ error: message });
  }
});

app.post('/api/data/sync/start', async (_req, res) => {
  try {
    const result = await startFullMarketSync();
    res.json(result);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法啟動批次抓檔';
    res.status(500).json({ error: message });
  }
});

app.post('/api/data/sync/pause', (_req, res) => {
  pauseFullMarketSync();
  res.json({ paused: true });
});

// Get full 5-year raw daily OHLCV bars + strictly causal processed features for any stock
app.get('/api/data/series/:code', async (req, res) => {
  const rawCode = String(req.params.code ?? '').trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(rawCode)) {
    res.status(400).json({ error: '無效的台股證券代號格式' });
    return;
  }

  const trainPct = Number(req.query.trainPct) || 60;
  const testPct = Number(req.query.testPct) || 25;
  const minTradingDays = Number(req.query.minTradingDays) || 750;

  try {
    const detail = await getStockTimeSeriesDetail(rawCode, trainPct, testPct, minTradingDays);
    res.json(detail);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法取得個股五年期日線序列';
    res.status(500).json({ error: message, upstreamStatus: 502 });
  }
});

// Get latest real experiment result (reconciles against persisted user-settings.json if needed)
app.get('/api/rl/latest', async (_req, res) => {
  try {
    let latest = getLatestExperimentResult();
    const saved = loadUserSettings();
    if (!latest) {
      latest = await runRealClusterVsGammaExperiment(
        saved.source === 'user'
          ? { ...saved.rlHyperparams, clustering: saved.clusteringConfig }
          : undefined
      );
    } else if (
      saved.source === 'user' &&
      !areClusteringConfigsEqual(latest.config.clustering, saved.clusteringConfig)
    ) {
      latest = await runRealClusterVsGammaExperiment({
        ...latest.config,
        ...saved.rlHyperparams,
        clustering: saved.clusteringConfig,
      });
    }
    res.json(latest);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法載入實驗結果';
    res.status(500).json({ error: message });
  }
});

// Instant clustering & diagnostic evaluation on Train set only (sub-150ms)
app.post('/api/clustering/diagnose', async (req, res) => {
  try {
    const body = req.body ?? {};
    const diagnostics = await runClusteringDiagnosticsOnly({
      clustering: body.clustering ?? body,
      trainPct: body.trainPct,
      testPct: body.testPct,
      minTradingDays: body.minTradingDays,
    });
    if (body.persist) {
      saveUserSettings({ clusteringConfig: diagnostics.config });
    }
    res.json(diagnostics);
  } catch (err) {
    const message = err instanceof Error ? err.message : '分群診斷運算失敗';
    res.status(400).json({ error: message });
  }
});

// Run genuine zero-leakage Clustering + sequential Model 1..K vs Model Gamma RL training
app.post('/api/rl/train', async (req, res) => {
  try {
    const body = req.body ?? {};
    if (
      body.rlArchitecture !== undefined &&
      (typeof body.rlArchitecture !== 'string' ||
        !Object.prototype.hasOwnProperty.call(RL_ARCHITECTURES, body.rlArchitecture))
    ) {
      res.status(400).json({ error: '指定的統一 RL 架構不在支援清單內' });
      return;
    }
    const result = await runRealClusterVsGammaExperiment(body);
    res.json(result);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'RL 訓練執行失敗';
    res.status(400).json({ error: message });
  }
});

// Step-by-step out-of-sample decision trace & feature contribution attribution for any stock
app.get('/api/rl/trace/:code', async (req, res) => {
  const rawCode = String(req.params.code ?? '').trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(rawCode)) {
    res.status(400).json({ error: '無效的台股證券代號格式' });
    return;
  }
  const split = req.query.split === 'RESERVE' ? 'RESERVE' : 'TEST';
  try {
    const trace = await traceStockDecisions(rawCode, split);
    res.json(trace);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法產生個股決策追蹤序列';
    res.status(404).json({ error: message });
  }
});

// Per-enterprise RL training pass curve + pre/post Q-values & 8-feature weight contrast
app.get('/api/rl/stock-training/:code', async (req, res) => {
  const rawCode = String(req.params.code ?? '').trim().toUpperCase();
  if (!/^[0-9A-Z]{4,6}$/.test(rawCode)) {
    res.status(400).json({ error: '無效的台股證券代號格式' });
    return;
  }
  try {
    const profile = await getStockTrainingProfile(rawCode);
    res.json(profile);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法載入個股強化學習訓練歷程';
    res.status(404).json({ error: message });
  }
});

// Start & poll 4 RL Architectures x K Clusters cross-factor benchmark job
app.post('/api/rl/cross-matrix/start', async (req, res) => {
  try {
    const status = await startCrossFactorMatrixJob(req.body ?? {});
    res.json(status);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法啟動交叉因子矩陣運算';
    res.status(400).json({ error: message });
  }
});

app.get('/api/rl/cross-matrix/status', (_req, res) => {
  res.json(getCrossFactorJobStatus());
});

async function startServer() {
  const httpServer = http.createServer(app);
  let viteServer: { close: () => Promise<void> } | null = null;

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
      },
      appType: 'spa',
    });
    viteServer = vite;
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  let shuttingDown = false;
  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    try {
      pauseFullMarketSync();
      if (viteServer) {
        await viteServer.close();
      }
      await new Promise<void>((resolve) => {
        httpServer.close(() => resolve());
      });
    } finally {
      process.exit(0);
    }
  };

  process.on('SIGINT', () => void shutdown());
  process.on('SIGTERM', () => void shutdown());

  httpServer.on('error', (err: NodeJS.ErrnoException) => {
    if (err.code === 'EADDRINUSE') {
      console.error(`Port ${PORT} is already in use; exiting cleanly.`);
      process.exit(1);
    }
    throw err;
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`TW-ClusterRL Research Terminal listening on http://0.0.0.0:${PORT}`);
    // Automatically resume fetching full TWSE/TPEx 5-year history in background (skipping cached tickers)
    void (async () => {
      try {
        await ensurePrioritySeedCached();
        await startFullMarketSync();
      } catch (err) {
        console.warn('[startup] Background full-market sync note:', err);
      }
    })();
  });
}

startServer();
