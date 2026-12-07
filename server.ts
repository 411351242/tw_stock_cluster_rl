import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import {
  CLUSTERING_ALGORITHMS,
  MarketType,
  NLPSummaryResponse,
  RL_ARCHITECTURES,
  evaluateH1Verdict,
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
  runClusteringDiagnosticsOnly,
  runRealClusterVsGammaExperiment,
  startCrossFactorMatrixJob,
  traceStockDecisions,
} from './server/rlEngine.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '512kb' }));

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('尚未設定 GEMINI_API_KEY，請於 AI Studio 的 Settings > Secrets 面板確認金鑰設定。');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Fetch merged TWSE + TPEx universe with cluster assignments (disk-cached, refreshes only on forceRefresh)
app.get('/api/market/universe', async (req, res) => {
  try {
    const forceRefresh = req.query.refresh === '1';
    const data = await getMarketUniverse(forceRefresh);
    res.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法取得台股上市櫃即時行情';
    res.status(502).json({ error: message });
  }
});

// Lightweight daily closing-date check (compares disk cache tradeDate vs TWSE latest date)
app.get('/api/market/check-freshness', async (_req, res) => {
  try {
    const freshness = await checkMarketFreshness();
    res.json(freshness);
  } catch (err) {
    const message = err instanceof Error ? err.message : '無法檢查交易所最新交易日';
    res.status(502).json({ error: message });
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
    res.status(502).json({ error: message });
  }
});

// Generate live NLP synthesis and formatted APA/IEEE citations via Gemini API
app.post('/api/nlp/summarize', async (req, res) => {
  try {
    const { clusterId, avgChangePct, topMovers, tradeDate } = req.body ?? {};
    const parsedClusterId = Math.trunc(Number(clusterId));
    if (!Number.isFinite(parsedClusterId) || parsedClusterId < 0 || parsedClusterId > 9) {
      res.status(400).json({ error: '指定的分群編號無效（需為 0~9）' });
      return;
    }

    let experiment = getLatestExperimentResult();
    if (!experiment) {
      experiment = await runRealClusterVsGammaExperiment();
    }

    const cluster = experiment.clusters.find((c) => c.clusterId === parsedClusterId);
    if (!cluster) {
      res.status(400).json({ error: '找不到對應的五年期訓練群組資料' });
      return;
    }

    const archMeta = RL_ARCHITECTURES[experiment.config.rlArchitecture] ?? RL_ARCHITECTURES.TD_Q_LEARNING;
    const algoMeta =
      CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm] ??
      CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;
    const h1Test = evaluateH1Verdict(cluster.testMetrics, cluster.gammaOnClusterTest);
    const h1Reserve = evaluateH1Verdict(cluster.reserveMetrics, cluster.gammaOnClusterReserve);

    const crossMatrix = getLatestCrossFactorMatrix();
    const bestFitRow = crossMatrix?.bestFitByCluster.find((b) => b.clusterId === cluster.clusterId);
    const crossInfoLine = bestFitRow
      ? `因子 C（交叉檢定）最適配架構：「${bestFitRow.bestArchName}」（測試夏普 ${bestFitRow.bestTestSharpe} vs 未分群之對照模型 ${bestFitRow.gammaBestSharpe}，Δ=${bestFitRow.bestSharpeAlpha >= 0 ? '+' : ''}${bestFitRow.bestSharpeAlpha}）。`
      : '';

    const safeTradeDate =
      typeof tradeDate === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(tradeDate)
        ? tradeDate
        : experiment.splitBoundaries.reserveEnd || new Date().toISOString().slice(0, 10);

    const safeMovers = Array.isArray(topMovers) && topMovers.length > 0
      ? topMovers
          .slice(0, 6)
          .map((m) => `${String(m.code ?? '').replace(/[^0-9A-Z]/gi, '').slice(0, 8)} ${String(m.name ?? '').slice(0, 16)} (${Number(m.changePct ?? 0).toFixed(2)}%)`)
          .join('、')
      : cluster.representativeStocks.map((s) => `${s.code} ${s.name}`).join('、');

    const ai = getGeminiClient();
    const prompt = `請針對台股「因子 A（分群方法）× 因子 B（有無分群策略：分群獨立訓練模型 vs. 未分群之對照模型，H₁ 檢定）× 因子 C（強化學習架構）」之實測結果，產出精煉的繁體中文假說檢定歸納與引文：

研究群組與個股：${cluster.modelName} · ${cluster.label}（${cluster.memberCount} 檔個股，代表：${safeMovers}）
因子 A（分群方法）：${algoMeta.label}（K=${experiment.config.clustering.k}，距離 ${experiment.config.clustering.distanceMetric}，標準化 ${experiment.config.clustering.standardization}，動能視窗 ${experiment.config.clustering.momentumWindowDays}日），全市場 Silhouette=${experiment.clusteringDiagnostics.avgSilhouette}，本群組 Silhouette=${cluster.centroid.avgSilhouette}
因子 C（強化學習架構，群組 1～${experiment.config.clustering.k} 模型與未分群之對照模型相同）：${archMeta.fullName}（${archMeta.citationRef}）
訓練集（${experiment.config.trainPct}%）：${experiment.splitBoundaries.trainStart}~${experiment.splitBoundaries.trainEnd}，特徵均值：波動 ${cluster.centroid.annualVolPct}%、動能 ${cluster.centroid.momentum60dPct}%、回撤 ${cluster.centroid.maxDrawdownPct}%、R²=${cluster.centroid.trendR2}
因子 B 測試集檢定（${experiment.splitBoundaries.testStart}~${experiment.splitBoundaries.testEnd}）：${h1Test.label}｜${cluster.modelName}（夏普 ${cluster.testMetrics.sharpeRatio}、報酬 ${cluster.testMetrics.cumulativeReturnPct}%、準確率 ${cluster.testMetrics.directionalAccuracy}%、RMSE ${cluster.testMetrics.rmsePct}%）vs 未分群之對照模型（夏普 ${cluster.gammaOnClusterTest.sharpeRatio}、報酬 ${cluster.gammaOnClusterTest.cumulativeReturnPct}%、準確率 ${cluster.gammaOnClusterTest.directionalAccuracy}%、RMSE ${cluster.gammaOnClusterTest.rmsePct}%）
因子 B 保留集檢定（${experiment.splitBoundaries.reserveStart}~${experiment.splitBoundaries.reserveEnd}）：${h1Reserve.label}｜${cluster.modelName}（夏普 ${cluster.reserveMetrics.sharpeRatio}、報酬 ${cluster.reserveMetrics.cumulativeReturnPct}%）vs 未分群之對照模型（夏普 ${cluster.gammaOnClusterReserve.sharpeRatio}、報酬 ${cluster.gammaOnClusterReserve.cumulativeReturnPct}%）
${crossInfoLine}
基準日 ${safeTradeDate} 快照平均漲跌：${Number(avgChangePct ?? 0).toFixed(2)}%

請回覆 JSON（嚴禁誇大或掩飾負向差值，停用「Gamma」或「號模型」等代號，請一律使用「群組 1～K 模型」「未分群之對照模型」「群組」「個股」）：
1. executiveSummary: 約 100~140 字，以 H₁ 假說檢定判決為主軸，直接說明在鎖定因子 A（${algoMeta.label}, K=${experiment.config.clustering.k}）與因子 C（${archMeta.shortName}）下，測試集與保留集 H₁（分群獨立訓練模型是否優於未分群之對照模型）的具體結論與三因子成因。不要寫冗餘前言。
2. regimeDrivers: 3 點簡潔歸因（依序對應因子 A 邊界結構、因子 B 策略權重差異、因子 C 架構適配性，每點 ≤ 35 字）。
3. riskNote: 1 句核心結構偏移或樣本外風險提醒（≤ 45 字）。
4. formattedCitationAPA: 標準 APA 第七版格式引文（含 ${algoMeta.label}、${archMeta.shortName} 及 ${safeTradeDate} TWSE/TPEx/Yahoo Finance 資料）。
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
            regimeDrivers: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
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
    if (!rawText) {
      res.status(502).json({ error: 'Gemini 模型未回傳有效的摘要內容，請稍後重試。' });
      return;
    }

    const parsed = JSON.parse(rawText) as Omit<NLPSummaryResponse, 'clusterId' | 'generatedAt' | 'modelName'>;
    const payload: NLPSummaryResponse = {
      clusterId: cluster.clusterId,
      executiveSummary: parsed.executiveSummary,
      regimeDrivers: Array.isArray(parsed.regimeDrivers) ? parsed.regimeDrivers.slice(0, 4) : [],
      riskNote: parsed.riskNote,
      formattedCitationAPA: parsed.formattedCitationAPA,
      formattedCitationIEEE: parsed.formattedCitationIEEE,
      generatedAt: new Date().toISOString(),
      modelName: 'gemini-4-hydrogen',
    };

    res.json(payload);
  } catch (err) {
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
    res.status(502).json({ error: message });
  }
});

// Get latest real experiment result (or compute on priority seed if first time)
app.get('/api/rl/latest', async (_req, res) => {
  try {
    let latest = getLatestExperimentResult();
    if (!latest) {
      latest = await runRealClusterVsGammaExperiment();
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
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`TW-ClusterRL Research Terminal listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
