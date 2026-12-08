import { GoogleGenAI, Type } from '@google/genai';
import {
  CLUSTERING_ALGORITHMS,
  CrossFactorMatrixResult,
  NLPSummaryResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
  evaluateH1Verdict,
} from '../src/shared/quantModel.ts';
import {
  computeExperimentConfigHash,
  getCachedNlpSummary,
  saveCachedNlpSummary,
} from './settingsStore.ts';

const PRIMARY_GEMINI_MODEL = 'gemini-4-hydrogen';
const FALLBACK_GEMINI_MODEL = 'gemini-3.1-flash-lite';

export class GeminiServiceError extends Error {
  statusCode: number;
  constructor(message: string, statusCode = 500) {
    super(message);
    this.name = 'GeminiServiceError';
    this.statusCode = statusCode;
  }
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new GeminiServiceError(
      '尚未設定 GEMINI_API_KEY，請於 AI Studio 的 Settings > Secrets 面板確認金鑰設定。',
      400
    );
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

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractGeminiErrorMeta(err: unknown): {
  status: number;
  message: string;
  retryable: boolean;
  isAuthError: boolean;
} {
  const rawMessage = err instanceof Error ? err.message : String(err ?? 'Unknown Gemini API error');
  const lower = rawMessage.toLowerCase();

  let status = 500;
  if (rawMessage.includes('503') || lower.includes('unavailable') || lower.includes('high demand')) {
    status = 503;
  } else if (rawMessage.includes('429') || lower.includes('resource_exhausted') || lower.includes('quota')) {
    status = 429;
  } else if (rawMessage.includes('403') || lower.includes('permission_denied')) {
    status = 403;
  } else if (rawMessage.includes('400') || lower.includes('api_key_invalid') || lower.includes('invalid argument')) {
    status = 400;
  } else if (rawMessage.includes('404') || lower.includes('not_found')) {
    status = 404;
  } else if (lower.includes('timeout') || lower.includes('deadline_exceeded') || lower.includes('econnreset')) {
    status = 503;
  }

  const isAuthError = status === 403 || status === 400;
  const retryable = status === 503 || status === 429;

  return { status, message: rawMessage, retryable, isAuthError };
}

function buildClusterSummaryPrompt(params: {
  experiment: RealExperimentResult;
  clusterId: number;
  crossMatrix: CrossFactorMatrixResult | null;
  avgChangePct?: number;
  topMovers?: Array<{ code?: string; name?: string; changePct?: number }>;
  tradeDate?: string;
}): string {
  const { experiment, clusterId, crossMatrix, avgChangePct, topMovers, tradeDate } = params;
  const cluster = experiment.clusters.find((c) => c.clusterId === clusterId);
  if (!cluster) {
    throw new GeminiServiceError('找不到對應的五年期訓練群組資料', 400);
  }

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

  const safeTradeDate =
    typeof tradeDate === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(tradeDate)
      ? tradeDate
      : experiment.splitBoundaries.reserveEnd || new Date().toISOString().slice(0, 10);

  const safeMovers =
    Array.isArray(topMovers) && topMovers.length > 0
      ? topMovers
          .slice(0, 6)
          .map(
            (m) =>
              `${String(m.code ?? '')
                .replace(/[^0-9A-Z]/gi, '')
                .slice(0, 8)} ${String(m.name ?? '').slice(0, 16)} (${Number(m.changePct ?? 0).toFixed(2)}%)`
          )
          .join('、')
      : cluster.representativeStocks.map((s) => `${s.code} ${s.name}`).join('、');

  return `請針對台股「因子 A（分群方法）× 因子 B（有無分群策略：分群獨立訓練模型 vs. 未分群之對照模型，H₁ 檢定）× 因子 C（強化學習架構）」之實測結果，產出精煉的繁體中文假說檢定歸納與引文：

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
}

export async function summarizeClusterWithGeminiRetry(params: {
  experiment: RealExperimentResult;
  clusterId: number;
  crossMatrix: CrossFactorMatrixResult | null;
  avgChangePct?: number;
  topMovers?: Array<{ code?: string; name?: string; changePct?: number }>;
  tradeDate?: string;
  forceRefresh?: boolean;
}): Promise<NLPSummaryResponse> {
  const { experiment, clusterId, forceRefresh } = params;
  const configHash = computeExperimentConfigHash(experiment.config);

  if (!forceRefresh) {
    const cached = getCachedNlpSummary(experiment.runId, clusterId, configHash);
    if (cached) {
      return {
        ...cached,
        cacheHit: true,
      };
    }
  }

  const ai = getGeminiClient();
  const prompt = buildClusterSummaryPrompt(params);

  const modelPlan: Array<{ model: string; maxAttempts: number; usedFallback: boolean }> = [
    { model: PRIMARY_GEMINI_MODEL, maxAttempts: 2, usedFallback: false },
    { model: FALLBACK_GEMINI_MODEL, maxAttempts: 2, usedFallback: true },
  ];

  let lastMeta: ReturnType<typeof extractGeminiErrorMeta> | null = null;

  for (const tier of modelPlan) {
    for (let attempt = 1; attempt <= tier.maxAttempts; attempt++) {
      try {
        const response = await ai.models.generateContent({
          model: tier.model,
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
          throw new GeminiServiceError(`模型 ${tier.model} 未回傳有效摘要內容`, 502);
        }

        const parsed = JSON.parse(rawText) as Omit<
          NLPSummaryResponse,
          'clusterId' | 'generatedAt' | 'modelName'
        >;

        const payload: NLPSummaryResponse = {
          clusterId,
          executiveSummary: parsed.executiveSummary,
          regimeDrivers: Array.isArray(parsed.regimeDrivers) ? parsed.regimeDrivers.slice(0, 4) : [],
          riskNote: parsed.riskNote,
          formattedCitationAPA: parsed.formattedCitationAPA,
          formattedCitationIEEE: parsed.formattedCitationIEEE,
          generatedAt: new Date().toISOString(),
          modelName: tier.model,
          usedFallback: tier.usedFallback,
          cacheHit: false,
          experimentRunId: experiment.runId,
        };

        saveCachedNlpSummary(experiment.runId, configHash, payload);
        return payload;
      } catch (err) {
        const meta = extractGeminiErrorMeta(err);
        lastMeta = meta;
        console.warn(
          `[geminiService] ${tier.model} attempt ${attempt}/${tier.maxAttempts} failed (${meta.status}): ${meta.message.slice(0, 180)}`
        );

        // Immediately abort without retry on authentication/invalid-key errors
        if (meta.isAuthError) {
          throw new GeminiServiceError(
            `Gemini API 金鑰或權限驗證失敗（${meta.status}）：請於 Settings > Secrets 面板確認 GEMINI_API_KEY。`,
            meta.status
          );
        }

        const hasMoreAttemptsInTier = attempt < tier.maxAttempts;
        if (meta.retryable && hasMoreAttemptsInTier) {
          const backoffMs = 700 * Math.pow(2, attempt - 1) + Math.floor(Math.random() * 250);
          await sleep(backoffMs);
          continue;
        }

        // If retryable error exhausted current tier, break inner loop to try fallback model
        if (meta.retryable) {
          break;
        }

        // Non-retryable parse or unexpected error on fallback -> fail cleanly
        if (tier.usedFallback) {
          throw new GeminiServiceError(meta.message, meta.status);
        }
        // Try fallback model once even on transient model glitch
        break;
      }
    }
  }

  const finalStatus = lastMeta?.status ?? 503;
  if (finalStatus === 503) {
    throw new GeminiServiceError(
      'Gemini 主模型（gemini-4-hydrogen）與備援模型（gemini-3.1-flash-lite）目前均處於高需求負載（503 UNAVAILABLE），已自動重試 4 次並切換備援仍忙線，請稍候數秒再點選「立即重試」。',
      503
    );
  }
  if (finalStatus === 429) {
    throw new GeminiServiceError(
      'Gemini API 配額暫時已達上限（429 RESOURCE_EXHAUSTED），請稍候再試或於 Settings > Secrets 檢查計費層級。',
      429
    );
  }
  throw new GeminiServiceError(
    lastMeta?.message || 'Gemini NLP 摘要生成失敗，請稍後重試。',
    finalStatus
  );
}
