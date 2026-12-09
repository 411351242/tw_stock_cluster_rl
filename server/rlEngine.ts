import fs from 'fs';
import path from 'path';
import {
  CLUSTER_PALETTE_10,
  ClusterFeatureKey,
  ClusterTrainResult,
  ClusteringAlgorithmId,
  ClusteringConfig,
  ClusteringDiagnostics,
  ClusteringIterationPoint,
  CrossFactorArchSummary,
  CrossFactorBestFitRow,
  CrossFactorCell,
  CrossFactorJobStatus,
  CrossFactorMatrixResult,
  DEFAULT_CLUSTERING_CONFIG,
  DistanceMetricId,
  ElbowCurvePoint,
  ModelEvalMetrics,
  ModelPolicySnapshot,
  PerClusterQualityRow,
  ProcessedFeatureRow,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RL_STATE_FEATURES,
  RealExperimentResult,
  StandardizationId,
  StockBoundaryAuditRow,
  StockDayTraceRow,
  StockDecisionTraceResponse,
  StockTrainFeatureContrastRow,
  StockTrainPassPoint,
  StockTrainingProfileResponse,
  StockVerificationRow,
  TrainConfig,
  TrainingPassTrace,
} from '../src/shared/quantModel.ts';
import {
  areClusteringConfigsEqual,
} from '../src/shared/quantModel.ts';
import {
  AnovaMetricKey,
  MultiMetricAnovaReport,
  StockAnovaObs,
  computeAnovaMetricTable,
} from '../src/shared/anovaStats.ts';
import {
  CachedTickerRecord,
  computeCausalProcessedRows,
  ensurePrioritySeedCached,
  getAllCachedSeries,
} from './historyStore.ts';
import {
  invalidateStaleNlpCache,
  loadUserSettings,
  saveUserSettings,
} from './settingsStore.ts';

const FEATURE_DIM = 8; // [bias, ret1d, ret5d, ret20d, vol20d, ma20Gap, rsiNorm, volRatio]
const ACTIONS = [-1, 0, 1] as const; // 0: Defensive (-1), 1: Cash (0), 2: Long (+1)

const VALID_ARCHS: RLArchitectureId[] = [
  'TD_Q_LEARNING',
  'DOUBLE_Q_LEARNING',
  'SARSA_ON_POLICY',
  'ACTOR_CRITIC_PPO',
];

const CLUSTER_FEATURE_KEYS: ClusterFeatureKey[] = [
  'annualVol',
  'momentum',
  'meanRet1d',
  'maxDrawdown',
  'downsideVol',
  'trendR2',
];

const VALID_CLUSTER_ALGOS: ClusteringAlgorithmId[] = [
  'KMEANS_QUANTILE',
  'KMEANS_PLUS_PLUS',
  'SPHERICAL_COSINE',
  'GMM_DIAGONAL',
];

const VALID_DISTANCES: DistanceMetricId[] = ['EUCLIDEAN', 'MANHATTAN', 'COSINE'];
const VALID_STANDARDIZATIONS: StandardizationId[] = ['ZSCORE', 'ROBUST_IQR', 'MINMAX'];

interface PreparedStock {
  rec: CachedTickerRecord;
  rows: ProcessedFeatureRow[];
  rawFeatures: Record<ClusterFeatureKey, number>;
  featureVec: number[]; // ordered by CLUSTER_FEATURE_KEYS
  pcaX: number;
  pcaY: number;
  clusterId: number;
  distAssigned: number;
  nearestAltClusterId: number;
  distNearestAlt: number;
  silhouette: number;
}

interface UnifiedRLAgent {
  arch: RLArchitectureId;
  Q: number[][];
  Q2: number[][];
  criticV: number[];
  V: number[];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function sanitizeClusteringConfig(raw?: Partial<ClusteringConfig>): ClusteringConfig {
  const k = clamp(Math.round(Number(raw?.k ?? DEFAULT_CLUSTERING_CONFIG.k)), 2, 10);
  const algorithm = VALID_CLUSTER_ALGOS.includes(raw?.algorithm as ClusteringAlgorithmId)
    ? (raw!.algorithm as ClusteringAlgorithmId)
    : DEFAULT_CLUSTERING_CONFIG.algorithm;
  const distanceMetric = VALID_DISTANCES.includes(raw?.distanceMetric as DistanceMetricId)
    ? (raw!.distanceMetric as DistanceMetricId)
    : DEFAULT_CLUSTERING_CONFIG.distanceMetric;
  const standardization = VALID_STANDARDIZATIONS.includes(
    raw?.standardization as StandardizationId
  )
    ? (raw!.standardization as StandardizationId)
    : DEFAULT_CLUSTERING_CONFIG.standardization;

  const rawWin = Number(raw?.momentumWindowDays ?? DEFAULT_CLUSTERING_CONFIG.momentumWindowDays);
  const momentumWindowDays: 20 | 60 | 120 = rawWin === 20 || rawWin === 120 ? rawWin : 60;
  const maxIterations = clamp(
    Math.round(Number(raw?.maxIterations ?? DEFAULT_CLUSTERING_CONFIG.maxIterations)),
    10,
    100
  );

  const featureWeights: Record<ClusterFeatureKey, number> = {
    ...DEFAULT_CLUSTERING_CONFIG.featureWeights,
  };
  let weightSum = 0;
  for (const key of CLUSTER_FEATURE_KEYS) {
    const val = Number(raw?.featureWeights?.[key] ?? DEFAULT_CLUSTERING_CONFIG.featureWeights[key]);
    const clean = Number.isFinite(val) ? Number(clamp(val, 0, 2.0).toFixed(2)) : 1.0;
    featureWeights[key] = clean;
    weightSum += clean;
  }
  if (weightSum <= 0.01) {
    featureWeights.annualVol = 1.0;
    featureWeights.momentum = 1.0;
  }

  return {
    k,
    algorithm,
    distanceMetric,
    standardization,
    momentumWindowDays,
    maxIterations,
    featureWeights,
  };
}

function extractRawState(row: ProcessedFeatureRow): number[] {
  return [
    1.0,
    clamp(row.ret1dPct, -10, 10),
    clamp(row.ret5dPct, -25, 25),
    clamp(row.ret20dPct, -45, 45),
    clamp(row.vol20dPct, 5, 95),
    clamp(row.ma20GapPct, -25, 25),
    (row.rsi14 - 50) / 50,
    clamp(Math.log(Math.max(0.1, row.volumeRatio)), -2.5, 2.5),
  ];
}

function standardizeState(raw: number[], means: number[], stds: number[]): number[] {
  const out = [1.0];
  for (let j = 1; j < FEATURE_DIM; j++) {
    out.push(clamp((raw[j] - means[j]) / stds[j], -4, 4));
  }
  return out;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function createZeroMatrix(): number[][] {
  return [
    new Array(FEATURE_DIM).fill(0),
    new Array(FEATURE_DIM).fill(0),
    new Array(FEATURE_DIM).fill(0),
  ];
}

function createUnifiedAgent(arch: RLArchitectureId): UnifiedRLAgent {
  return {
    arch,
    Q: createZeroMatrix(),
    Q2: createZeroMatrix(),
    criticV: new Array(FEATURE_DIM).fill(0),
    V: new Array(FEATURE_DIM).fill(0),
  };
}

function softmax3(logits: number[]): number[] {
  const maxL = Math.max(logits[0], logits[1], logits[2]);
  const e0 = Math.exp(clamp(logits[0] - maxL, -15, 15));
  const e1 = Math.exp(clamp(logits[1] - maxL, -15, 15));
  const e2 = Math.exp(clamp(logits[2] - maxL, -15, 15));
  const sum = e0 + e1 + e2 || 1;
  return [e0 / sum, e1 / sum, e2 / sum];
}

function argmaxActionFromVals(vals: number[]): number {
  let best = 1; // Cash on tie
  if (vals[2] > vals[best]) best = 2;
  if (vals[0] > vals[best]) best = 0;
  return best;
}

function getEffectiveActionWeights(agent: UnifiedRLAgent): [number[], number[], number[]] {
  if (agent.arch === 'DOUBLE_Q_LEARNING') {
    return [
      agent.Q[0].map((v, j) => Number((0.5 * (v + agent.Q2[0][j])).toFixed(4))),
      agent.Q[1].map((v, j) => Number((0.5 * (v + agent.Q2[1][j])).toFixed(4))),
      agent.Q[2].map((v, j) => Number((0.5 * (v + agent.Q2[2][j])).toFixed(4))),
    ];
  }
  return [
    agent.Q[0].map((v) => Number(v.toFixed(4))),
    agent.Q[1].map((v) => Number(v.toFixed(4))),
    agent.Q[2].map((v) => Number(v.toFixed(4))),
  ];
}

function getAgentActionScores(agent: UnifiedRLAgent, phi: number[]): [number, number, number] {
  if (agent.arch === 'ACTOR_CRITIC_PPO') {
    const p = softmax3([dot(agent.Q[0], phi), dot(agent.Q[1], phi), dot(agent.Q[2], phi)]);
    return [p[0], p[1], p[2]];
  }
  if (agent.arch === 'DOUBLE_Q_LEARNING') {
    return [
      0.5 * (dot(agent.Q[0], phi) + dot(agent.Q2[0], phi)),
      0.5 * (dot(agent.Q[1], phi) + dot(agent.Q2[1], phi)),
      0.5 * (dot(agent.Q[2], phi) + dot(agent.Q2[2], phi)),
    ];
  }
  return [dot(agent.Q[0], phi), dot(agent.Q[1], phi), dot(agent.Q[2], phi)];
}

function selectGreedyAction(agent: UnifiedRLAgent, phi: number[]): number {
  return argmaxActionFromVals(getAgentActionScores(agent, phi));
}

function computeTrainFeatures(
  trainRows: ProcessedFeatureRow[],
  momentumWindow: 20 | 60 | 120
): Record<ClusterFeatureKey, number> {
  if (trainRows.length < 25) {
    return {
      annualVol: 20,
      momentum: 0,
      meanRet1d: 0,
      maxDrawdown: -10,
      downsideVol: 14,
      trendR2: 0.1,
    };
  }
  const rets = trainRows.slice(1).map((r) => r.ret1dPct / 100);
  const meanR = rets.reduce((a, b) => a + b, 0) / Math.max(1, rets.length);
  const varR = rets.reduce((a, b) => a + (b - meanR) ** 2, 0) / Math.max(1, rets.length - 1);
  const annualVol = Math.sqrt(varR) * Math.sqrt(252) * 100;

  // Downside semi-deviation (MAR = 0)
  const downSq = rets.reduce((s, r) => s + (r < 0 ? r * r : 0), 0) / Math.max(1, rets.length);
  const downsideVol = Math.sqrt(downSq) * Math.sqrt(252) * 100;

  // Rolling N-day momentum average strictly inside TRAIN
  const w = Math.min(momentumWindow, Math.max(10, trainRows.length - 5));
  const momSlice: number[] = [];
  for (let i = w; i < trainRows.length; i += 5) {
    const p0 = trainRows[i - w].close;
    if (p0 > 0) momSlice.push(((trainRows[i].close - p0) / p0) * 100);
  }
  const momentum =
    momSlice.length > 0 ? momSlice.reduce((a, b) => a + b, 0) / momSlice.length : 0;

  // Max drawdown inside TRAIN
  let peak = trainRows[0].close;
  let maxDrawdown = 0;
  for (const r of trainRows) {
    if (r.close > peak) peak = r.close;
    const dd = peak > 0 ? ((r.close - peak) / peak) * 100 : 0;
    if (dd < maxDrawdown) maxDrawdown = dd;
  }

  // Log-price linear trend R^2
  const m = trainRows.length;
  const meanX = (m - 1) / 2;
  let meanY = 0;
  const logY: number[] = new Array(m);
  for (let i = 0; i < m; i++) {
    const ly = Math.log(Math.max(0.01, trainRows[i].close));
    logY[i] = ly;
    meanY += ly / m;
  }
  let covXY = 0;
  let varX = 0;
  let varY = 0;
  for (let i = 0; i < m; i++) {
    const dx = i - meanX;
    const dy = logY[i] - meanY;
    covXY += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  const trendR2 = varX > 1e-9 && varY > 1e-9 ? clamp((covXY * covXY) / (varX * varY), 0, 1) : 0;

  return {
    annualVol,
    momentum,
    meanRet1d: meanR * 100,
    maxDrawdown,
    downsideVol,
    trendR2,
  };
}

function buildWeightedClusterVectors(
  stocks: PreparedStock[],
  config: ClusteringConfig
): number[][] {
  const n = stocks.length;
  const dim = CLUSTER_FEATURE_KEYS.length;
  if (n === 0) return [];

  const rawMatrix = stocks.map((s) => CLUSTER_FEATURE_KEYS.map((k) => s.rawFeatures[k]));
  const scaled = Array.from({ length: n }, () => new Array(dim).fill(0));

  for (let d = 0; d < dim; d++) {
    const col = rawMatrix.map((row) => row[d]);
    const wSqrt = Math.sqrt(Math.max(0, config.featureWeights[CLUSTER_FEATURE_KEYS[d]]));

    if (config.standardization === 'ROBUST_IQR') {
      const sorted = [...col].sort((a, b) => a - b);
      const med = sorted[Math.floor(n / 2)];
      const q1 = sorted[Math.floor(n * 0.25)];
      const q3 = sorted[Math.floor(n * 0.75)];
      const iqr = Math.max(1e-5, q3 - q1);
      for (let i = 0; i < n; i++) {
        scaled[i][d] = clamp((col[i] - med) / iqr, -4.5, 4.5) * wSqrt;
      }
    } else if (config.standardization === 'MINMAX') {
      const minV = Math.min(...col);
      const maxV = Math.max(...col);
      const span = Math.max(1e-5, maxV - minV);
      for (let i = 0; i < n; i++) {
        scaled[i][d] = (((col[i] - minV) / span) * 2 - 1) * wSqrt;
      }
    } else {
      // ZSCORE
      const mean = col.reduce((a, b) => a + b, 0) / n;
      const variance = col.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n);
      const std = Math.max(1e-5, Math.sqrt(variance));
      for (let i = 0; i < n; i++) {
        scaled[i][d] = clamp((col[i] - mean) / std, -4.5, 4.5) * wSqrt;
      }
    }
  }

  if (config.algorithm === 'SPHERICAL_COSINE') {
    for (let i = 0; i < n; i++) {
      const norm = Math.sqrt(scaled[i].reduce((s, v) => s + v * v, 0)) || 1;
      for (let d = 0; d < dim; d++) scaled[i][d] /= norm;
    }
  }

  return scaled;
}

function vectorDistance(a: number[], b: number[], metric: DistanceMetricId): number {
  if (metric === 'MANHATTAN') {
    let sum = 0;
    for (let d = 0; d < a.length; d++) sum += Math.abs(a[d] - b[d]);
    return sum;
  }
  if (metric === 'COSINE') {
    let ab = 0;
    let na = 0;
    let nb = 0;
    for (let d = 0; d < a.length; d++) {
      ab += a[d] * b[d];
      na += a[d] * a[d];
      nb += b[d] * b[d];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    if (denom < 1e-9) return 1;
    return clamp(1 - ab / denom, 0, 2);
  }
  // EUCLIDEAN
  let sq = 0;
  for (let d = 0; d < a.length; d++) {
    const diff = a[d] - b[d];
    sq += diff * diff;
  }
  return Math.sqrt(sq);
}

// Compute top-2 genuine Principal Components via Jacobi eigen-decomposition on 6x6 covariance
function compute2DPcaProjection(vecs: number[][]): {
  coords: Array<[number, number]>;
  explainedVariancePct: [number, number];
} {
  const n = vecs.length;
  if (n === 0) return { coords: [], explainedVariancePct: [50, 25] };
  const dim = vecs[0].length;

  const means = new Array(dim).fill(0);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) means[d] += vecs[i][d] / n;
  }

  const cov = Array.from({ length: dim }, () => new Array(dim).fill(0));
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < dim; a++) {
      const da = vecs[i][a] - means[a];
      for (let b = a; b < dim; b++) {
        cov[a][b] += da * (vecs[i][b] - means[b]);
      }
    }
  }
  for (let a = 0; a < dim; a++) {
    for (let b = a; b < dim; b++) {
      cov[a][b] /= Math.max(1, n - 1);
      cov[b][a] = cov[a][b];
    }
  }

  // Jacobi rotation for symmetric 6x6 matrix
  const A = cov.map((r) => [...r]);
  const V: number[][] = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (__, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < 35; sweep++) {
    let maxOff = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < dim; i++) {
      for (let j = i + 1; j < dim; j++) {
        if (Math.abs(A[i][j]) > maxOff) {
          maxOff = Math.abs(A[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-9) break;
    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;
    for (let r = 0; r < dim; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p];
        const arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
      const vrp = V[r][p];
      const vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  const eigenPairs = Array.from({ length: dim }, (_, idx) => ({
    val: Math.max(0, A[idx][idx]),
    vec: V.map((row) => row[idx]),
  })).sort((a, b) => b.val - a.val);

  const totalVar = eigenPairs.reduce((s, e) => s + e.val, 0) || 1;
  const pc1 = eigenPairs[0].vec;
  const pc2 = eigenPairs[1]?.vec ?? eigenPairs[0].vec;

  // Deterministic sign convention: PC1 correlates positively with annualVol (index 0), PC2 with momentum (index 1)
  if (pc1[0] < 0) for (let d = 0; d < dim; d++) pc1[d] *= -1;
  if (pc2[1] < 0) for (let d = 0; d < dim; d++) pc2[d] *= -1;

  const coords: Array<[number, number]> = vecs.map((v) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      const centered = v[d] - means[d];
      x += centered * pc1[d];
      y += centered * pc2[d];
    }
    return [Number(clamp(x, -4.5, 4.5).toFixed(3)), Number(clamp(y, -4.5, 4.5).toFixed(3))];
  });

  return {
    coords,
    explainedVariancePct: [
      Number(((eigenPairs[0].val / totalVar) * 100).toFixed(1)),
      Number((((eigenPairs[1]?.val ?? 0) / totalVar) * 100).toFixed(1)),
    ],
  };
}

function initializeCentroids(
  vecs: number[][],
  k: number,
  algorithm: ClusteringAlgorithmId,
  metric: DistanceMetricId
): number[][] {
  const n = vecs.length;
  const dim = vecs[0]?.length ?? 6;
  if (n <= k) {
    return Array.from({ length: k }, (_, i) => [...(vecs[i % Math.max(1, n)] ?? new Array(dim).fill(0))]);
  }

  if (algorithm === 'KMEANS_QUANTILE') {
    const sortedIdx = vecs
      .map((v, idx) => ({ idx, score: v[0] * 0.65 + v[1] * 0.35 - v[3] * 0.15 }))
      .sort((a, b) => a.score - b.score)
      .map((x) => x.idx);

    const centroids: number[][] = [];
    for (let c = 0; c < k; c++) {
      const pick = sortedIdx[Math.min(n - 1, Math.floor(((c + 0.5) / k) * n))];
      centroids.push([...vecs[pick]]);
    }
    return centroids;
  }

  // Deterministic K-Means++ initialization (also used as initializer for GMM_DIAGONAL & SPHERICAL_COSINE)
  const effectiveMetric: DistanceMetricId =
    algorithm === 'SPHERICAL_COSINE' ? 'COSINE' : metric;

  const sortedByScore = vecs
    .map((v, idx) => ({ idx, norm: v.reduce((s, x) => s + x * x, 0) }))
    .sort((a, b) => a.norm - b.norm);
  const firstIdx = sortedByScore[Math.floor(n * 0.5)].idx;
  const centroids: number[][] = [[...vecs[firstIdx]]];
  const minDists = new Array(n).fill(Infinity);

  for (let c = 1; c < k; c++) {
    let bestIdx = 0;
    let bestScore = -1;
    for (let i = 0; i < n; i++) {
      const d = vectorDistance(vecs[i], centroids[c - 1], effectiveMetric);
      if (d < minDists[i]) minDists[i] = d;
      // Deterministic D^2 quantile selection around the 92nd percentile to avoid extreme single outlier pinning
      if (minDists[i] > bestScore) {
        bestScore = minDists[i];
        bestIdx = i;
      }
    }
    // Pick 97th-percentile farthest point to resist solitary IPO spikes
    const ranked = minDists
      .map((d, idx) => ({ d, idx }))
      .sort((a, b) => a.d - b.d);
    const chosen = ranked[Math.min(n - 1, Math.floor(n * 0.96))]?.idx ?? bestIdx;
    centroids.push([...vecs[chosen]]);
  }

  return centroids;
}

function fitClusteringCore(
  vecs: number[][],
  k: number,
  config: ClusteringConfig
): {
  assignments: number[];
  centroids: number[][];
  iterationTrace: ClusteringIterationPoint[];
  inertia: number;
} {
  const n = vecs.length;
  const dim = vecs[0]?.length ?? 6;
  const effectiveMetric: DistanceMetricId =
    config.algorithm === 'SPHERICAL_COSINE' ? 'COSINE' : config.distanceMetric;

  let centroids = initializeCentroids(vecs, k, config.algorithm, effectiveMetric);
  const assignments = new Array(n).fill(0);
  const iterationTrace: ClusteringIterationPoint[] = [];

  if (config.algorithm === 'GMM_DIAGONAL') {
    // Diagonal Gaussian Mixture EM initialized from K-Means++ centroids
    const weights = new Array(k).fill(1 / k);
    const vars = Array.from({ length: k }, () => new Array(dim).fill(1.0));
    const resp = Array.from({ length: n }, () => new Array(k).fill(1 / k));

    for (let iter = 1; iter <= config.maxIterations; iter++) {
      let inertia = 0;
      let reassigned = 0;

      // E-step
      for (let i = 0; i < n; i++) {
        const logProbs = new Array(k).fill(0);
        let maxLog = -Infinity;
        for (let c = 0; c < k; c++) {
          let lp = Math.log(Math.max(1e-6, weights[c]));
          for (let d = 0; d < dim; d++) {
            const v = Math.max(0.08, vars[c][d]);
            const diff = vecs[i][d] - centroids[c][d];
            lp -= 0.5 * (Math.log(2 * Math.PI * v) + (diff * diff) / v);
          }
          logProbs[c] = lp;
          if (lp > maxLog) maxLog = lp;
        }
        let sumExp = 0;
        let bestC = 0;
        let bestR = -1;
        for (let c = 0; c < k; c++) {
          resp[i][c] = Math.exp(clamp(logProbs[c] - maxLog, -30, 0));
          sumExp += resp[i][c];
        }
        for (let c = 0; c < k; c++) {
          resp[i][c] /= sumExp || 1;
          if (resp[i][c] > bestR) {
            bestR = resp[i][c];
            bestC = c;
          }
        }
        if (assignments[i] !== bestC) {
          assignments[i] = bestC;
          reassigned++;
        }
        const dAssigned = vectorDistance(vecs[i], centroids[bestC], 'EUCLIDEAN');
        inertia += dAssigned * dAssigned;
      }

      // M-step
      let maxShift = 0;
      for (let c = 0; c < k; c++) {
        let nk = 0;
        for (let i = 0; i < n; i++) nk += resp[i][c];
        weights[c] = Math.max(0.02, nk / Math.max(1, n));
        if (nk < 1e-4) continue;
        const newMean = new Array(dim).fill(0);
        for (let i = 0; i < n; i++) {
          for (let d = 0; d < dim; d++) newMean[d] += resp[i][c] * vecs[i][d];
        }
        for (let d = 0; d < dim; d++) newMean[d] /= nk;
        const shift = vectorDistance(centroids[c], newMean, 'EUCLIDEAN');
        if (shift > maxShift) maxShift = shift;
        centroids[c] = newMean;

        for (let d = 0; d < dim; d++) {
          let vSum = 0;
          for (let i = 0; i < n; i++) {
            const diff = vecs[i][d] - newMean[d];
            vSum += resp[i][c] * diff * diff;
          }
          vars[c][d] = Math.max(0.08, vSum / nk);
        }
      }

      iterationTrace.push({
        iteration: iter,
        inertia: Number(inertia.toFixed(2)),
        centroidShift: Number(maxShift.toFixed(4)),
        reassignedCount: reassigned,
      });

      if (iter > 4 && reassigned === 0 && maxShift < 0.002) break;
    }

    const finalInertia = iterationTrace[iterationTrace.length - 1]?.inertia ?? 0;
    return { assignments, centroids, iterationTrace, inertia: finalInertia };
  }

  // K-Means / K-Means++ / Spherical Cosine loop
  for (let iter = 1; iter <= config.maxIterations; iter++) {
    let inertia = 0;
    let reassigned = 0;

    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < k; c++) {
        const d = vectorDistance(vecs[i], centroids[c], effectiveMetric);
        if (d < bestDist) {
          bestDist = d;
          bestC = c;
        }
      }
      inertia += bestDist * bestDist;
      if (iter === 1 || assignments[i] !== bestC) {
        if (iter > 1) reassigned++;
        assignments[i] = bestC;
      }
    }

    const sums = Array.from({ length: k }, () => new Array(dim).fill(0));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = assignments[i];
      counts[c]++;
      for (let d = 0; d < dim; d++) sums[c][d] += vecs[i][d];
    }

    let maxShift = 0;
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        const nextC = sums[c].map((v) => v / counts[c]);
        if (config.algorithm === 'SPHERICAL_COSINE') {
          const norm = Math.sqrt(nextC.reduce((s, v) => s + v * v, 0)) || 1;
          for (let d = 0; d < dim; d++) nextC[d] /= norm;
        }
        const shift = vectorDistance(centroids[c], nextC, effectiveMetric);
        if (shift > maxShift) maxShift = shift;
        centroids[c] = nextC;
      }
    }

    iterationTrace.push({
      iteration: iter,
      inertia: Number(inertia.toFixed(2)),
      centroidShift: Number(maxShift.toFixed(4)),
      reassignedCount: iter === 1 ? n : reassigned,
    });

    if (iter > 2 && reassigned === 0 && maxShift < 0.001) break;
  }

  const finalInertia = iterationTrace[iterationTrace.length - 1]?.inertia ?? 0;
  return { assignments, centroids, iterationTrace, inertia: finalInertia };
}

// Compute fast accurate Silhouette & Davies-Bouldin using stratified reference set per cluster (sub-5ms)
function computeSeparationQuality(
  vecs: number[][],
  assignments: number[],
  centroids: number[][],
  k: number,
  metric: DistanceMetricId
): {
  avgSilhouette: number;
  daviesBouldin: number;
  perStockSil: number[];
  perStockD1: number[];
  perStockD2: number[];
  perStockAltC: number[];
} {
  const n = vecs.length;
  const membersByC: number[][] = Array.from({ length: k }, () => []);
  for (let i = 0; i < n; i++) membersByC[assignments[i]].push(i);

  // Build deterministic stratified reference indices (up to 48 per cluster -> ~300 total)
  const refByC: number[][] = membersByC.map((arr) => {
    if (arr.length <= 48) return arr;
    const step = arr.length / 48;
    const picked: number[] = [];
    for (let j = 0; j < 48; j++) picked.push(arr[Math.floor(j * step)]);
    return picked;
  });

  const perStockSil = new Array(n).fill(0);
  const perStockD1 = new Array(n).fill(0);
  const perStockD2 = new Array(n).fill(0);
  const perStockAltC = new Array(n).fill(0);

  let silSum = 0;

  for (let i = 0; i < n; i++) {
    const cOwn = assignments[i];
    // Distance to assigned vs nearest alternative centroid
    let d1 = Infinity;
    let d2 = Infinity;
    let altC = (cOwn + 1) % k;
    for (let c = 0; c < k; c++) {
      const dc = vectorDistance(vecs[i], centroids[c], metric);
      if (c === cOwn) {
        d1 = dc;
      } else if (dc < d2) {
        d2 = dc;
        altC = c;
      }
    }
    perStockD1[i] = d1;
    perStockD2[i] = d2 === Infinity ? d1 : d2;
    perStockAltC[i] = altC;

    // Intra-cluster distance a(i)
    const ownRefs = refByC[cOwn];
    let aSum = 0;
    let aCnt = 0;
    for (const rIdx of ownRefs) {
      if (rIdx === i) continue;
      aSum += vectorDistance(vecs[i], vecs[rIdx], metric);
      aCnt++;
    }
    const a = aCnt > 0 ? aSum / aCnt : 0;

    // Nearest-cluster distance b(i)
    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c === cOwn || refByC[c].length === 0) continue;
      let cSum = 0;
      for (const rIdx of refByC[c]) {
        cSum += vectorDistance(vecs[i], vecs[rIdx], metric);
      }
      const avgD = cSum / refByC[c].length;
      if (avgD < b) b = avgD;
    }
    if (!Number.isFinite(b)) b = a;

    const s = Math.max(a, b) > 1e-9 ? (b - a) / Math.max(a, b) : 0;
    perStockSil[i] = clamp(s, -1, 1);
    silSum += perStockSil[i];
  }

  // Davies-Bouldin Index
  const scatter = new Array(k).fill(0);
  for (let c = 0; c < k; c++) {
    const mem = membersByC[c];
    if (mem.length === 0) continue;
    let sum = 0;
    for (const i of mem) sum += perStockD1[i];
    scatter[c] = sum / mem.length;
  }
  let dbSum = 0;
  let activeClusters = 0;
  for (let i = 0; i < k; i++) {
    if (membersByC[i].length === 0) continue;
    let maxRatio = 0;
    for (let j = 0; j < k; j++) {
      if (i === j || membersByC[j].length === 0) continue;
      const distC = Math.max(1e-6, vectorDistance(centroids[i], centroids[j], metric));
      const ratio = (scatter[i] + scatter[j]) / distC;
      if (ratio > maxRatio) maxRatio = ratio;
    }
    dbSum += maxRatio;
    activeClusters++;
  }

  return {
    avgSilhouette: Number((silSum / Math.max(1, n)).toFixed(3)),
    daviesBouldin: Number((dbSum / Math.max(1, activeClusters)).toFixed(3)),
    perStockSil,
    perStockD1,
    perStockD2,
    perStockAltC,
  };
}

function deriveClusterArchetypeLabel(
  clusterIdx: number,
  k: number,
  avgVol: number,
  avgMom: number,
  medianVol: number
): string {
  const volRatio = avgVol / Math.max(5, medianVol);
  const momTag = avgMom >= 8 ? '強動能' : avgMom >= 2 ? '溫和成長' : avgMom <= -2 ? '均值回歸／承壓' : '盤整價值';
  if (volRatio < 0.72) return `低波防禦 · ${momTag}`;
  if (volRatio < 0.92) return `中低波穩健 · ${momTag}`;
  if (volRatio < 1.15) return `均衡成長 · ${momTag}`;
  if (volRatio < 1.38) return `中高波循環 · ${momTag}`;
  if (clusterIdx === k - 1 || volRatio >= 1.38) return `極端高波題材 · ${momTag}`;
  return `高彈性波動 · ${momTag}`;
}

function runClusteringAndDiagnostics(
  stocks: PreparedStock[],
  config: ClusteringConfig,
  trainDateRange: string,
  skipElbowSweep = false
): ClusteringDiagnostics {
  const n = stocks.length;
  const vecs = buildWeightedClusterVectors(stocks, config);
  const effectiveMetric: DistanceMetricId =
    config.algorithm === 'SPHERICAL_COSINE' ? 'COSINE' : config.distanceMetric;

  // 1. PCA projection
  const pca = compute2DPcaProjection(vecs);
  for (let i = 0; i < n; i++) {
    stocks[i].pcaX = pca.coords[i][0];
    stocks[i].pcaY = pca.coords[i][1];
  }

  // 2. Fit requested clustering config
  const fit = fitClusteringCore(vecs, config.k, config);

  // Re-index clusters 0..K-1 sorted by average Train annual volatility (lowest -> highest)
  const rawVolByCluster = Array.from({ length: config.k }, (_, c) => {
    const members = stocks.filter((_s, idx) => fit.assignments[idx] === c);
    const avgVol =
      members.length > 0
        ? members.reduce((sum, m) => sum + m.rawFeatures.annualVol, 0) / members.length
        : c * 15;
    return { oldId: c, avgVol };
  });
  rawVolByCluster.sort((a, b) => a.avgVol - b.avgVol);
  const oldToNew = new Map<number, number>();
  const orderedCentroids: number[][] = new Array(config.k);
  rawVolByCluster.forEach((item, newId) => {
    oldToNew.set(item.oldId, newId);
    orderedCentroids[newId] = fit.centroids[item.oldId];
  });

  const remappedAssignments = fit.assignments.map((oldId) => oldToNew.get(oldId) ?? 0);

  // 3. Separation quality for active K
  const qual = computeSeparationQuality(
    vecs,
    remappedAssignments,
    orderedCentroids,
    config.k,
    effectiveMetric
  );

  for (let i = 0; i < n; i++) {
    stocks[i].clusterId = remappedAssignments[i];
    stocks[i].distAssigned = Number(qual.perStockD1[i].toFixed(3));
    stocks[i].distNearestAlt = Number(qual.perStockD2[i].toFixed(3));
    stocks[i].nearestAltClusterId = qual.perStockAltC[i];
    stocks[i].silhouette = Number(qual.perStockSil[i].toFixed(3));
  }

  // Compute median volatility for descriptive cluster naming
  const sortedVols = stocks.map((s) => s.rawFeatures.annualVol).sort((a, b) => a - b);
  const medianVol = sortedVols[Math.floor(n / 2)] ?? 25;

  const perClusterQuality: PerClusterQualityRow[] = [];
  for (let c = 0; c < config.k; c++) {
    const members = stocks.filter((s) => s.clusterId === c);
    const mc = members.length;
    const avgVol = mc > 0 ? members.reduce((s, m) => s + m.rawFeatures.annualVol, 0) / mc : 0;
    const avgMom = mc > 0 ? members.reduce((s, m) => s + m.rawFeatures.momentum, 0) / mc : 0;
    const avgSil = mc > 0 ? members.reduce((s, m) => s + m.silhouette, 0) / mc : 0;
    const minSil = mc > 0 ? Math.min(...members.map((m) => m.silhouette)) : 0;
    const withinVar =
      mc > 0 ? members.reduce((s, m) => s + m.distAssigned * m.distAssigned, 0) / mc : 0;
    const boundaryCount = members.filter(
      (m) => m.distNearestAlt - m.distAssigned < 0.35 || m.silhouette < 0.1
    ).length;

    const archetype = deriveClusterArchetypeLabel(c, config.k, avgVol, avgMom, medianVol);
    perClusterQuality.push({
      clusterId: c,
      modelName: `群組 ${c + 1} 模型`,
      label: `群組 ${c + 1}（${archetype}）`,
      color: CLUSTER_PALETTE_10[c % CLUSTER_PALETTE_10.length],
      memberCount: mc,
      withinVariance: Number(withinVar.toFixed(3)),
      avgSilhouette: Number(avgSil.toFixed(3)),
      minSilhouette: Number(minSil.toFixed(3)),
      boundaryStockCount: boundaryCount,
    });
  }

  // 4. Elbow & Silhouette sweep across K = 2..10
  const elbowCurve: ElbowCurvePoint[] = [];
  if (!skipElbowSweep) {
    for (let testK = 2; testK <= 10; testK++) {
      if (testK === config.k) {
        elbowCurve.push({
          k: testK,
          inertia: fit.inertia,
          avgSilhouette: qual.avgSilhouette,
          daviesBouldin: qual.daviesBouldin,
        });
      } else {
        const kConfig: ClusteringConfig = {
          ...config,
          k: testK,
          maxIterations: Math.min(20, config.maxIterations),
        };
        const sweepFit = fitClusteringCore(vecs, testK, kConfig);
        const sweepQual = computeSeparationQuality(
          vecs,
          sweepFit.assignments,
          sweepFit.centroids,
          testK,
          effectiveMetric
        );
        elbowCurve.push({
          k: testK,
          inertia: sweepFit.inertia,
          avgSilhouette: sweepQual.avgSilhouette,
          daviesBouldin: sweepQual.daviesBouldin,
        });
      }
    }
  }

  const boundaryAudit: StockBoundaryAuditRow[] = stocks
    .map((s) => ({
      code: s.rec.code,
      name: s.rec.name,
      market: s.rec.market,
      sector: s.rec.sector,
      assignedClusterId: s.clusterId,
      assignedModelName: `群組 ${s.clusterId + 1} 模型`,
      nearestAltClusterId: s.nearestAltClusterId,
      nearestAltModelName: `群組 ${s.nearestAltClusterId + 1} 模型`,
      distAssigned: s.distAssigned,
      distNearestAlt: s.distNearestAlt,
      margin: Number((s.distNearestAlt - s.distAssigned).toFixed(3)),
      silhouette: s.silhouette,
      pcaX: s.pcaX,
      pcaY: s.pcaY,
      features: s.rawFeatures,
    }))
    .sort((a, b) => a.margin - b.margin);

  return {
    config,
    eligibleStockCount: n,
    trainDateRange,
    avgSilhouette: qual.avgSilhouette,
    daviesBouldin: qual.daviesBouldin,
    finalInertia: fit.inertia,
    convergedIterations: fit.iterationTrace.length,
    explainedPcaVariancePct: pca.explainedVariancePct,
    elbowCurve,
    iterationTrace: fit.iterationTrace,
    perClusterQuality,
    boundaryAudit,
  };
}

interface StockPassTelemetry {
  avgReward: number;
  avgTdLoss: number;
  avgQ: [number, number, number];
  actionPct: [number, number, number];
}

function trainUnifiedAgentOnStockPaths(
  stocks: PreparedStock[],
  featureMeans: number[],
  featureStds: number[],
  config: TrainConfig,
  agent: UnifiedRLAgent,
  pass: number,
  epsilon: number,
  collectPerStock?: Map<string, StockPassTelemetry>
): { avgReward: number; avgTdLoss: number } {
  const alpha = config.learningRate;
  const gamma = config.gamma;
  const txRate = config.txCostBps / 10000;
  let totalReward = 0;
  let totalTdLoss = 0;
  let steps = 0;

  for (const st of stocks) {
    const trainRows = st.rows.filter((r) => r.split === 'TRAIN');
    if (trainRows.length < 30) continue;

    let stReward = 0;
    let stTdLoss = 0;
    let stSteps = 0;
    const stActions: [number, number, number] = [0, 0, 0];
    const stQSums: [number, number, number] = [0, 0, 0];

    let prevPos = 0;
    for (let t = 25; t < trainRows.length - 1; t++) {
      const phi = standardizeState(extractRawState(trainRows[t]), featureMeans, featureStds);
      const nextPhi = standardizeState(extractRawState(trainRows[t + 1]), featureMeans, featureStds);
      const nextRet = clamp(trainRows[t + 1].ret1dPct / 100, -0.1, 0.1);

      if (collectPerStock) {
        const preScores = getAgentActionScores(agent, phi);
        stQSums[0] += preScores[0];
        stQSums[1] += preScores[1];
        stQSums[2] += preScores[2];
      }

      const detHash =
        (((t + pass * 131) * 2654435761 + st.rec.code.charCodeAt(0) * 97) >>> 0) / 4294967295;

      let actionIdx: number;
      let probsCurr: number[] | null = null;

      if (agent.arch === 'ACTOR_CRITIC_PPO') {
        probsCurr = softmax3([dot(agent.Q[0], phi), dot(agent.Q[1], phi), dot(agent.Q[2], phi)]);
        if (detHash < probsCurr[0]) actionIdx = 0;
        else if (detHash < probsCurr[0] + probsCurr[1]) actionIdx = 1;
        else actionIdx = 2;
      } else {
        if (detHash < epsilon) {
          actionIdx = Math.floor((detHash / Math.max(1e-6, epsilon)) * 3) % 3;
        } else {
          actionIdx = selectGreedyAction(agent, phi);
        }
      }

      const pos = ACTIONS[actionIdx];
      const turnoverPenalty = pos !== prevPos ? txRate : 0;
      const netRet = pos * nextRet - turnoverPenalty;
      const reward = netRet * 100 - 0.12 * Math.max(0, -netRet * 100);

      let tdError = 0;

      if (agent.arch === 'TD_Q_LEARNING') {
        const currentQ = dot(agent.Q[actionIdx], phi);
        const nextBest = Math.max(
          dot(agent.Q[0], nextPhi),
          dot(agent.Q[1], nextPhi),
          dot(agent.Q[2], nextPhi)
        );
        tdError = clamp(reward + gamma * nextBest - currentQ, -1.5, 1.5);
        for (let j = 0; j < FEATURE_DIM; j++) {
          agent.Q[actionIdx][j] = agent.Q[actionIdx][j] * (1 - 1e-4) + alpha * tdError * phi[j];
        }
      } else if (agent.arch === 'DOUBLE_Q_LEARNING') {
        const updatePrimary = (t + pass) % 2 === 0;
        if (updatePrimary) {
          const currentQ = dot(agent.Q[actionIdx], phi);
          const aStar = argmaxActionFromVals([
            dot(agent.Q[0], nextPhi),
            dot(agent.Q[1], nextPhi),
            dot(agent.Q[2], nextPhi),
          ]);
          const targetVal = dot(agent.Q2[aStar], nextPhi);
          tdError = clamp(reward + gamma * targetVal - currentQ, -1.5, 1.5);
          for (let j = 0; j < FEATURE_DIM; j++) {
            agent.Q[actionIdx][j] = agent.Q[actionIdx][j] * (1 - 1e-4) + alpha * tdError * phi[j];
          }
        } else {
          const currentQ2 = dot(agent.Q2[actionIdx], phi);
          const bStar = argmaxActionFromVals([
            dot(agent.Q2[0], nextPhi),
            dot(agent.Q2[1], nextPhi),
            dot(agent.Q2[2], nextPhi),
          ]);
          const targetVal = dot(agent.Q[bStar], nextPhi);
          tdError = clamp(reward + gamma * targetVal - currentQ2, -1.5, 1.5);
          for (let j = 0; j < FEATURE_DIM; j++) {
            agent.Q2[actionIdx][j] =
              agent.Q2[actionIdx][j] * (1 - 1e-4) + alpha * tdError * phi[j];
          }
        }
      } else if (agent.arch === 'SARSA_ON_POLICY') {
        const currentQ = dot(agent.Q[actionIdx], phi);
        const nextQVals = [
          dot(agent.Q[0], nextPhi),
          dot(agent.Q[1], nextPhi),
          dot(agent.Q[2], nextPhi),
        ];
        const greedyNext = argmaxActionFromVals(nextQVals);
        let expectedNextQ = 0;
        for (let a = 0; a < 3; a++) {
          const piProb = a === greedyNext ? 1 - epsilon + epsilon / 3 : epsilon / 3;
          expectedNextQ += piProb * nextQVals[a];
        }
        tdError = clamp(reward + gamma * expectedNextQ - currentQ, -1.5, 1.5);
        for (let j = 0; j < FEATURE_DIM; j++) {
          agent.Q[actionIdx][j] = agent.Q[actionIdx][j] * (1 - 1e-4) + alpha * tdError * phi[j];
        }
      } else {
        const vCurr = dot(agent.criticV, phi);
        const vNext = dot(agent.criticV, nextPhi);
        const advantage = clamp(reward + gamma * vNext - vCurr, -1.5, 1.5);
        tdError = advantage;

        for (let j = 0; j < FEATURE_DIM; j++) {
          agent.criticV[j] =
            agent.criticV[j] * (1 - 1e-4) + alpha * 1.4 * advantage * phi[j];
        }

        const probs = probsCurr ?? [0.333, 0.334, 0.333];
        const clippedAdv = clamp(advantage, -1.1, 1.1);
        for (let a = 0; a < 3; a++) {
          const indicator = a === actionIdx ? 1 : 0;
          const gradFactor = (indicator - probs[a]) * clippedAdv;
          for (let j = 0; j < FEATURE_DIM; j++) {
            agent.Q[a][j] = clamp(
              agent.Q[a][j] * (1 - 1e-4) + alpha * 0.85 * gradFactor * phi[j],
              -4,
              4
            );
          }
        }
      }

      const predRetPct = dot(agent.V, phi);
      const retErrPct = clamp(trainRows[t + 1].ret1dPct - predRetPct, -10, 10);
      for (let j = 0; j < FEATURE_DIM; j++) {
        agent.V[j] = agent.V[j] * (1 - 1e-4) + alpha * 0.5 * retErrPct * phi[j];
      }

      prevPos = pos;
      totalReward += reward;
      totalTdLoss += Math.abs(tdError);
      steps++;

      if (collectPerStock) {
        stActions[actionIdx]++;
        stReward += reward;
        stTdLoss += Math.abs(tdError);
        stSteps++;
      }
    }

    if (collectPerStock && stSteps > 0) {
      collectPerStock.set(st.rec.code, {
        avgReward: Number((stReward / stSteps).toFixed(4)),
        avgTdLoss: Number((stTdLoss / stSteps).toFixed(4)),
        avgQ: [
          Number((stQSums[0] / stSteps).toFixed(4)),
          Number((stQSums[1] / stSteps).toFixed(4)),
          Number((stQSums[2] / stSteps).toFixed(4)),
        ],
        actionPct: [
          Number(((stActions[0] / stSteps) * 100).toFixed(1)),
          Number(((stActions[1] / stSteps) * 100).toFixed(1)),
          Number(((stActions[2] / stSteps) * 100).toFixed(1)),
        ],
      });
    }
  }

  return {
    avgReward: steps > 0 ? Number((totalReward / steps).toFixed(4)) : 0,
    avgTdLoss: steps > 0 ? Number((totalTdLoss / steps).toFixed(4)) : 0,
  };
}

function evaluateFrozenAgent(
  stocks: PreparedStock[],
  split: 'TEST' | 'RESERVE',
  featureMeans: number[],
  featureStds: number[],
  agent: UnifiedRLAgent,
  txCostBps: number
): {
  metrics: ModelEvalMetrics;
  dates: string[];
  equityCurve: number[];
  perStock: Map<string, { cumRetPct: number; dirAcc: number; rmsePct: number; sharpe: number }>;
  actionCounts: [number, number, number];
} {
  const txRate = txCostBps / 10000;
  const dailyPortfolioRets = new Map<string, number[]>();
  const perStock = new Map<
    string,
    { cumRetPct: number; dirAcc: number; rmsePct: number; sharpe: number }
  >();

  let sqErrSum = 0;
  let absErrSum = 0;
  let dirCorrect = 0;
  let predCount = 0;
  let winTrades = 0;
  let totalTrades = 0;
  const actionCounts: [number, number, number] = [0, 0, 0];

  for (const st of stocks) {
    const allRows = st.rows;
    const indices: number[] = [];
    for (let i = 25; i < allRows.length - 1; i++) {
      if (allRows[i].split === split) indices.push(i);
    }
    if (indices.length === 0) continue;

    let prevPos = 0;
    let stockEq = 1.0;
    let stockSqErr = 0;
    let stockDirOk = 0;
    const stockDailyRets: number[] = [];

    for (const t of indices) {
      const phi = standardizeState(extractRawState(allRows[t]), featureMeans, featureStds);
      const actionIdx = selectGreedyAction(agent, phi);
      actionCounts[actionIdx]++;
      const pos = ACTIONS[actionIdx];

      const actualRetPct = clamp(allRows[t + 1].ret1dPct, -10, 10);
      const actualRet = actualRetPct / 100;
      const predRetPct = clamp(dot(agent.V, phi), -5, 5);

      const err = actualRetPct - predRetPct;
      sqErrSum += err * err;
      absErrSum += Math.abs(err);
      stockSqErr += err * err;

      const predDir = pos !== 0 ? pos : predRetPct >= 0 ? 1 : -1;
      const actualDir = actualRetPct >= 0 ? 1 : -1;
      if (predDir === actualDir) {
        dirCorrect++;
        stockDirOk++;
      }
      predCount++;

      const txPenalty = pos !== prevPos ? txRate : 0;
      const netRet = pos * actualRet - txPenalty;
      stockEq *= 1 + netRet;
      stockDailyRets.push(netRet);

      if (pos !== 0) {
        totalTrades++;
        if (netRet > 0) winTrades++;
      }

      const dKey = allRows[t + 1].date;
      if (!dailyPortfolioRets.has(dKey)) dailyPortfolioRets.set(dKey, []);
      dailyPortfolioRets.get(dKey)!.push(netRet);

      prevPos = pos;
    }

    const sDays = stockDailyRets.length;
    const sMean = sDays > 0 ? stockDailyRets.reduce((a, b) => a + b, 0) / sDays : 0;
    const sVar =
      sDays > 1
        ? stockDailyRets.reduce((a, b) => a + (b - sMean) ** 2, 0) / (sDays - 1)
        : 0;
    const sStd = Math.sqrt(sVar);
    const sSharpe = sStd > 1e-7 ? (sMean / sStd) * Math.sqrt(252) : 0;

    perStock.set(st.rec.code, {
      cumRetPct: Number(((stockEq - 1) * 100).toFixed(2)),
      dirAcc: Number(((stockDirOk / Math.max(1, indices.length)) * 100).toFixed(1)),
      rmsePct: Number(Math.sqrt(stockSqErr / Math.max(1, indices.length)).toFixed(3)),
      sharpe: Number(sSharpe.toFixed(3)),
    });
  }

  const dates = Array.from(dailyPortfolioRets.keys()).sort();
  const portDailyRets = dates.map((d) => {
    const arr = dailyPortfolioRets.get(d)!;
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  });

  const equityCurve: number[] = [];
  let eq = 100;
  let peak = 100;
  let maxDD = 0;

  for (const r of portDailyRets) {
    eq = eq * (1 + r);
    equityCurve.push(Number(eq.toFixed(2)));
    if (eq > peak) peak = eq;
    const dd = peak > 0 ? ((eq - peak) / peak) * 100 : 0;
    if (dd < maxDD) maxDD = dd;
  }

  const nDays = portDailyRets.length;
  const meanDaily = nDays > 0 ? portDailyRets.reduce((a, b) => a + b, 0) / nDays : 0;
  const varDaily =
    nDays > 1
      ? portDailyRets.reduce((a, b) => a + (b - meanDaily) ** 2, 0) / (nDays - 1)
      : 0;
  const stdDaily = Math.sqrt(varDaily);
  const sharpeRatio = stdDaily > 1e-7 ? (meanDaily / stdDaily) * Math.sqrt(252) : 0;
  const cumulativeReturnPct = eq - 100;
  const annualReturnPct = nDays > 0 ? (Math.pow(eq / 100, 252 / nDays) - 1) * 100 : 0;

  return {
    metrics: {
      rmsePct: Number(Math.sqrt(sqErrSum / Math.max(1, predCount)).toFixed(3)),
      maePct: Number((absErrSum / Math.max(1, predCount)).toFixed(3)),
      directionalAccuracy: Number(((dirCorrect / Math.max(1, predCount)) * 100).toFixed(2)),
      sharpeRatio: Number(sharpeRatio.toFixed(2)),
      annualReturnPct: Number(annualReturnPct.toFixed(2)),
      cumulativeReturnPct: Number(cumulativeReturnPct.toFixed(2)),
      maxDrawdownPct: Number(maxDD.toFixed(2)),
      winRatePct: Number(((winTrades / Math.max(1, totalTrades)) * 100).toFixed(1)),
      sampleDays: nDays,
    },
    dates,
    equityCurve,
    perStock,
    actionCounts,
  };
}

export const DEFAULT_TRAIN_CONFIG: TrainConfig = {
  rlArchitecture: 'TD_Q_LEARNING',
  trainPct: 60,
  testPct: 25,
  reservePct: 15,
  minTradingDays: 750,
  learningRate: 0.008,
  gamma: 0.92,
  passes: 8,
  txCostBps: 14,
  clustering: DEFAULT_CLUSTERING_CONFIG,
};

const RL_BUNDLE_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'rl-latest-bundle.json');
const CROSS_MATRIX_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'rl-cross-matrix.json');

interface TrainedBundle {
  result: RealExperimentResult;
  clusterAgents: UnifiedRLAgent[];
  gammaAgent: UnifiedRLAgent;
  featureMeans: number[];
  featureStds: number[];
  preparedByCode: Map<string, PreparedStock> | null;
}

let latestExperimentCache: RealExperimentResult | null = null;
let latestTrainedBundle: TrainedBundle | null = null;
let latestCrossMatrix: CrossFactorMatrixResult | null = null;
let cachesHydrated = false;
let crossJobState: CrossFactorJobStatus = {
  jobId: '',
  running: false,
  completedCount: 0,
  totalCount: 4,
  currentArch: null,
  error: null,
  result: null,
};

function normalizeLegacyGroupText(text: string): string {
  return text
    .replace(/^(\d+)號模型$/, '群組 $1 模型')
    .replace(/Gamma 模型/g, '未分群之對照模型')
    .replace(/聚落\s*(\d+)/g, '群組 $1')
    .replace(/聚落/g, '群組');
}

function normalizeLegacyLabelsInExperiment(exp: RealExperimentResult): RealExperimentResult {
  if (exp.clusteringDiagnostics) {
    exp.clusteringDiagnostics.perClusterQuality?.forEach((q) => {
      q.modelName = `群組 ${q.clusterId + 1} 模型`;
      q.label = normalizeLegacyGroupText(q.label);
    });
    exp.clusteringDiagnostics.boundaryAudit?.forEach((b) => {
      b.assignedModelName = `群組 ${b.assignedClusterId + 1} 模型`;
      b.nearestAltModelName = `群組 ${b.nearestAltClusterId + 1} 模型`;
    });
  }
  exp.clusters?.forEach((c) => {
    c.modelName = `群組 ${c.clusterId + 1} 模型`;
    c.label = normalizeLegacyGroupText(c.label);
  });
  exp.stockResults?.forEach((s) => {
    s.modelName = `群組 ${s.clusterId + 1} 模型`;
  });
  if (exp.policySnapshots) {
    exp.policySnapshots.clusterModels?.forEach((m) => {
      if (typeof m.clusterId === 'number') {
        m.modelName = `群組 ${m.clusterId + 1} 模型`;
      }
    });
    if (exp.policySnapshots.gammaModel) {
      exp.policySnapshots.gammaModel.modelName = '未分群之對照模型';
    }
  }
  return exp;
}

function normalizeLegacyLabelsInMatrix(matrix: CrossFactorMatrixResult): CrossFactorMatrixResult {
  matrix.cells?.forEach((cell) => {
    cell.modelName = `群組 ${cell.clusterId + 1} 模型`;
    cell.clusterLabel = normalizeLegacyGroupText(cell.clusterLabel);
  });
  matrix.bestFitByCluster?.forEach((b) => {
    b.modelName = `群組 ${b.clusterId + 1} 模型`;
    b.clusterLabel = normalizeLegacyGroupText(b.clusterLabel);
  });
  if (matrix.interactionStats?.bestPairClusterName) {
    matrix.interactionStats.bestPairClusterName = normalizeLegacyGroupText(
      matrix.interactionStats.bestPairClusterName
    );
  }
  if (matrix.anova?.metrics) {
    for (const tbl of Object.values(matrix.anova.metrics)) {
      if (!tbl) continue;
      tbl.rows?.forEach((r) => {
        if (r.termId === 'factorB') {
          r.label = '因子 B（有無分群策略：分群獨立訓練模型 vs. 未分群之對照模型）';
        } else if (r.termId === 'factorC') {
          r.label = '因子 C（強化學習架構）';
        } else if (r.termId === 'cluster') {
          r.label = '群組分層（群組 1～K）';
        } else if (r.termId === 'bxC') {
          r.label = '交互作用 B × C（有無分群策略 × 強化學習架構）';
        } else if (r.termId === 'bxCluster') {
          r.label = '交互作用 B × 群組（H₁ 群組異質性）';
        } else if (r.termId === 'cxCluster') {
          r.label = '交互作用 C × 群組（架構適配差異）';
        } else if (r.termId === 'bxCxCluster') {
          r.label = '三階交互 B × C × 群組（完整三因子）';
        }
      });
      tbl.clusterPairedTests?.forEach((c) => {
        c.modelName = `群組 ${c.clusterId + 1} 模型`;
        c.clusterLabel = normalizeLegacyGroupText(c.clusterLabel);
      });
    }
  }
  return matrix;
}

function hydrateRLCachesFromDisk(): void {
  if (cachesHydrated) return;
  cachesHydrated = true;

  try {
    if (fs.existsSync(RL_BUNDLE_CACHE_FILE)) {
      const raw = fs.readFileSync(RL_BUNDLE_CACHE_FILE, 'utf8');
      const parsed = JSON.parse(raw) as {
        result?: RealExperimentResult;
        clusterAgents?: UnifiedRLAgent[];
        gammaAgent?: UnifiedRLAgent;
        featureMeans?: number[];
        featureStds?: number[];
      };
      if (
        parsed?.result &&
        Array.isArray(parsed.clusterAgents) &&
        parsed.gammaAgent &&
        Array.isArray(parsed.featureMeans) &&
        Array.isArray(parsed.featureStds)
      ) {
        const normalized = normalizeLegacyLabelsInExperiment(parsed.result);
        latestExperimentCache = normalized;
        latestTrainedBundle = {
          result: normalized,
          clusterAgents: parsed.clusterAgents,
          gammaAgent: parsed.gammaAgent,
          featureMeans: parsed.featureMeans,
          featureStds: parsed.featureStds,
          preparedByCode: null,
        };
      }
    }
  } catch {
    // Ignore corrupted bundle cache
  }

  try {
    if (fs.existsSync(CROSS_MATRIX_CACHE_FILE)) {
      const raw = fs.readFileSync(CROSS_MATRIX_CACHE_FILE, 'utf8');
      const parsed = JSON.parse(raw) as CrossFactorMatrixResult;
      if (parsed && Array.isArray(parsed.cells) && parsed.cells.length > 0) {
        const normalizedMatrix = normalizeLegacyLabelsInMatrix(parsed);
        latestCrossMatrix = normalizedMatrix;
        if (!crossJobState.running && !crossJobState.result) {
          crossJobState = {
            ...crossJobState,
            jobId: normalizedMatrix.runId || 'cached_matrix',
            result: normalizedMatrix,
          };
        }
      }
    }
  } catch {
    // Ignore corrupted cross matrix cache
  }
}

function saveRLBundleToDisk(bundle: Omit<TrainedBundle, 'preparedByCode'>): void {
  try {
    const dir = path.dirname(RL_BUNDLE_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(RL_BUNDLE_CACHE_FILE, JSON.stringify(bundle));
  } catch {
    // Non-fatal disk write error
  }
}

function saveCrossMatrixToDisk(matrix: CrossFactorMatrixResult): void {
  try {
    const dir = path.dirname(CROSS_MATRIX_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(CROSS_MATRIX_CACHE_FILE, JSON.stringify(matrix));
  } catch {
    // Non-fatal disk write error
  }
}

export function invalidateCrossFactorMatrixCache(): void {
  latestCrossMatrix = null;
  if (!crossJobState.running) {
    crossJobState = {
      jobId: '',
      running: false,
      completedCount: 0,
      totalCount: 4,
      currentArch: null,
      error: null,
      result: null,
    };
  }
  try {
    if (fs.existsSync(CROSS_MATRIX_CACHE_FILE)) {
      fs.unlinkSync(CROSS_MATRIX_CACHE_FILE);
    }
  } catch {
    // Non-fatal unlink error
  }
}

export function getLatestExperimentResult(): RealExperimentResult | null {
  hydrateRLCachesFromDisk();
  return latestExperimentCache;
}

export function getLatestCrossFactorMatrix(): CrossFactorMatrixResult | null {
  hydrateRLCachesFromDisk();
  return latestCrossMatrix;
}

export function getCrossFactorJobStatus(): CrossFactorJobStatus {
  hydrateRLCachesFromDisk();
  return crossJobState;
}

function prepareEligibleUniverse(
  trainPct: number,
  testPct: number,
  minTradingDays: number,
  momentumWindow: 20 | 60 | 120
): {
  eligibleRecs: CachedTickerRecord[];
  excludedSample: RealExperimentResult['excludedSample'];
  calendar: string[];
  splitBoundaries: RealExperimentResult['splitBoundaries'];
  prepared: PreparedStock[];
} {
  const allCached = getAllCachedSeries();
  const eligibleRecs: CachedTickerRecord[] = [];
  const excludedSample: RealExperimentResult['excludedSample'] = [];

  for (const rec of allCached) {
    if (rec.bars.length >= minTradingDays) {
      eligibleRecs.push(rec);
    } else {
      excludedSample.push({
        code: rec.code,
        name: rec.name,
        market: rec.market,
        barCount: rec.bars.length,
        listingDate: rec.listingDate || rec.bars[0]?.date || '--',
        reason: `交易日數 ${rec.bars.length} < 門檻 ${minTradingDays} 日（剛掛牌／資料不足）`,
      });
    }
  }

  if (eligibleRecs.length < 12) {
    throw new Error(
      `目前符合至少 ${minTradingDays} 個交易日的企業僅 ${eligibleRecs.length} 檔，請降低門檻或先執行全市場歷史同步。`
    );
  }

  const longest = [...eligibleRecs].sort((a, b) => b.bars.length - a.bars.length)[0];
  const calendar = longest.bars.map((b) => b.date);
  const totalCalDays = calendar.length;

  const trainCutoffIdx = clamp(Math.floor((totalCalDays * trainPct) / 100), 60, totalCalDays - 40);
  const testCutoffIdx = clamp(
    Math.floor((totalCalDays * (trainPct + testPct)) / 100),
    trainCutoffIdx + 20,
    totalCalDays - 15
  );

  const trainStart = calendar[0];
  const trainEnd = calendar[trainCutoffIdx - 1];
  const testStart = calendar[trainCutoffIdx];
  const testEnd = calendar[testCutoffIdx - 1];
  const reserveStart = calendar[testCutoffIdx];
  const reserveEnd = calendar[totalCalDays - 1];

  const prepared: PreparedStock[] = eligibleRecs.map((rec) => {
    const rows = computeCausalProcessedRows(rec.bars, trainEnd, testEnd);
    const trainRows = rows.filter((r) => r.split === 'TRAIN');
    const rawFeatures = computeTrainFeatures(trainRows, momentumWindow);
    return {
      rec,
      rows,
      rawFeatures,
      featureVec: CLUSTER_FEATURE_KEYS.map((k) => rawFeatures[k]),
      pcaX: 0,
      pcaY: 0,
      clusterId: 0,
      distAssigned: 0,
      nearestAltClusterId: 0,
      distNearestAlt: 0,
      silhouette: 0,
    };
  });

  return {
    eligibleRecs,
    excludedSample,
    calendar,
    splitBoundaries: {
      trainStart,
      trainEnd,
      testStart,
      testEnd,
      reserveStart,
      reserveEnd,
      trainDays: trainCutoffIdx,
      testDays: testCutoffIdx - trainCutoffIdx,
      reserveDays: totalCalDays - testCutoffIdx,
    },
    prepared,
  };
}

// Fast standalone clustering + Elbow/Silhouette/Boundary diagnostic computation (<150ms)
export async function runClusteringDiagnosticsOnly(params: {
  clustering?: Partial<ClusteringConfig>;
  trainPct?: number;
  testPct?: number;
  minTradingDays?: number;
}): Promise<ClusteringDiagnostics> {
  await ensurePrioritySeedCached();
  const clustering = sanitizeClusteringConfig(params.clustering);
  const trainPct = clamp(Number(params.trainPct ?? 60), 40, 75);
  const testPct = clamp(Number(params.testPct ?? 25), 10, 95 - trainPct);
  const minTradingDays = clamp(Number(params.minTradingDays ?? 750), 250, 1150);

  const { splitBoundaries, prepared } = prepareEligibleUniverse(
    trainPct,
    testPct,
    minTradingDays,
    clustering.momentumWindowDays
  );

  return runClusteringAndDiagnostics(
    prepared,
    clustering,
    `${splitBoundaries.trainStart} ~ ${splitBoundaries.trainEnd}`
  );
}

function buildPolicySnapshot(
  modelId: string,
  modelName: string,
  clusterId: number | 'GAMMA',
  agent: UnifiedRLAgent,
  actionCounts: [number, number, number]
): ModelPolicySnapshot {
  const tot = actionCounts[0] + actionCounts[1] + actionCounts[2] || 1;
  return {
    modelId,
    modelName,
    clusterId,
    actionWeights: getEffectiveActionWeights(agent),
    lmsReturnWeights: agent.V.map((v) => Number(v.toFixed(4))),
    criticWeights:
      agent.arch === 'ACTOR_CRITIC_PPO'
        ? agent.criticV.map((v) => Number(v.toFixed(4)))
        : undefined,
    avgActionFreqPct: {
      defensive: Number(((actionCounts[0] / tot) * 100).toFixed(1)),
      cash: Number(((actionCounts[1] / tot) * 100).toFixed(1)),
      long: Number(((actionCounts[2] / tot) * 100).toFixed(1)),
    },
  };
}

function computeTrainFeatureStats(prepared: PreparedStock[]): {
  featureMeans: number[];
  featureStds: number[];
} {
  const featureMeans = new Array(FEATURE_DIM).fill(0);
  const featureStds = new Array(FEATURE_DIM).fill(1);
  let totalTrainObs = 0;

  for (const st of prepared) {
    const tr = st.rows.filter((r) => r.split === 'TRAIN');
    for (let t = 25; t < tr.length; t++) {
      const raw = extractRawState(tr[t]);
      for (let j = 1; j < FEATURE_DIM; j++) featureMeans[j] += raw[j];
      totalTrainObs++;
    }
  }
  if (totalTrainObs > 0) {
    for (let j = 1; j < FEATURE_DIM; j++) featureMeans[j] /= totalTrainObs;
  }

  const featureVars = new Array(FEATURE_DIM).fill(0);
  for (const st of prepared) {
    const tr = st.rows.filter((r) => r.split === 'TRAIN');
    for (let t = 25; t < tr.length; t++) {
      const raw = extractRawState(tr[t]);
      for (let j = 1; j < FEATURE_DIM; j++) featureVars[j] += (raw[j] - featureMeans[j]) ** 2;
    }
  }
  for (let j = 1; j < FEATURE_DIM; j++) {
    featureStds[j] = Math.max(1e-5, Math.sqrt(featureVars[j] / Math.max(1, totalTrainObs)));
  }

  return { featureMeans, featureStds };
}

function trainAndEvaluateSingleArchitecture(
  prepared: PreparedStock[],
  diagnostics: ClusteringDiagnostics,
  featureMeans: number[],
  featureStds: number[],
  config: TrainConfig
): {
  clusters: ClusterTrainResult[];
  stockResults: StockVerificationRow[];
  passTraces: TrainingPassTrace[];
  overallClusterRLTest: ModelEvalMetrics;
  overallGammaTest: ModelEvalMetrics;
  overallClusterRLReserve: ModelEvalMetrics;
  overallGammaReserve: ModelEvalMetrics;
  clusterAgents: UnifiedRLAgent[];
  gammaAgent: UnifiedRLAgent;
  policySnapshots: RealExperimentResult['policySnapshots'];
} {
  const K = config.clustering.k;
  const clusterAgents: UnifiedRLAgent[] = Array.from({ length: K }, () =>
    createUnifiedAgent(config.rlArchitecture)
  );
  const gammaAgent = createUnifiedAgent(config.rlArchitecture);

  const stocksByCluster: PreparedStock[][] = Array.from({ length: K }, (_, k) =>
    prepared.filter((s) => s.clusterId === k)
  );

  const passTraces: TrainingPassTrace[] = [];
  const clusterPass1Telemetry = new Map<string, StockPassTelemetry>();
  const clusterFinalTelemetry = new Map<string, StockPassTelemetry>();

  for (let pass = 1; pass <= config.passes; pass++) {
    const epsilon = Math.max(0.03, 0.32 * Math.pow(0.68, pass - 1));
    const clusterAvgRewards: Record<number, number> = {};
    let lossSum = 0;
    let activeClusters = 0;

    const collectMap =
      pass === 1
        ? clusterPass1Telemetry
        : pass === config.passes
          ? clusterFinalTelemetry
          : undefined;

    for (let k = 0; k < K; k++) {
      const members = stocksByCluster[k];
      if (members.length === 0) {
        clusterAvgRewards[k] = 0;
        continue;
      }
      const res = trainUnifiedAgentOnStockPaths(
        members,
        featureMeans,
        featureStds,
        config,
        clusterAgents[k],
        pass,
        epsilon,
        collectMap
      );
      clusterAvgRewards[k] = res.avgReward;
      lossSum += res.avgTdLoss;
      activeClusters++;
    }

    const gammaRes = trainUnifiedAgentOnStockPaths(
      prepared,
      featureMeans,
      featureStds,
      config,
      gammaAgent,
      pass,
      epsilon
    );

    passTraces.push({
      pass,
      clusterAvgRewards,
      gammaAvgReward: gammaRes.avgReward,
      clusterAvgTdLoss: Number((lossSum / Math.max(1, activeClusters)).toFixed(4)),
      gammaTdLoss: gammaRes.avgTdLoss,
    });
  }

  const clusters: ClusterTrainResult[] = [];
  const stockResults: StockVerificationRow[] = [];
  const clusterPolicySnapshots: ModelPolicySnapshot[] = [];

  for (let k = 0; k < K; k++) {
    const members = stocksByCluster[k];
    const mCount = members.length;
    const qMeta = diagnostics.perClusterQuality[k];

    const avg = (fn: (m: PreparedStock) => number) =>
      mCount > 0 ? members.reduce((s, m) => s + fn(m), 0) / mCount : 0;

    const cTest = evaluateFrozenAgent(
      members,
      'TEST',
      featureMeans,
      featureStds,
      clusterAgents[k],
      config.txCostBps
    );
    const gTest = evaluateFrozenAgent(
      members,
      'TEST',
      featureMeans,
      featureStds,
      gammaAgent,
      config.txCostBps
    );
    const cRes = evaluateFrozenAgent(
      members,
      'RESERVE',
      featureMeans,
      featureStds,
      clusterAgents[k],
      config.txCostBps
    );
    const gRes = evaluateFrozenAgent(
      members,
      'RESERVE',
      featureMeans,
      featureStds,
      gammaAgent,
      config.txCostBps
    );

    clusters.push({
      clusterId: k,
      modelName: `群組 ${k + 1} 模型`,
      label: qMeta?.label ?? `群組 ${k + 1}`,
      color: qMeta?.color ?? CLUSTER_PALETTE_10[k % CLUSTER_PALETTE_10.length],
      memberCount: mCount,
      memberCodes: members.map((m) => m.rec.code),
      representativeStocks: members.slice(0, 6).map((m) => ({
        code: m.rec.code,
        name: m.rec.name,
      })),
      centroid: {
        annualVolPct: Number(avg((m) => m.rawFeatures.annualVol).toFixed(2)),
        momentum60dPct: Number(avg((m) => m.rawFeatures.momentum).toFixed(2)),
        avgRet1dPct: Number(avg((m) => m.rawFeatures.meanRet1d).toFixed(3)),
        maxDrawdownPct: Number(avg((m) => m.rawFeatures.maxDrawdown).toFixed(2)),
        downsideVolPct: Number(avg((m) => m.rawFeatures.downsideVol).toFixed(2)),
        trendR2: Number(avg((m) => m.rawFeatures.trendR2).toFixed(3)),
        pcaX: Number(avg((m) => m.pcaX).toFixed(3)),
        pcaY: Number(avg((m) => m.pcaY).toFixed(3)),
        avgSilhouette: qMeta?.avgSilhouette ?? 0,
      },
      testMetrics: cTest.metrics,
      gammaOnClusterTest: gTest.metrics,
      reserveMetrics: cRes.metrics,
      gammaOnClusterReserve: gRes.metrics,
      testDates: cTest.dates,
      testEquityCurve: cTest.equityCurve,
      gammaTestEquityCurve: gTest.equityCurve,
      reserveDates: cRes.dates,
      reserveEquityCurve: cRes.equityCurve,
      gammaReserveEquityCurve: gRes.equityCurve,
    });

    clusterPolicySnapshots.push(
      buildPolicySnapshot(`C${k + 1}`, `群組 ${k + 1} 模型`, k, clusterAgents[k], cTest.actionCounts)
    );

    for (const m of members) {
      const ct = cTest.perStock.get(m.rec.code);
      const gt = gTest.perStock.get(m.rec.code);
      const cr = cRes.perStock.get(m.rec.code);
      const gr = gRes.perStock.get(m.rec.code);
      const p1 = clusterPass1Telemetry.get(m.rec.code);
      const pEnd = clusterFinalTelemetry.get(m.rec.code);
      const pass1R = p1?.avgReward ?? 0;
      const finalR = pEnd?.avgReward ?? 0;
      stockResults.push({
        code: m.rec.code,
        name: m.rec.name,
        market: m.rec.market,
        sector: m.rec.sector,
        clusterId: k,
        modelName: `群組 ${k + 1} 模型`,
        trainAnnualVolPct: Number(m.rawFeatures.annualVol.toFixed(2)),
        trainMom60dPct: Number(m.rawFeatures.momentum.toFixed(2)),
        trainMaxDrawdownPct: Number(m.rawFeatures.maxDrawdown.toFixed(2)),
        trainDownsideVolPct: Number(m.rawFeatures.downsideVol.toFixed(2)),
        trainTrendR2: Number(m.rawFeatures.trendR2.toFixed(3)),
        pcaX: m.pcaX,
        pcaY: m.pcaY,
        silhouette: m.silhouette,
        boundaryMargin: Number((m.distNearestAlt - m.distAssigned).toFixed(3)),
        nearestAltClusterId: m.nearestAltClusterId,
        testClusterReturnPct: ct?.cumRetPct ?? 0,
        testGammaReturnPct: gt?.cumRetPct ?? 0,
        testClusterDirAcc: ct?.dirAcc ?? 50,
        testGammaDirAcc: gt?.dirAcc ?? 50,
        reserveClusterReturnPct: cr?.cumRetPct ?? 0,
        reserveGammaReturnPct: gr?.cumRetPct ?? 0,
        outperformanceTestPct: Number(((ct?.cumRetPct ?? 0) - (gt?.cumRetPct ?? 0)).toFixed(2)),
        testClusterSharpe: ct?.sharpe ?? 0,
        testGammaSharpe: gt?.sharpe ?? 0,
        testClusterRmse: ct?.rmsePct ?? 0,
        testGammaRmse: gt?.rmsePct ?? 0,
        trainPass1Reward: pass1R,
        trainFinalReward: finalR,
        trainRewardDelta: Number((finalR - pass1R).toFixed(4)),
        trainLongPct: pEnd?.actionPct[2] ?? 0,
        trainDefensivePct: pEnd?.actionPct[0] ?? 0,
        trainFinalQSpread: pEnd
          ? Number((pEnd.avgQ[2] - pEnd.avgQ[0]).toFixed(4))
          : 0,
      });
    }
  }

  const overallGammaTestEval = evaluateFrozenAgent(
    prepared,
    'TEST',
    featureMeans,
    featureStds,
    gammaAgent,
    config.txCostBps
  );
  const overallGammaReserveEval = evaluateFrozenAgent(
    prepared,
    'RESERVE',
    featureMeans,
    featureStds,
    gammaAgent,
    config.txCostBps
  );

  const gammaPolicySnapshot = buildPolicySnapshot(
    'GAMMA',
    '未分群之對照模型',
    'GAMMA',
    gammaAgent,
    overallGammaTestEval.actionCounts
  );

  function aggregateClusterMetrics(key: 'testMetrics' | 'reserveMetrics'): ModelEvalMetrics {
    const active = clusters.filter((c) => c.memberCount > 0);
    const tot = active.reduce((s, c) => s + c.memberCount, 0) || 1;
    const weighted = (fn: (m: ModelEvalMetrics) => number) =>
      Number((active.reduce((s, c) => s + fn(c[key]) * c.memberCount, 0) / tot).toFixed(2));

    return {
      rmsePct: Number(
        (active.reduce((s, c) => s + c[key].rmsePct * c.memberCount, 0) / tot).toFixed(3)
      ),
      maePct: Number(
        (active.reduce((s, c) => s + c[key].maePct * c.memberCount, 0) / tot).toFixed(3)
      ),
      directionalAccuracy: weighted((m) => m.directionalAccuracy),
      sharpeRatio: weighted((m) => m.sharpeRatio),
      annualReturnPct: weighted((m) => m.annualReturnPct),
      cumulativeReturnPct: weighted((m) => m.cumulativeReturnPct),
      maxDrawdownPct: weighted((m) => m.maxDrawdownPct),
      winRatePct: weighted((m) => m.winRatePct),
      sampleDays: active[0]?.[key].sampleDays ?? 0,
    };
  }

  return {
    clusters,
    stockResults: stockResults.sort((a, b) => b.outperformanceTestPct - a.outperformanceTestPct),
    passTraces,
    overallClusterRLTest: aggregateClusterMetrics('testMetrics'),
    overallGammaTest: overallGammaTestEval.metrics,
    overallClusterRLReserve: aggregateClusterMetrics('reserveMetrics'),
    overallGammaReserve: overallGammaReserveEval.metrics,
    clusterAgents,
    gammaAgent,
    policySnapshots: {
      clusterModels: clusterPolicySnapshots,
      gammaModel: gammaPolicySnapshot,
    },
  };
}

export async function runRealClusterVsGammaExperiment(
  partialConfig?: Partial<TrainConfig>
): Promise<RealExperimentResult> {
  const startedAt = Date.now();
  await ensurePrioritySeedCached();
  const savedSettings = loadUserSettings();
  const savedHyper = savedSettings.rlHyperparams;

  const rawArch = partialConfig?.rlArchitecture ?? savedHyper?.rlArchitecture;
  const rlArchitecture: RLArchitectureId = VALID_ARCHS.includes(rawArch as RLArchitectureId)
    ? (rawArch as RLArchitectureId)
    : DEFAULT_TRAIN_CONFIG.rlArchitecture;

  const rawTrain = Number(partialConfig?.trainPct ?? savedHyper?.trainPct ?? DEFAULT_TRAIN_CONFIG.trainPct);
  const rawTest = Number(partialConfig?.testPct ?? savedHyper?.testPct ?? DEFAULT_TRAIN_CONFIG.testPct);
  const rawReserve = Number(partialConfig?.reservePct ?? (100 - rawTrain - rawTest));
  const sumPct = rawTrain + rawTest + rawReserve || 100;

  const normTrain = Math.round((rawTrain / sumPct) * 100);
  const normTest = Math.round((rawTest / sumPct) * 100);

  const clustering = sanitizeClusteringConfig(
    partialConfig?.clustering ??
      (savedSettings.source === 'user' ? savedSettings.clusteringConfig : undefined)
  );

  const config: TrainConfig = {
    rlArchitecture,
    trainPct: normTrain,
    testPct: normTest,
    reservePct: Math.max(5, 100 - normTrain - normTest),
    minTradingDays: clamp(
      Number(partialConfig?.minTradingDays ?? savedHyper?.minTradingDays ?? DEFAULT_TRAIN_CONFIG.minTradingDays),
      250,
      1150
    ),
    learningRate: clamp(
      Number(partialConfig?.learningRate ?? savedHyper?.learningRate ?? DEFAULT_TRAIN_CONFIG.learningRate),
      0.0005,
      0.05
    ),
    gamma: clamp(Number(partialConfig?.gamma ?? savedHyper?.gamma ?? DEFAULT_TRAIN_CONFIG.gamma), 0.5, 0.99),
    passes: clamp(
      Math.round(Number(partialConfig?.passes ?? savedHyper?.passes ?? DEFAULT_TRAIN_CONFIG.passes)),
      3,
      20
    ),
    txCostBps: clamp(
      Number(partialConfig?.txCostBps ?? savedHyper?.txCostBps ?? DEFAULT_TRAIN_CONFIG.txCostBps),
      0,
      50
    ),
    clustering,
  };

  const { eligibleRecs, excludedSample, calendar, splitBoundaries, prepared } =
    prepareEligibleUniverse(
      config.trainPct,
      config.testPct,
      config.minTradingDays,
      config.clustering.momentumWindowDays
    );

  const diagnostics = runClusteringAndDiagnostics(
    prepared,
    config.clustering,
    `${splitBoundaries.trainStart} ~ ${splitBoundaries.trainEnd}`
  );

  const { featureMeans, featureStds } = computeTrainFeatureStats(prepared);

  const trained = trainAndEvaluateSingleArchitecture(
    prepared,
    diagnostics,
    featureMeans,
    featureStds,
    config
  );

  const allCached = getAllCachedSeries();
  const result: RealExperimentResult = {
    runId: `exp_${Date.now()}`,
    runAt: new Date().toISOString(),
    durationMs: Date.now() - startedAt,
    config,
    totalCachedStocks: allCached.length,
    eligibleStockCount: eligibleRecs.length,
    excludedStockCount: excludedSample.length,
    excludedSample: excludedSample.slice(0, 40),
    masterCalendarDates: calendar,
    splitBoundaries,
    clusteringDiagnostics: diagnostics,
    policySnapshots: trained.policySnapshots,
    clusters: trained.clusters,
    overallClusterRLTest: trained.overallClusterRLTest,
    overallGammaTest: trained.overallGammaTest,
    overallClusterRLReserve: trained.overallClusterRLReserve,
    overallGammaReserve: trained.overallGammaReserve,
    passTraces: trained.passTraces,
    stockResults: trained.stockResults,
  };

  const preparedByCode = new Map<string, PreparedStock>();
  for (const s of prepared) preparedByCode.set(s.rec.code, s);

  latestExperimentCache = result;
  latestTrainedBundle = {
    result,
    clusterAgents: trained.clusterAgents,
    gammaAgent: trained.gammaAgent,
    featureMeans,
    featureStds,
    preparedByCode,
  };
  stockTrainingProfileCache.clear();
  saveRLBundleToDisk({
    result,
    clusterAgents: trained.clusterAgents,
    gammaAgent: trained.gammaAgent,
    featureMeans,
    featureStds,
  });

  // Keep user-settings disk persistence synchronized and invalidate stale cross-matrix / NLP caches
  saveUserSettings({
    clusteringConfig: config.clustering,
    rlHyperparams: {
      rlArchitecture: config.rlArchitecture,
      trainPct: config.trainPct,
      testPct: config.testPct,
      minTradingDays: config.minTradingDays,
      learningRate: config.learningRate,
      gamma: config.gamma,
      passes: config.passes,
      txCostBps: config.txCostBps,
    },
  });
  if (
    latestCrossMatrix &&
    !areClusteringConfigsEqual(latestCrossMatrix.clusteringConfig, config.clustering)
  ) {
    invalidateCrossFactorMatrixCache();
  }
  invalidateStaleNlpCache(result.runId);

  return result;
}

// Instant step-by-step stock decision trace on frozen Cluster vs Gamma agents (<5ms)
export async function traceStockDecisions(
  rawCode: string,
  split: 'TEST' | 'RESERVE'
): Promise<StockDecisionTraceResponse> {
  hydrateRLCachesFromDisk();
  if (!latestTrainedBundle) {
    await runRealClusterVsGammaExperiment();
  }
  const bundle = latestTrainedBundle;
  if (!bundle) {
    throw new Error('尚未完成強化學習模型訓練');
  }

  const code = String(rawCode ?? '').trim().toUpperCase();
  let st = bundle.preparedByCode?.get(code);
  if (!st) {
    // Reconstruct rows on demand for this single stock from cached 5Y bars (~1ms)
    const stockRes = bundle.result.stockResults.find((s) => s.code === code);
    const rec = getAllCachedSeries().find((r) => r.code === code);
    if (stockRes && rec) {
      const sb = bundle.result.splitBoundaries;
      const rows = computeCausalProcessedRows(rec.bars, sb.trainEnd, sb.testEnd);
      st = {
        rec,
        rows,
        rawFeatures: {
          annualVol: stockRes.trainAnnualVolPct,
          momentum: stockRes.trainMom60dPct,
          meanRet1d: 0,
          maxDrawdown: stockRes.trainMaxDrawdownPct,
          downsideVol: stockRes.trainDownsideVolPct,
          trendR2: stockRes.trainTrendR2,
        },
        featureVec: [],
        pcaX: stockRes.pcaX,
        pcaY: stockRes.pcaY,
        clusterId: stockRes.clusterId,
        distAssigned: 0,
        nearestAltClusterId: stockRes.nearestAltClusterId,
        distNearestAlt: 0,
        silhouette: stockRes.silhouette,
      };
    }
  }

  if (!st) {
    throw new Error(`在目前訓練合格名單中找不到代號 ${code}（可能因上市日數不足未納入訓練）`);
  }

  const clusterAgent = bundle.clusterAgents[st.clusterId];
  const gammaAgent = bundle.gammaAgent;
  if (!clusterAgent) {
    throw new Error(`找不到群組 ${st.clusterId + 1} 對應模型權重`);
  }

  const txRate = bundle.result.config.txCostBps / 10000;
  const clusterEffWeights = getEffectiveActionWeights(clusterAgent);
  const gammaEffWeights = getEffectiveActionWeights(gammaAgent);

  const indices: number[] = [];
  for (let i = 25; i < st.rows.length - 1; i++) {
    if (st.rows[i].split === split) indices.push(i);
  }

  let prevCPos = 0;
  let prevGPos = 0;
  let cEq = 100;
  let gEq = 100;
  let cDirOk = 0;
  let gDirOk = 0;

  const traceRows: StockDayTraceRow[] = [];

  for (const t of indices) {
    const r = st.rows[t];
    const nextR = st.rows[t + 1];
    const phi = standardizeState(extractRawState(r), bundle.featureMeans, bundle.featureStds);

    const cScores = getAgentActionScores(clusterAgent, phi);
    const gScores = getAgentActionScores(gammaAgent, phi);
    const cActIdx = argmaxActionFromVals(cScores);
    const gActIdx = argmaxActionFromVals(gScores);
    const cPos = ACTIONS[cActIdx];
    const gPos = ACTIONS[gActIdx];

    const cTurnBps = cPos !== prevCPos ? bundle.result.config.txCostBps : 0;
    const gTurnBps = gPos !== prevGPos ? bundle.result.config.txCostBps : 0;

    const actualRetPct = clamp(nextR.ret1dPct, -10, 10);
    const actualRet = actualRetPct / 100;

    const cNetRet = cPos * actualRet - cTurnBps / 10000;
    const gNetRet = gPos * actualRet - gTurnBps / 10000;
    cEq = cEq * (1 + cNetRet);
    gEq = gEq * (1 + gNetRet);

    const cPredRet = dot(clusterAgent.V, phi);
    const gPredRet = dot(gammaAgent.V, phi);
    const cPredDir = cPos !== 0 ? cPos : cPredRet >= 0 ? 1 : -1;
    const gPredDir = gPos !== 0 ? gPos : gPredRet >= 0 ? 1 : -1;
    const actualDir = actualRetPct >= 0 ? 1 : -1;
    if (cPredDir === actualDir) cDirOk++;
    if (gPredDir === actualDir) gDirOk++;

    const cContribs = phi.map((val, j) => Number((clusterEffWeights[cActIdx][j] * val).toFixed(4)));
    const gContribs = phi.map((val, j) => Number((gammaEffWeights[gActIdx][j] * val).toFixed(4)));

    // Dominant state driver (excluding bias index 0 if possible)
    let domIdx = 1;
    let maxAbs = -1;
    for (let j = 1; j < FEATURE_DIM; j++) {
      if (Math.abs(cContribs[j]) > maxAbs) {
        maxAbs = Math.abs(cContribs[j]);
        domIdx = j;
      }
    }

    const actionWord = cPos === 1 ? '多頭持倉(+1)' : cPos === -1 ? '防禦減碼(-1)' : '現金觀望(0)';
    const featLabel = RL_STATE_FEATURES[domIdx]?.shortLabel ?? '動能指標';
    const decisionSummary = `${actionWord} · 主導因子「${featLabel}」(貢獻 ${
      cContribs[domIdx] >= 0 ? '+' : ''
    }${cContribs[domIdx].toFixed(3)})`;

    traceRows.push({
      date: r.date,
      close: r.close,
      ret1dPct: r.ret1dPct,
      nextRet1dPct: nextR.ret1dPct,
      ret5dPct: r.ret5dPct,
      ret20dPct: r.ret20dPct,
      vol20dPct: r.vol20dPct,
      ma20GapPct: r.ma20GapPct,
      rsi14: r.rsi14,
      volumeRatio: r.volumeRatio,
      standardizedState: phi.map((v) => Number(v.toFixed(3))),
      clusterScores: [
        Number(cScores[0].toFixed(3)),
        Number(cScores[1].toFixed(3)),
        Number(cScores[2].toFixed(3)),
      ],
      gammaScores: [
        Number(gScores[0].toFixed(3)),
        Number(gScores[1].toFixed(3)),
        Number(gScores[2].toFixed(3)),
      ],
      clusterAction: cPos,
      gammaAction: gPos,
      clusterTurnoverBps: cTurnBps,
      gammaTurnoverBps: gTurnBps,
      clusterDailyRetPct: Number((cNetRet * 100).toFixed(3)),
      gammaDailyRetPct: Number((gNetRet * 100).toFixed(3)),
      clusterEquity: Number(cEq.toFixed(2)),
      gammaEquity: Number(gEq.toFixed(2)),
      clusterFeatureContrib: cContribs,
      gammaFeatureContrib: gContribs,
      dominantFeatureIdx: domIdx,
      decisionSummary,
    });

    prevCPos = cPos;
    prevGPos = gPos;
  }

  const sb = bundle.result.splitBoundaries;
  return {
    code: st.rec.code,
    name: st.rec.name,
    market: st.rec.market,
    sector: st.rec.sector,
    clusterId: st.clusterId,
    modelName: `群組 ${st.clusterId + 1} 模型`,
    rlArchitecture: bundle.result.config.rlArchitecture,
    split,
    splitDateRange:
      split === 'TEST' ? `${sb.testStart} ~ ${sb.testEnd}` : `${sb.reserveStart} ~ ${sb.reserveEnd}`,
    clusterCumRetPct: Number((cEq - 100).toFixed(2)),
    gammaCumRetPct: Number((gEq - 100).toFixed(2)),
    clusterDirAccPct: Number(((cDirOk / Math.max(1, traceRows.length)) * 100).toFixed(1)),
    gammaDirAccPct: Number(((gDirOk / Math.max(1, traceRows.length)) * 100).toFixed(1)),
    rows: traceRows,
  };
}

const stockTrainingProfileCache = new Map<string, StockTrainingProfileResponse>();

function reconstructPreparedStockFromCache(
  stockRes: StockVerificationRow,
  rec: CachedTickerRecord,
  splitBoundaries: RealExperimentResult['splitBoundaries']
): PreparedStock {
  const rows = computeCausalProcessedRows(rec.bars, splitBoundaries.trainEnd, splitBoundaries.testEnd);
  return {
    rec,
    rows,
    rawFeatures: {
      annualVol: stockRes.trainAnnualVolPct,
      momentum: stockRes.trainMom60dPct,
      meanRet1d: 0,
      maxDrawdown: stockRes.trainMaxDrawdownPct,
      downsideVol: stockRes.trainDownsideVolPct,
      trendR2: stockRes.trainTrendR2,
    },
    featureVec: [],
    pcaX: stockRes.pcaX,
    pcaY: stockRes.pcaY,
    clusterId: stockRes.clusterId,
    distAssigned: 0,
    nearestAltClusterId: stockRes.nearestAltClusterId,
    distNearestAlt: 0,
    silhouette: stockRes.silhouette,
  };
}

// On-demand deterministic pass-by-pass RL training replay & pre/post Q/weight contrast for any enterprise
export async function getStockTrainingProfile(
  rawCode: string
): Promise<StockTrainingProfileResponse> {
  hydrateRLCachesFromDisk();
  if (!latestTrainedBundle) {
    await runRealClusterVsGammaExperiment();
  }
  const bundle = latestTrainedBundle;
  if (!bundle) {
    throw new Error('尚未完成強化學習模型訓練');
  }

  const code = String(rawCode ?? '').trim().toUpperCase();
  const cacheKey = `${bundle.result.runId}_${code}`;
  const cached = stockTrainingProfileCache.get(cacheKey);
  if (cached) return cached;

  const stockRes = bundle.result.stockResults.find((s) => s.code === code);
  if (!stockRes) {
    throw new Error(`在目前訓練合格名單中找不到代號 ${code}`);
  }

  const config = bundle.result.config;
  const sb = bundle.result.splitBoundaries;
  const allSeries = bundle.preparedByCode ? null : getAllCachedSeries();
  const seriesByCode = new Map<string, CachedTickerRecord>();
  if (allSeries) {
    for (const r of allSeries) seriesByCode.set(r.code, r);
  }

  const getOrBuildPrepared = (sr: StockVerificationRow): PreparedStock | null => {
    const existing = bundle.preparedByCode?.get(sr.code);
    if (existing) return existing;
    const rec = seriesByCode.get(sr.code);
    if (!rec) return null;
    return reconstructPreparedStockFromCache(sr, rec, sb);
  };

  const targetPrepared = getOrBuildPrepared(stockRes);
  if (!targetPrepared) {
    throw new Error(`找不到代號 ${code} 的五年期歷史日線資料`);
  }

  const trainRows = targetPrepared.rows.filter((r) => r.split === 'TRAIN');
  const meanPhi = new Array(FEATURE_DIM).fill(0);
  let trainSamples = 0;
  for (let t = 25; t < trainRows.length - 1; t++) {
    const phi = standardizeState(extractRawState(trainRows[t]), bundle.featureMeans, bundle.featureStds);
    for (let j = 0; j < FEATURE_DIM; j++) meanPhi[j] += phi[j];
    trainSamples++;
  }
  if (trainSamples > 0) {
    for (let j = 0; j < FEATURE_DIM; j++) meanPhi[j] /= trainSamples;
  }

  // Reconstruct cluster peers & gamma peers cleanly matching training order
  const sameClusterRows = bundle.result.stockResults
    .filter((s) => s.clusterId === stockRes.clusterId)
    .sort((a, b) => a.code.localeCompare(b.code));
  const clusterPeers: PreparedStock[] = [];
  for (const sr of sameClusterRows) {
    const p = getOrBuildPrepared(sr);
    if (p) clusterPeers.push(p);
  }
  if (!clusterPeers.some((p) => p.rec.code === code)) {
    clusterPeers.push(targetPrepared);
  }

  const allStockRows = [...bundle.result.stockResults].sort((a, b) => a.code.localeCompare(b.code));
  const gammaPeers: PreparedStock[] = [];
  if (allStockRows.length <= 280) {
    for (const sr of allStockRows) {
      const p = getOrBuildPrepared(sr);
      if (p) gammaPeers.push(p);
    }
  } else {
    // Stratified deterministic subset keeping target + peers while bounding replay latency (<25ms)
    const step = Math.max(1, Math.floor(allStockRows.length / 220));
    const seen = new Set<string>([code]);
    gammaPeers.push(targetPrepared);
    for (let i = 0; i < allStockRows.length; i += step) {
      const sr = allStockRows[i];
      if (seen.has(sr.code)) continue;
      const p = getOrBuildPrepared(sr);
      if (p) {
        gammaPeers.push(p);
        seen.add(sr.code);
      }
    }
  }

  const clusterReplayAgent = createUnifiedAgent(config.rlArchitecture);
  const gammaReplayAgent = createUnifiedAgent(config.rlArchitecture);
  const passSeries: StockTrainPassPoint[] = [];

  for (let pass = 1; pass <= config.passes; pass++) {
    const epsilon = Math.max(0.03, 0.32 * Math.pow(0.68, pass - 1));
    const cTelemetry = new Map<string, StockPassTelemetry>();
    const gTelemetry = new Map<string, StockPassTelemetry>();

    trainUnifiedAgentOnStockPaths(
      clusterPeers,
      bundle.featureMeans,
      bundle.featureStds,
      config,
      clusterReplayAgent,
      pass,
      epsilon,
      cTelemetry
    );
    trainUnifiedAgentOnStockPaths(
      gammaPeers,
      bundle.featureMeans,
      bundle.featureStds,
      config,
      gammaReplayAgent,
      pass,
      epsilon,
      gTelemetry
    );

    const ct = cTelemetry.get(code) ?? {
      avgReward: 0,
      avgTdLoss: 0,
      avgQ: [0, 0, 0],
      actionPct: [33.3, 33.4, 33.3],
    };
    const gt = gTelemetry.get(code) ?? {
      avgReward: 0,
      avgTdLoss: 0,
      avgQ: [0, 0, 0],
      actionPct: [33.3, 33.4, 33.3],
    };

    passSeries.push({
      pass,
      epsilon: Number(epsilon.toFixed(3)),
      clusterAvgReward: ct.avgReward,
      gammaAvgReward: gt.avgReward,
      clusterTdLoss: ct.avgTdLoss,
      gammaTdLoss: gt.avgTdLoss,
      clusterQDef: ct.avgQ[0],
      clusterQCash: ct.avgQ[1],
      clusterQLong: ct.avgQ[2],
      gammaQDef: gt.avgQ[0],
      gammaQCash: gt.avgQ[1],
      gammaQLong: gt.avgQ[2],
      defensivePct: ct.actionPct[0],
      cashPct: ct.actionPct[1],
      longPct: ct.actionPct[2],
    });
  }

  const trainedClusterAgent = bundle.clusterAgents[stockRes.clusterId] ?? clusterReplayAgent;
  const trainedGammaAgent = bundle.gammaAgent ?? gammaReplayAgent;
  const cWeightsAfter = getEffectiveActionWeights(trainedClusterAgent);
  const gWeightsAfter = getEffectiveActionWeights(trainedGammaAgent);

  const featureWeights: StockTrainFeatureContrastRow[] = RL_STATE_FEATURES.map((feat, j) => {
    const phiVal = Number(meanPhi[j].toFixed(4));
    const cAfter: [number, number, number] = [
      cWeightsAfter[0][j],
      cWeightsAfter[1][j],
      cWeightsAfter[2][j],
    ];
    const gAfter: [number, number, number] = [
      gWeightsAfter[0][j],
      gWeightsAfter[1][j],
      gWeightsAfter[2][j],
    ];
    return {
      key: feat.key,
      label: feat.label,
      shortLabel: feat.shortLabel,
      meanStockPhi: phiVal,
      clusterWeightBefore: [0, 0, 0],
      clusterWeightAfter: cAfter,
      gammaWeightAfter: gAfter,
      stockExposureAfter: [
        Number((phiVal * cAfter[0]).toFixed(4)),
        Number((phiVal * cAfter[1]).toFixed(4)),
        Number((phiVal * cAfter[2]).toFixed(4)),
      ],
      gammaExposureAfter: [
        Number((phiVal * gAfter[0]).toFixed(4)),
        Number((phiVal * gAfter[1]).toFixed(4)),
        Number((phiVal * gAfter[2]).toFixed(4)),
      ],
    };
  });

  const firstP = passSeries[0];
  const lastP = passSeries[passSeries.length - 1] ?? firstP;
  const clusterMeta = bundle.result.clusters.find((c) => c.clusterId === stockRes.clusterId);
  const archMeta = RL_ARCHITECTURES[config.rlArchitecture];

  const profile: StockTrainingProfileResponse = {
    code: stockRes.code,
    name: stockRes.name,
    market: stockRes.market,
    sector: stockRes.sector,
    clusterId: stockRes.clusterId,
    modelName: stockRes.modelName,
    clusterLabel: clusterMeta?.label ?? stockRes.modelName,
    rlArchitecture: config.rlArchitecture,
    rlArchName: archMeta.shortName,
    trainDateRange: `${sb.trainStart} ~ ${sb.trainEnd}`,
    trainSampleDays: trainSamples,
    passes: config.passes,
    preVsPost: {
      pass1: {
        clusterReward: firstP?.clusterAvgReward ?? 0,
        gammaReward: firstP?.gammaAvgReward ?? 0,
        clusterQ: [firstP?.clusterQDef ?? 0, firstP?.clusterQCash ?? 0, firstP?.clusterQLong ?? 0],
        gammaQ: [firstP?.gammaQDef ?? 0, firstP?.gammaQCash ?? 0, firstP?.gammaQLong ?? 0],
        clusterActionPct: [
          firstP?.defensivePct ?? 33.3,
          firstP?.cashPct ?? 33.4,
          firstP?.longPct ?? 33.3,
        ],
        gammaActionPct: [33.3, 33.4, 33.3],
      },
      finalPass: {
        clusterReward: lastP?.clusterAvgReward ?? 0,
        gammaReward: lastP?.gammaAvgReward ?? 0,
        clusterQ: [lastP?.clusterQDef ?? 0, lastP?.clusterQCash ?? 0, lastP?.clusterQLong ?? 0],
        gammaQ: [lastP?.gammaQDef ?? 0, lastP?.gammaQCash ?? 0, lastP?.gammaQLong ?? 0],
        clusterActionPct: [
          lastP?.defensivePct ?? 33.3,
          lastP?.cashPct ?? 33.4,
          lastP?.longPct ?? 33.3,
        ],
        gammaActionPct: [33.3, 33.4, 33.3],
      },
    },
    featureWeights,
    passSeries,
  };

  stockTrainingProfileCache.set(cacheKey, profile);
  return profile;
}

// Background Cross-Factor Benchmark Job: 4 RL Architectures x K Clusters under identical clustering
export async function startCrossFactorMatrixJob(
  partialConfig?: Partial<TrainConfig>
): Promise<CrossFactorJobStatus> {
  if (crossJobState.running) {
    return crossJobState;
  }

  const baseConfig: TrainConfig = {
    rlArchitecture: 'TD_Q_LEARNING',
    trainPct: clamp(
      Number(partialConfig?.trainPct ?? latestExperimentCache?.config.trainPct ?? 60),
      40,
      75
    ),
    testPct: clamp(
      Number(partialConfig?.testPct ?? latestExperimentCache?.config.testPct ?? 25),
      10,
      55
    ),
    reservePct: 15,
    minTradingDays: clamp(
      Number(partialConfig?.minTradingDays ?? latestExperimentCache?.config.minTradingDays ?? 750),
      250,
      1150
    ),
    learningRate: clamp(
      Number(partialConfig?.learningRate ?? latestExperimentCache?.config.learningRate ?? 0.008),
      0.0005,
      0.05
    ),
    gamma: clamp(Number(partialConfig?.gamma ?? latestExperimentCache?.config.gamma ?? 0.92), 0.5, 0.99),
    passes: clamp(Math.round(Number(partialConfig?.passes ?? 6)), 3, 12),
    txCostBps: clamp(
      Number(partialConfig?.txCostBps ?? latestExperimentCache?.config.txCostBps ?? 14),
      0,
      50
    ),
    clustering: sanitizeClusteringConfig(
      partialConfig?.clustering ?? latestExperimentCache?.config.clustering
    ),
  };
  baseConfig.reservePct = Math.max(5, 100 - baseConfig.trainPct - baseConfig.testPct);

  const jobId = `xf_${Date.now()}`;
  crossJobState = {
    jobId,
    running: true,
    completedCount: 0,
    totalCount: VALID_ARCHS.length,
    currentArch: VALID_ARCHS[0],
    error: null,
    result: latestCrossMatrix,
  };

  // Defer worker execution to next tick so POST /start flushes HTTP response immediately (<5ms)
  setImmediate(() => {
    void (async () => {
      const t0 = Date.now();
      try {
        await ensurePrioritySeedCached();
        await new Promise((r) => setTimeout(r, 10));

        const { splitBoundaries, prepared } = prepareEligibleUniverse(
          baseConfig.trainPct,
          baseConfig.testPct,
          baseConfig.minTradingDays,
          baseConfig.clustering.momentumWindowDays
        );
        await new Promise((r) => setTimeout(r, 10));

        // Skip redundant K=2..10 Elbow sweep during 4xK matrix run for fast, non-blocking startup
        const diagnostics = runClusteringAndDiagnostics(
          prepared,
          baseConfig.clustering,
          `${splitBoundaries.trainStart} ~ ${splitBoundaries.trainEnd}`,
          true
        );
        const { featureMeans, featureStds } = computeTrainFeatureStats(prepared);

        const cells: CrossFactorCell[] = [];
        const archSummaries: CrossFactorArchSummary[] = [];
        const obsByMetric: Record<AnovaMetricKey, StockAnovaObs[]> = {
          sharpe: [],
          returnPct: [],
          dirAcc: [],
          rmsePct: [],
        };

        for (let i = 0; i < VALID_ARCHS.length; i++) {
          const arch = VALID_ARCHS[i];
          crossJobState = {
            ...crossJobState,
            currentArch: arch,
          };

          // Yield to event loop so Express stays responsive to GET /status
          await new Promise((r) => setTimeout(r, 15));

          const archStart = Date.now();
          const archCfg: TrainConfig = { ...baseConfig, rlArchitecture: arch };
          const res = trainAndEvaluateSingleArchitecture(
            prepared,
            diagnostics,
            featureMeans,
            featureStds,
            archCfg
          );

          for (const sr of res.stockResults) {
            obsByMetric.sharpe.push({
              code: sr.code,
              clusterId: sr.clusterId,
              archIdx: i,
              clusterVal: sr.testClusterSharpe ?? 0,
              gammaVal: sr.testGammaSharpe ?? 0,
            });
            obsByMetric.returnPct.push({
              code: sr.code,
              clusterId: sr.clusterId,
              archIdx: i,
              clusterVal: sr.testClusterReturnPct,
              gammaVal: sr.testGammaReturnPct,
            });
            obsByMetric.dirAcc.push({
              code: sr.code,
              clusterId: sr.clusterId,
              archIdx: i,
              clusterVal: sr.testClusterDirAcc,
              gammaVal: sr.testGammaDirAcc,
            });
            obsByMetric.rmsePct.push({
              code: sr.code,
              clusterId: sr.clusterId,
              archIdx: i,
              clusterVal: sr.testClusterRmse ?? 0,
              gammaVal: sr.testGammaRmse ?? 0,
            });
          }

          let winCount = 0;
          for (const c of res.clusters) {
            if (c.testMetrics.sharpeRatio >= c.gammaOnClusterTest.sharpeRatio) winCount++;
            cells.push({
              clusterId: c.clusterId,
              modelName: c.modelName,
              clusterLabel: c.label,
              rlArchitecture: arch,
              clusterTestSharpe: c.testMetrics.sharpeRatio,
              gammaTestSharpe: c.gammaOnClusterTest.sharpeRatio,
              sharpeAlpha: Number(
                (c.testMetrics.sharpeRatio - c.gammaOnClusterTest.sharpeRatio).toFixed(2)
              ),
              clusterTestReturnPct: c.testMetrics.cumulativeReturnPct,
              gammaTestReturnPct: c.gammaOnClusterTest.cumulativeReturnPct,
              returnAlphaPct: Number(
                (c.testMetrics.cumulativeReturnPct - c.gammaOnClusterTest.cumulativeReturnPct).toFixed(2)
              ),
              clusterReserveReturnPct: c.reserveMetrics.cumulativeReturnPct,
              gammaReserveReturnPct: c.gammaOnClusterReserve.cumulativeReturnPct,
              reserveAlphaPct: Number(
                (
                  c.reserveMetrics.cumulativeReturnPct - c.gammaOnClusterReserve.cumulativeReturnPct
                ).toFixed(2)
              ),
              clusterTestDirAcc: c.testMetrics.directionalAccuracy,
              gammaTestDirAcc: c.gammaOnClusterTest.directionalAccuracy,
              clusterTestRmse: c.testMetrics.rmsePct,
              gammaTestRmse: c.gammaOnClusterTest.rmsePct,
              clusterMaxDrawdownPct: c.testMetrics.maxDrawdownPct,
            });
          }

          archSummaries.push({
            rlArchitecture: arch,
            shortName: RL_ARCHITECTURES[arch].shortName,
            overallClusterTestSharpe: res.overallClusterRLTest.sharpeRatio,
            overallGammaTestSharpe: res.overallGammaTest.sharpeRatio,
            overallClusterTestReturnPct: res.overallClusterRLTest.cumulativeReturnPct,
            overallGammaTestReturnPct: res.overallGammaTest.cumulativeReturnPct,
            overallClusterReserveReturnPct: res.overallClusterRLReserve.cumulativeReturnPct,
            overallGammaReserveReturnPct: res.overallGammaReserve.cumulativeReturnPct,
            overallClusterDirAcc: res.overallClusterRLTest.directionalAccuracy,
            overallGammaDirAcc: res.overallGammaTest.directionalAccuracy,
            clusterWinCount: winCount,
            durationMs: Date.now() - archStart,
          });

          crossJobState = {
            ...crossJobState,
            completedCount: i + 1,
          };
        }

        // Compute Two-Way Interaction Diagnostics & Best Fit per Cluster
        const K = baseConfig.clustering.k;
        const bestFitByCluster: CrossFactorBestFitRow[] = [];
        const clusterMeans: number[] = [];

        for (let c = 0; c < K; c++) {
          const cCells = cells.filter((x) => x.clusterId === c);
          const qMeta = diagnostics.perClusterQuality[c];
          const sorted = [...cCells].sort((a, b) => b.clusterTestSharpe - a.clusterTestSharpe);
          const best = sorted[0];
          const worst = sorted[sorted.length - 1];
          const meanS =
            cCells.reduce((s, x) => s + x.clusterTestSharpe, 0) / Math.max(1, cCells.length);
          clusterMeans.push(meanS);

          bestFitByCluster.push({
            clusterId: c,
            modelName: `群組 ${c + 1} 模型`,
            clusterLabel: qMeta?.label ?? `群組 ${c + 1}`,
            color: qMeta?.color ?? CLUSTER_PALETTE_10[c % CLUSTER_PALETTE_10.length],
            memberCount: qMeta?.memberCount ?? 0,
            bestArchId: best?.rlArchitecture ?? 'TD_Q_LEARNING',
            bestArchName: best ? RL_ARCHITECTURES[best.rlArchitecture].shortName : '--',
            bestTestSharpe: best?.clusterTestSharpe ?? 0,
            bestSharpeAlpha: best?.sharpeAlpha ?? 0,
            gammaBestSharpe: best?.gammaTestSharpe ?? 0,
            sharpeSpreadAcrossArchs: Number(
              ((best?.clusterTestSharpe ?? 0) - (worst?.clusterTestSharpe ?? 0)).toFixed(2)
            ),
          });
        }

        const archMeans = VALID_ARCHS.map((arch) => {
          const aCells = cells.filter((x) => x.rlArchitecture === arch);
          return aCells.reduce((s, x) => s + x.clusterTestSharpe, 0) / Math.max(1, aCells.length);
        });

        const grandMean =
          cells.reduce((s, x) => s + x.clusterTestSharpe, 0) / Math.max(1, cells.length);

        let maxInteraction = 0;
        let bestPair = cells[0];
        for (const cell of cells) {
          const aIdx = VALID_ARCHS.indexOf(cell.rlArchitecture);
          const expectedAdditive =
            clusterMeans[cell.clusterId] + archMeans[Math.max(0, aIdx)] - grandMean;
          const inter = cell.clusterTestSharpe - expectedAdditive;
          if (inter > maxInteraction) maxInteraction = inter;
          if (!bestPair || cell.clusterTestSharpe > bestPair.clusterTestSharpe) {
            bestPair = cell;
          }
        }

        const avgAlpha = cells.reduce((s, x) => s + x.sharpeAlpha, 0) / Math.max(1, cells.length);

        const clustersMeta = bestFitByCluster.map((b) => ({
          clusterId: b.clusterId,
          modelName: b.modelName,
          clusterLabel: b.clusterLabel,
          color: b.color,
        }));

        const anova: MultiMetricAnovaReport = {
          generatedAt: new Date().toISOString(),
          alphaLevels: [0.01, 0.05, 0.1],
          metrics: {
            sharpe: computeAnovaMetricTable({
              metric: 'sharpe',
              observations: obsByMetric.sharpe,
              clustersMeta,
              archCount: VALID_ARCHS.length,
            }),
            returnPct: computeAnovaMetricTable({
              metric: 'returnPct',
              observations: obsByMetric.returnPct,
              clustersMeta,
              archCount: VALID_ARCHS.length,
            }),
            dirAcc: computeAnovaMetricTable({
              metric: 'dirAcc',
              observations: obsByMetric.dirAcc,
              clustersMeta,
              archCount: VALID_ARCHS.length,
            }),
            rmsePct: computeAnovaMetricTable({
              metric: 'rmsePct',
              observations: obsByMetric.rmsePct,
              clustersMeta,
              archCount: VALID_ARCHS.length,
            }),
          },
        };

        const matrixResult: CrossFactorMatrixResult = {
          runId: jobId,
          generatedAt: new Date().toISOString(),
          totalDurationMs: Date.now() - t0,
          passesPerArch: baseConfig.passes,
          clusteringConfig: baseConfig.clustering,
          splitBoundaries,
          cells,
          archSummaries,
          bestFitByCluster,
          interactionStats: {
            grandMeanSharpe: Number(grandMean.toFixed(2)),
            clusterMainEffectRange: Number(
              (Math.max(...clusterMeans) - Math.min(...clusterMeans)).toFixed(2)
            ),
            archMainEffectRange: Number(
              (Math.max(...archMeans) - Math.min(...archMeans)).toFixed(2)
            ),
            avgClusteringAlpha: Number(avgAlpha.toFixed(2)),
            maxInteractionGain: Number(maxInteraction.toFixed(2)),
            bestPairClusterName: bestPair?.modelName ?? '--',
            bestPairArchName: bestPair ? RL_ARCHITECTURES[bestPair.rlArchitecture].shortName : '--',
            bestPairSharpe: bestPair?.clusterTestSharpe ?? 0,
          },
          anova,
        };

        latestCrossMatrix = matrixResult;
        saveCrossMatrixToDisk(matrixResult);
        crossJobState = {
          jobId,
          running: false,
          completedCount: VALID_ARCHS.length,
          totalCount: VALID_ARCHS.length,
          currentArch: null,
          error: null,
          result: matrixResult,
        };
      } catch (err) {
        crossJobState = {
          ...crossJobState,
          running: false,
          currentArch: null,
          error: err instanceof Error ? err.message : '交叉因子矩陣訓練失敗',
        };
      }
    })();
  });

  return crossJobState;
}
