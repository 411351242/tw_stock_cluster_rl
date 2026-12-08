import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import {
  ClusterFeatureKey,
  ClusteringAlgorithmId,
  ClusteringConfig,
  DEFAULT_CLUSTERING_CONFIG,
  DistanceMetricId,
  NLPSummaryResponse,
  RLArchitectureId,
  RLHyperparamsSettings,
  StandardizationId,
  TrainConfig,
  UserSettingsPayload,
} from '../src/shared/quantModel.ts';

const SETTINGS_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'user-settings.json');
const NLP_CACHE_FILE = path.resolve(process.cwd(), '.cache', 'nlp-summaries-cache.json');

const VALID_ARCHS: RLArchitectureId[] = [
  'TD_Q_LEARNING',
  'DOUBLE_Q_LEARNING',
  'SARSA_ON_POLICY',
  'ACTOR_CRITIC_PPO',
];

const VALID_ALGOS: ClusteringAlgorithmId[] = [
  'KMEANS_QUANTILE',
  'KMEANS_PLUS_PLUS',
  'SPHERICAL_COSINE',
  'GMM_DIAGONAL',
];

const VALID_DISTANCES: DistanceMetricId[] = ['EUCLIDEAN', 'MANHATTAN', 'COSINE'];
const VALID_STD: StandardizationId[] = ['ZSCORE', 'ROBUST_IQR', 'MINMAX'];
const FEATURE_KEYS: ClusterFeatureKey[] = [
  'annualVol',
  'momentum',
  'meanRet1d',
  'maxDrawdown',
  'downsideVol',
  'trendR2',
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function sanitizeClustering(raw?: Partial<ClusteringConfig>): ClusteringConfig {
  const k = clamp(Math.round(Number(raw?.k ?? DEFAULT_CLUSTERING_CONFIG.k)), 2, 10);
  const algorithm = VALID_ALGOS.includes(raw?.algorithm as ClusteringAlgorithmId)
    ? (raw!.algorithm as ClusteringAlgorithmId)
    : DEFAULT_CLUSTERING_CONFIG.algorithm;
  const distanceMetric = VALID_DISTANCES.includes(raw?.distanceMetric as DistanceMetricId)
    ? (raw!.distanceMetric as DistanceMetricId)
    : DEFAULT_CLUSTERING_CONFIG.distanceMetric;
  const standardization = VALID_STD.includes(raw?.standardization as StandardizationId)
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
  for (const key of FEATURE_KEYS) {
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

function sanitizeHyperparams(raw?: Partial<RLHyperparamsSettings>): RLHyperparamsSettings | undefined {
  if (!raw) return undefined;
  const rlArchitecture = VALID_ARCHS.includes(raw.rlArchitecture as RLArchitectureId)
    ? (raw.rlArchitecture as RLArchitectureId)
    : 'TD_Q_LEARNING';
  const trainPct = clamp(Math.round(Number(raw.trainPct ?? 60)), 40, 75);
  const testPct = clamp(Math.round(Number(raw.testPct ?? 25)), 10, 95 - trainPct);
  const minTradingDays = clamp(Math.round(Number(raw.minTradingDays ?? 750)), 250, 1150);
  const learningRate = clamp(Number(raw.learningRate ?? 0.008), 0.0005, 0.05);
  const gamma = clamp(Number(raw.gamma ?? 0.92), 0.5, 0.99);
  const passes = clamp(Math.round(Number(raw.passes ?? 8)), 3, 20);
  const txCostBps = clamp(Math.round(Number(raw.txCostBps ?? 14)), 0, 50);

  return {
    rlArchitecture,
    trainPct,
    testPct,
    minTradingDays,
    learningRate,
    gamma,
    passes,
    txCostBps,
  };
}

export function loadUserSettings(): UserSettingsPayload {
  try {
    if (fs.existsSync(SETTINGS_CACHE_FILE)) {
      const raw = fs.readFileSync(SETTINGS_CACHE_FILE, 'utf8');
      const parsed = JSON.parse(raw) as Partial<UserSettingsPayload>;
      if (parsed && parsed.clusteringConfig) {
        return {
          clusteringConfig: sanitizeClustering(parsed.clusteringConfig),
          rlHyperparams: sanitizeHyperparams(parsed.rlHyperparams),
          updatedAt: typeof parsed.updatedAt === 'string' ? parsed.updatedAt : '',
          source: parsed.source === 'user' ? 'user' : 'default',
        };
      }
    }
  } catch {
    // Ignore corrupted settings file
  }

  return {
    clusteringConfig: DEFAULT_CLUSTERING_CONFIG,
    updatedAt: '',
    source: 'default',
  };
}

export function saveUserSettings(patch: {
  clusteringConfig?: Partial<ClusteringConfig>;
  rlHyperparams?: Partial<RLHyperparamsSettings>;
  updatedAt?: string;
}): UserSettingsPayload {
  const prev = loadUserSettings();
  const next: UserSettingsPayload = {
    clusteringConfig: patch.clusteringConfig
      ? sanitizeClustering(patch.clusteringConfig)
      : prev.clusteringConfig,
    rlHyperparams: patch.rlHyperparams
      ? sanitizeHyperparams({ ...prev.rlHyperparams, ...patch.rlHyperparams })
      : prev.rlHyperparams,
    updatedAt: patch.updatedAt || new Date().toISOString(),
    source: 'user',
  };

  try {
    const dir = path.dirname(SETTINGS_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(SETTINGS_CACHE_FILE, JSON.stringify(next, null, 2));
  } catch {
    // Non-fatal write error
  }

  return next;
}

export function computeExperimentConfigHash(config: TrainConfig): string {
  const canonical = {
    rlArchitecture: config.rlArchitecture,
    trainPct: config.trainPct,
    testPct: config.testPct,
    minTradingDays: config.minTradingDays,
    learningRate: config.learningRate,
    gamma: config.gamma,
    passes: config.passes,
    txCostBps: config.txCostBps,
    clustering: config.clustering,
  };
  return crypto.createHash('sha1').update(JSON.stringify(canonical)).digest('hex').slice(0, 12);
}

interface NlpCacheDiskStore {
  entries: Record<string, NLPSummaryResponse>;
}

function readNlpCacheStore(): NlpCacheDiskStore {
  try {
    if (fs.existsSync(NLP_CACHE_FILE)) {
      const raw = fs.readFileSync(NLP_CACHE_FILE, 'utf8');
      const parsed = JSON.parse(raw) as NlpCacheDiskStore;
      if (parsed && typeof parsed.entries === 'object' && parsed.entries) {
        return parsed;
      }
    }
  } catch {
    // Ignore corrupted NLP cache
  }
  return { entries: {} };
}

function writeNlpCacheStore(store: NlpCacheDiskStore): void {
  try {
    const dir = path.dirname(NLP_CACHE_FILE);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(NLP_CACHE_FILE, JSON.stringify(store));
  } catch {
    // Non-fatal disk write error
  }
}

export function buildNlpCacheKey(runId: string, clusterId: number, configHash: string): string {
  return `${runId}::${clusterId}::${configHash}`;
}

export function getCachedNlpSummary(
  runId: string,
  clusterId: number,
  configHash: string
): NLPSummaryResponse | null {
  const store = readNlpCacheStore();
  const key = buildNlpCacheKey(runId, clusterId, configHash);
  return store.entries[key] ?? null;
}

export function getCachedNlpSummariesForRun(
  runId: string,
  configHash: string
): Record<string, NLPSummaryResponse> {
  const store = readNlpCacheStore();
  const out: Record<string, NLPSummaryResponse> = {};
  const prefix = `${runId}::`;
  const suffix = `::${configHash}`;

  for (const [k, val] of Object.entries(store.entries)) {
    if (k.startsWith(prefix) && k.endsWith(suffix) && val) {
      out[String(val.clusterId)] = { ...val, cacheHit: true };
    }
  }
  return out;
}

export function saveCachedNlpSummary(
  runId: string,
  configHash: string,
  summary: NLPSummaryResponse
): void {
  const store = readNlpCacheStore();
  const key = buildNlpCacheKey(runId, summary.clusterId, configHash);
  store.entries[key] = {
    ...summary,
    experimentRunId: runId,
  };
  writeNlpCacheStore(store);
}

export function invalidateStaleNlpCache(currentRunId?: string): void {
  const store = readNlpCacheStore();
  if (!currentRunId) {
    writeNlpCacheStore({ entries: {} });
    return;
  }
  const nextEntries: Record<string, NLPSummaryResponse> = {};
  const prefix = `${currentRunId}::`;
  for (const [k, val] of Object.entries(store.entries)) {
    if (k.startsWith(prefix)) {
      nextEntries[k] = val;
    }
  }
  writeNlpCacheStore({ entries: nextEntries });
}
