import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  Grid,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ClusteringAlgorithmId,
  ClusteringConfig,
  CrossFactorJobStatus,
  DEFAULT_CLUSTERING_CONFIG,
  DataSyncStatus,
  DistanceMetricId,
  MarketUniverseResponse,
  NLPSummaryResponse,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RealExperimentResult,
  StandardizationId,
  areClusteringConfigsEqual,
  evaluateH1Verdict,
} from '../shared/quantModel';
import type { ReportTab } from '../App';

interface ExpressWorkspaceProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  syncStatus: DataSyncStatus | null;
  clusteringConfig: ClusteringConfig;
  crossJob: CrossFactorJobStatus | null;
  diagnoseBusy: boolean;
  trainingBusy: boolean;
  errorMessage: string | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  onQuickRun: (
    cfg: ClusteringConfig,
    rlOpts: {
      rlArchitecture: RLArchitectureId;
      passes: number;
      txCostBps: number;
    }
  ) => Promise<void>;
  onStartCrossMatrix: (passesPerArch: number) => Promise<void>;
  onNavigateTab: (tab: ReportTab, clusterId?: number) => void;
}

const ALGO_OPTIONS: Array<{ id: ClusteringAlgorithmId; shortLabel: string }> = [
  { id: 'KMEANS_QUANTILE', shortLabel: '分位數 K-Means' },
  { id: 'KMEANS_PLUS_PLUS', shortLabel: 'K-Means++' },
  { id: 'SPHERICAL_COSINE', shortLabel: '球面餘弦分群' },
  { id: 'GMM_DIAGONAL', shortLabel: '對角 GMM' },
];

const ARCH_OPTIONS: Array<{ id: RLArchitectureId; shortLabel: string }> = [
  { id: 'TD_Q_LEARNING', shortLabel: 'TD Q-Learning' },
  { id: 'DOUBLE_Q_LEARNING', shortLabel: 'Double Q-Learning' },
  { id: 'SARSA_ON_POLICY', shortLabel: 'SARSA On-Policy' },
  { id: 'ACTOR_CRITIC_PPO', shortLabel: 'Actor-Critic PPO' },
];

const DISTANCE_OPTIONS: Array<{ id: DistanceMetricId; shortLabel: string }> = [
  { id: 'EUCLIDEAN', shortLabel: '歐氏 L2' },
  { id: 'MANHATTAN', shortLabel: '曼哈頓 L1' },
  { id: 'COSINE', shortLabel: '餘弦' },
];

const STD_OPTIONS: Array<{ id: StandardizationId; shortLabel: string }> = [
  { id: 'ZSCORE', shortLabel: 'Z-Score' },
  { id: 'ROBUST_IQR', shortLabel: '穩健 IQR' },
  { id: 'MINMAX', shortLabel: 'Min-Max' },
];

export const ExpressWorkspace: React.FC<ExpressWorkspaceProps> = ({
  universe,
  experiment,
  syncStatus,
  clusteringConfig,
  crossJob,
  diagnoseBusy,
  trainingBusy,
  errorMessage,
  selectedClusterId,
  onSelectClusterId,
  onQuickRun,
  onStartCrossMatrix,
  onNavigateTab,
}) => {
  const [draftCfg, setDraftCfg] = useState<ClusteringConfig>(clusteringConfig);
  const [rlArch, setRlArch] = useState<RLArchitectureId>(
    experiment?.config.rlArchitecture ?? 'TD_Q_LEARNING'
  );
  const [passes, setPasses] = useState<number>(experiment?.config.passes ?? 8);
  const [txCostBps, setTxCostBps] = useState<number>(experiment?.config.txCostBps ?? 14);

  const [nlpSummaries, setNlpSummaries] = useState<Record<string, NLPSummaryResponse>>({});
  const [nlpLoadingId, setNlpLoadingId] = useState<number | null>(null);
  const [nlpError, setNlpError] = useState<string | null>(null);

  useEffect(() => {
    setDraftCfg(clusteringConfig);
  }, [clusteringConfig]);

  useEffect(() => {
    if (!experiment?.config) return;
    setRlArch(experiment.config.rlArchitecture);
    setPasses(experiment.config.passes);
    setTxCostBps(experiment.config.txCostBps);
  }, [experiment?.runId, experiment?.config]);

  useEffect(() => {
    if (!experiment) return;
    let cancelled = false;
    fetch('/api/nlp/cached')
      .then(async (res) => {
        if (!res.ok) return null;
        return (await res.json()) as { items?: NLPSummaryResponse[] };
      })
      .then((payload) => {
        if (cancelled || !payload?.items?.length) return;
        setNlpSummaries((prev) => {
          const next = { ...prev };
          for (const item of payload.items ?? []) {
            const key = `${experiment.runId}_${item.clusterId}`;
            if (!next[key]) next[key] = item;
          }
          return next;
        });
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [experiment]);

  const busy = diagnoseBusy || trainingBusy;
  const hasUnsavedDiff =
    !experiment ||
    !areClusteringConfigsEqual(draftCfg, experiment.config.clustering) ||
    rlArch !== experiment.config.rlArchitecture ||
    passes !== experiment.config.passes ||
    txCostBps !== experiment.config.txCostBps;

  const h1Test = useMemo(() => {
    if (!experiment) return null;
    return evaluateH1Verdict(experiment.overallClusterRLTest, experiment.overallGammaTest);
  }, [experiment]);

  const h1Reserve = useMemo(() => {
    if (!experiment) return null;
    return evaluateH1Verdict(experiment.overallClusterRLReserve, experiment.overallGammaReserve);
  }, [experiment]);

  const winTestCount = useMemo(
    () =>
      (experiment?.clusters ?? []).filter(
        (c) => c.testMetrics.sharpeRatio > c.gammaOnClusterTest.sharpeRatio
      ).length,
    [experiment]
  );

  const winReserveCount = useMemo(
    () =>
      (experiment?.clusters ?? []).filter(
        (c) => c.reserveMetrics.sharpeRatio > c.gammaOnClusterReserve.sharpeRatio
      ).length,
    [experiment]
  );

  const selectedCluster = useMemo(() => {
    if (!experiment?.clusters.length) return null;
    return (
      experiment.clusters.find((c) => c.clusterId === selectedClusterId) ??
      experiment.clusters[0]
    );
  }, [experiment, selectedClusterId]);

  const equitySvg = useMemo(() => {
    if (!selectedCluster || !selectedCluster.testEquityCurve.length) return null;
    const cTest = selectedCluster.testEquityCurve;
    const gTest = selectedCluster.gammaTestEquityCurve;
    const cRes = selectedCluster.reserveEquityCurve;
    const gRes = selectedCluster.gammaReserveEquityCurve;
    const cAll = [...cTest, ...cRes];
    const gAll = [...gTest, ...gRes];
    const n = Math.max(cAll.length, gAll.length);
    if (n < 2) return null;

    const minV = Math.min(...cAll, ...gAll) * 0.98;
    const maxV = Math.max(...cAll, ...gAll) * 1.02;
    const span = Math.max(1e-3, maxV - minV);
    const W = 520;
    const H = 175;
    const pad = { l: 42, r: 12, t: 14, b: 22 };

    const xAt = (i: number) =>
      pad.l + (i / Math.max(1, n - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) =>
      H - pad.b - ((v - minV) / span) * (H - pad.t - pad.b);

    const buildPath = (arr: number[]) =>
      arr
        .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
        .join(' ');

    const splitX = xAt(Math.max(0, cTest.length - 1));
    return {
      W,
      H,
      pad,
      cPath: buildPath(cAll),
      gPath: buildPath(gAll),
      splitX,
      baseY: yAt(1),
      minPct: (minV - 1) * 100,
      maxPct: (maxV - 1) * 100,
      cEndPct: ((cAll[cAll.length - 1] ?? 1) - 1) * 100,
      gEndPct: ((gAll[gAll.length - 1] ?? 1) - 1) * 100,
    };
  }, [selectedCluster]);

  const handleRequestNlpSummary = async (clusterId: number, forceRefresh = false) => {
    if (!experiment || nlpLoadingId !== null) return;
    setNlpLoadingId(clusterId);
    setNlpError(null);
    try {
      const cluster = experiment.clusters.find((c) => c.clusterId === clusterId);
      const snapMembers =
        universe?.stocks.filter((s) => s.clusterId === clusterId) ?? [];
      const avgChangePct =
        snapMembers.length > 0
          ? snapMembers.reduce((sum, s) => sum + s.changePct, 0) / snapMembers.length
          : 0;
      const topMovers = [...snapMembers]
        .sort((a, b) => Math.abs(b.changePct) - Math.abs(a.changePct))
        .slice(0, 4)
        .map((s) => ({ code: s.code, name: s.name, changePct: s.changePct }));

      const res = await fetch('/api/nlp/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clusterId,
          avgChangePct,
          topMovers,
          tradeDate: universe?.meta.tradeDate ?? experiment.splitBoundaries.reserveEnd,
          forceRefresh,
        }),
      });
      const rawText = await res.text();
      let data: Partial<NLPSummaryResponse> & { error?: string } = {};
      try {
        data = rawText ? JSON.parse(rawText) : {};
      } catch {
        const isHtml = /^\s*</.test(rawText);
        throw new Error(
          isHtml
            ? `伺服器目前忙碌（HTTP ${res.status}），請稍候再重試。`
            : `伺服器回傳非 JSON 格式（HTTP ${res.status}）`
        );
      }
      if (!res.ok) {
        throw new Error(data.error || `無法生成 AI 歸納（HTTP ${res.status}）`);
      }
      const key = `${experiment.runId}_${clusterId}`;
      setNlpSummaries((prev) => ({
        ...prev,
        [key]: data as NLPSummaryResponse,
      }));
      if (!cluster) return;
    } catch (err) {
      setNlpError(err instanceof Error ? err.message : 'AI 歸納發生錯誤');
    } finally {
      setNlpLoadingId(null);
    }
  };

  const kCount = experiment?.config.clustering.k ?? draftCfg.k;
  const activeArchMeta =
    RL_ARCHITECTURES[experiment?.config.rlArchitecture ?? rlArch];
  const activeAlgoMeta =
    CLUSTERING_ALGORITHMS[experiment?.config.clustering.algorithm ?? draftCfg.algorithm];
  const activeSummaryKey =
    experiment && selectedCluster
      ? `${experiment.runId}_${selectedCluster.clusterId}`
      : '';
  const activeNlp = activeSummaryKey ? nlpSummaries[activeSummaryKey] : undefined;

  return (
    <div className="space-y-6">
      {/* 1. Unified Quick Experiment Controls */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div className="space-y-1">
            <p className="text-xs font-medium text-sky-400">
              00. 快速實驗版 · 單頁整合分群設定、RL 重訓、H₁ 判決與 AI 歸納
            </p>
            <h1 className="text-lg sm:text-xl font-semibold text-slate-50">
              一站式快速實驗工作台（一次按鈕完成分群運算、保存設定與 RL 重訓）
            </h1>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 font-mono-tabular">
              <span>現行訓練紀錄 K={kCount}（{activeAlgoMeta.label}）</span>
              <span aria-hidden="true">·</span>
              <span>控制架構：{activeArchMeta.shortName}</span>
              <span aria-hidden="true">·</span>
              <span>
                快取母體 {syncStatus?.cachedCount ?? 0} / {syncStatus?.totalUniverse ?? 0} 檔
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setDraftCfg(DEFAULT_CLUSTERING_CONFIG);
                setRlArch('TD_Q_LEARNING');
                setPasses(8);
                setTxCostBps(14);
              }}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-300 border border-slate-700 rounded-md hover:text-white disabled:opacity-50 inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              重設預設參數
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                onQuickRun(draftCfg, {
                  rlArchitecture: rlArch,
                  passes,
                  txCostBps,
                })
              }
              className="px-4 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 transition-colors inline-flex items-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {busy ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  {diagnoseBusy
                    ? '步驟 1/2：計算分群診斷中...'
                    : `步驟 2/2：重訓 K=${draftCfg.k} 模型並覆寫保存...`}
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  套用 K={draftCfg.k} 並立即訓練驗證
                </>
              )}
            </button>
          </div>
        </div>

        {errorMessage && (
          <div className="p-3 bg-rose-950/40 border border-rose-900/70 rounded-md text-xs text-rose-300 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
            <span>{errorMessage}</span>
          </div>
        )}

        {/* Quick Parameter Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* K Selector (2..10) */}
          <div className="lg:col-span-4 bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">1. 選擇分群數量 K</span>
              <span className="font-mono-tabular text-sky-400 font-semibold">
                K = {draftCfg.k}（群組 1～{draftCfg.k} 模型）
              </span>
            </div>
            <div className="grid grid-cols-9 gap-1">
              {[2, 3, 4, 5, 6, 7, 8, 9, 10].map((kVal) => (
                <button
                  key={kVal}
                  type="button"
                  disabled={busy}
                  onClick={() => setDraftCfg({ ...draftCfg, k: kVal })}
                  className={`py-1.5 text-xs font-mono-tabular rounded border transition-colors cursor-pointer ${
                    draftCfg.k === kVal
                      ? 'bg-sky-500 text-slate-950 border-sky-500 font-semibold'
                      : 'bg-[#090D16] text-slate-300 border-slate-800 hover:border-slate-600'
                  }`}
                >
                  {kVal}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-400">
              對照組固定為單一全市場「未分群之對照模型」，點擊右側主鍵即同步重算與重訓。
            </p>
          </div>

          {/* Clustering Algorithm */}
          <div className="lg:col-span-4 bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">2. 因子 A 分群演算法</span>
              <span className="text-[11px] text-slate-400 font-mono-tabular">
                {draftCfg.distanceMetric} · {draftCfg.momentumWindowDays}D
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {ALGO_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  disabled={busy}
                  onClick={() => setDraftCfg({ ...draftCfg, algorithm: opt.id })}
                  className={`px-2.5 py-1.5 text-xs rounded border text-left transition-colors whitespace-nowrap truncate cursor-pointer ${
                    draftCfg.algorithm === opt.id
                      ? 'bg-[#161F30] text-sky-300 border-sky-500 font-medium'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {opt.shortLabel}
                </button>
              ))}
            </div>
          </div>

          {/* RL Architecture */}
          <div className="lg:col-span-4 bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">3. 因子 C 強化學習架構</span>
              <span className="text-[11px] text-slate-400 font-mono-tabular">
                {passes} Passes · {txCostBps} bps
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {ARCH_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  disabled={busy}
                  onClick={() => setRlArch(opt.id)}
                  className={`px-2.5 py-1.5 text-xs rounded border text-left transition-colors whitespace-nowrap truncate cursor-pointer ${
                    rlArch === opt.id
                      ? 'bg-[#161F30] text-sky-300 border-sky-500 font-medium'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {opt.shortLabel}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Compact Secondary Fine-Tuning Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-1 text-xs">
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">距離：</span>
              {DISTANCE_OPTIONS.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  disabled={busy || draftCfg.algorithm === 'SPHERICAL_COSINE'}
                  onClick={() => setDraftCfg({ ...draftCfg, distanceMetric: d.id })}
                  className={`px-2 py-1 text-[11px] rounded border whitespace-nowrap cursor-pointer disabled:opacity-45 ${
                    (draftCfg.algorithm === 'SPHERICAL_COSINE' ? 'COSINE' : draftCfg.distanceMetric) ===
                    d.id
                      ? 'bg-[#161F30] text-sky-300 border-sky-500/80'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {d.shortLabel}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">標準化：</span>
              {STD_OPTIONS.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={busy}
                  onClick={() => setDraftCfg({ ...draftCfg, standardization: s.id })}
                  className={`px-2 py-1 text-[11px] rounded border whitespace-nowrap cursor-pointer ${
                    draftCfg.standardization === s.id
                      ? 'bg-[#161F30] text-sky-300 border-sky-500/80'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {s.shortLabel}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">動能：</span>
              {([20, 60, 120] as const).map((w) => (
                <button
                  key={w}
                  type="button"
                  disabled={busy}
                  onClick={() => setDraftCfg({ ...draftCfg, momentumWindowDays: w })}
                  className={`px-2 py-1 text-[11px] font-mono-tabular rounded border whitespace-nowrap cursor-pointer ${
                    draftCfg.momentumWindowDays === w
                      ? 'bg-[#161F30] text-sky-300 border-sky-500/80'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {w}D
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">訓練輪次：</span>
              {([4, 8, 12] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  disabled={busy}
                  onClick={() => setPasses(p)}
                  className={`px-2 py-1 text-[11px] font-mono-tabular rounded border whitespace-nowrap cursor-pointer ${
                    passes === p
                      ? 'bg-[#161F30] text-sky-300 border-sky-500/80'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {p}P
                </button>
              ))}
            </div>
          </div>

          <div className="text-[11px] text-slate-400 font-mono-tabular">
            {hasUnsavedDiff ? (
              <span className="text-amber-300">已修改草稿參數，點選右上角「套用並立即訓練驗證」生效</span>
            ) : (
              <span className="inline-flex items-center gap-1 text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" />
                顯示結果與目前設定完全同步
              </span>
            )}
          </div>
        </div>
      </section>

      {/* 2. H1 Hypothesis Verdict + Core 4 KPI Strip */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pb-5 border-b border-slate-800/80">
          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">
                測試集實證判決 (TEST · {experiment?.splitBoundaries.testDays ?? 0} 日)
              </div>
              <div
                className={`text-sm font-semibold ${
                  h1Test?.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Test?.status === 'rejected'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                }`}
              >
                {h1Test ? h1Test.label : '尚未執行實驗'}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-sky-400 font-semibold">{winTestCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {h1Test ? `${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}` : '--'} · ΔReturn{' '}
                {h1Test ? `${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(1)}%` : '--'}
              </div>
            </div>
          </div>

          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">
                近期保留集實證判決 (RESERVE · {experiment?.splitBoundaries.reserveDays ?? 0} 日)
              </div>
              <div
                className={`text-sm font-semibold ${
                  h1Reserve?.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Reserve?.status === 'rejected'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                }`}
              >
                {h1Reserve ? h1Reserve.label : '尚未執行實驗'}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-violet-400 font-semibold">{winReserveCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {h1Reserve ? `${h1Reserve.sharpeDelta >= 0 ? '+' : ''}${h1Reserve.sharpeDelta.toFixed(2)}` : '--'} · ΔReturn{' '}
                {h1Reserve ? `${h1Reserve.returnDelta >= 0 ? '+' : ''}${h1Reserve.returnDelta.toFixed(1)}%` : '--'}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-6">
          <div className="space-y-1">
            <p className="text-xs text-slate-400">五年期合格實盤樣本</p>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {(experiment?.eligibleStockCount ?? 0).toLocaleString()}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                檔（共 {syncStatus?.cachedCount ?? 0} 檔快取）
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              訓練 {experiment?.splitBoundaries.trainDays ?? 0} 日 · 測試 {experiment?.splitBoundaries.testDays ?? 0} 日 · 保留 {experiment?.splitBoundaries.reserveDays ?? 0} 日
            </p>
          </div>

          <div className="space-y-1 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">測試集夏普比率（分群 vs. 未分群對照）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-sky-400 font-mono-tabular">
                {experiment ? experiment.overallClusterRLTest.sharpeRatio.toFixed(2) : '--'}
              </span>
              {h1Test && (
                <span
                  className={`text-xs font-mono-tabular inline-flex items-center ${
                    h1Test.sharpeDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {h1Test.sharpeDelta >= 0 ? (
                    <ArrowUpRight className="w-3.5 h-3.5 mr-0.5" />
                  ) : (
                    <ArrowDownRight className="w-3.5 h-3.5 mr-0.5" />
                  )}
                  {h1Test.sharpeDelta >= 0 ? '+' : ''}
                  {h1Test.sharpeDelta.toFixed(2)}
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              未分群之對照模型：{experiment ? experiment.overallGammaTest.sharpeRatio.toFixed(2) : '--'}
            </p>
          </div>

          <div className="space-y-1 xl:border-l xl:border-slate-800/80 xl:pl-6">
            <p className="text-xs text-slate-400">近期保留集累計報酬</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {experiment
                  ? `${experiment.overallClusterRLReserve.cumulativeReturnPct >= 0 ? '+' : ''}${experiment.overallClusterRLReserve.cumulativeReturnPct.toFixed(1)}%`
                  : '--'}
              </span>
              {h1Reserve && (
                <span
                  className={`text-xs font-mono-tabular ${
                    h1Reserve.returnDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  Δ {h1Reserve.returnDelta >= 0 ? '+' : ''}
                  {h1Reserve.returnDelta.toFixed(1)}%
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              未分群對照：{experiment ? `${experiment.overallGammaReserve.cumulativeReturnPct.toFixed(1)}%` : '--'}
            </p>
          </div>

          <div className="space-y-1 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">訓練集平均輪廓係數 (Silhouette)</p>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-semibold text-emerald-400 font-mono-tabular">
                {experiment?.clusteringDiagnostics
                  ? experiment.clusteringDiagnostics.avgSilhouette.toFixed(3)
                  : '--'}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                {experiment?.clusteringDiagnostics
                  ? `DB ${experiment.clusteringDiagnostics.daviesBouldin.toFixed(2)}`
                  : ''}
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              {activeAlgoMeta.label} · 耗時 {experiment ? `${(experiment.durationMs / 1000).toFixed(1)}s` : '--'}
            </p>
          </div>
        </div>
      </section>

      {/* 3. Cluster 1..K Matrix Table (Left) + Selected Cluster Curve & Gemini Summary (Right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <section className="xl:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                群組 1～{kCount} 模型 vs. 未分群之對照模型 實證對照表
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                點選任一群組列可於右側立即查看樣本外淨值曲線、代表個股與 Gemini 智慧歸納
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('clustering')}
              className="px-3 py-1.5 text-xs bg-[#161F30] text-slate-200 border border-slate-700 rounded hover:border-sky-500 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <Layers className="w-3.5 h-3.5 text-sky-400" />
              檢視分群光譜
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-[#0D131F] text-slate-400 border-b border-slate-800/80">
                <tr>
                  <th className="py-2.5 px-4 font-medium">群組模型</th>
                  <th className="py-2.5 px-3 font-medium text-right">個股數</th>
                  <th className="py-2.5 px-3 font-medium text-right">測試夏普 (分群/對照)</th>
                  <th className="py-2.5 px-3 font-medium text-right">ΔSharpe</th>
                  <th className="py-2.5 px-3 font-medium text-right">保留報酬 (分群/對照)</th>
                  <th className="py-2.5 px-4 font-medium text-right">H₁ 測試</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {(experiment?.clusters ?? []).map((c) => {
                  const verdict = evaluateH1Verdict(c.testMetrics, c.gammaOnClusterTest);
                  const isSel = selectedCluster?.clusterId === c.clusterId;
                  return (
                    <tr
                      key={c.clusterId}
                      onClick={() => onSelectClusterId(c.clusterId)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? 'bg-sky-500/10' : 'hover:bg-[#161F30]/60'
                      }`}
                    >
                      <td className="py-2.5 px-4">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-sm shrink-0"
                            style={{ backgroundColor: c.color }}
                          />
                          <div>
                            <div className="font-medium text-slate-100 whitespace-nowrap">
                              {c.modelName}
                            </div>
                            <div className="text-[11px] text-slate-400 truncate max-w-[170px]">
                              {c.label}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-300">
                        {c.memberCount}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular whitespace-nowrap">
                        <span className="text-sky-300 font-medium">
                          {c.testMetrics.sharpeRatio.toFixed(2)}
                        </span>
                        <span className="text-slate-500"> / </span>
                        <span className="text-slate-400">
                          {c.gammaOnClusterTest.sharpeRatio.toFixed(2)}
                        </span>
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono-tabular font-medium whitespace-nowrap ${
                          verdict.sharpeDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {verdict.sharpeDelta >= 0 ? '+' : ''}
                        {verdict.sharpeDelta.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular whitespace-nowrap">
                        <span className="text-slate-200">
                          {c.reserveMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                          {c.reserveMetrics.cumulativeReturnPct.toFixed(1)}%
                        </span>
                        <span className="text-slate-500"> / </span>
                        <span className="text-slate-400">
                          {c.gammaOnClusterReserve.cumulativeReturnPct >= 0 ? '+' : ''}
                          {c.gammaOnClusterReserve.cumulativeReturnPct.toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap">
                        <span
                          className={`text-[11px] font-medium ${
                            verdict.status === 'supported'
                              ? 'text-emerald-400'
                              : verdict.status === 'rejected'
                                ? 'text-rose-400'
                                : 'text-amber-400'
                          }`}
                        >
                          {verdict.status === 'supported'
                            ? '勝出'
                            : verdict.status === 'rejected'
                              ? '對照勝'
                              : '持平'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {(!experiment || experiment.clusters.length === 0) && (
                  <tr>
                    <td colSpan={6} className="py-8 text-center text-slate-400">
                      正在載入或尚未執行訓練實驗...
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* Right: Quick Cluster Inspector & On-Demand Gemini Summary */}
        <section className="xl:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          {selectedCluster ? (
            <>
              <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-slate-800/80">
                <div>
                  <div className="text-xs font-medium text-sky-400">
                    {selectedCluster.modelName} · {selectedCluster.memberCount} 檔個股
                  </div>
                  <h3 className="text-base font-semibold text-slate-50 mt-0.5">
                    {selectedCluster.label}
                  </h3>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onNavigateTab('attribution', selectedCluster.clusterId)}
                    className="px-2.5 py-1 text-[11px] bg-[#161F30] text-slate-200 border border-slate-700 rounded hover:border-sky-500 cursor-pointer whitespace-nowrap"
                  >
                    決策歸因
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateTab('backtest', selectedCluster.clusterId)}
                    className="px-2.5 py-1 text-[11px] bg-[#161F30] text-slate-200 border border-slate-700 rounded hover:border-sky-500 cursor-pointer whitespace-nowrap"
                  >
                    完整回測
                  </button>
                </div>
              </div>

              {/* Out-of-Sample Equity Curve */}
              {equitySvg && (
                <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-2">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-300 font-medium">
                      樣本外淨值曲線（測試集 → 保留集）
                    </span>
                    <span className="font-mono-tabular text-slate-400">
                      分群{' '}
                      <strong className="text-sky-400">
                        {equitySvg.cEndPct >= 0 ? '+' : ''}
                        {equitySvg.cEndPct.toFixed(1)}%
                      </strong>{' '}
                      · 對照{' '}
                      <strong className="text-amber-400">
                        {equitySvg.gEndPct >= 0 ? '+' : ''}
                        {equitySvg.gEndPct.toFixed(1)}%
                      </strong>
                    </span>
                  </div>
                  <svg viewBox={`0 0 ${equitySvg.W} ${equitySvg.H}`} className="w-full h-auto">
                    <line
                      x1={equitySvg.pad.l}
                      y1={equitySvg.baseY}
                      x2={equitySvg.W - equitySvg.pad.r}
                      y2={equitySvg.baseY}
                      stroke="#334155"
                      strokeDasharray="3 3"
                    />
                    <line
                      x1={equitySvg.splitX}
                      y1={equitySvg.pad.t}
                      x2={equitySvg.splitX}
                      y2={equitySvg.H - equitySvg.pad.b}
                      stroke="#475569"
                      strokeDasharray="4 4"
                    />
                    <path
                      d={equitySvg.gPath}
                      fill="none"
                      stroke="#F59E0B"
                      strokeWidth="1.75"
                      strokeDasharray="4 3"
                    />
                    <path
                      d={equitySvg.cPath}
                      fill="none"
                      stroke="#38BDF8"
                      strokeWidth="2.25"
                    />
                    <text
                      x={equitySvg.pad.l}
                      y={equitySvg.H - 6}
                      fill="#94A3B8"
                      fontSize="10"
                      className="font-mono-tabular"
                    >
                      測試期起點
                    </text>
                    <text
                      x={equitySvg.splitX + 4}
                      y={equitySvg.H - 6}
                      fill="#94A3B8"
                      fontSize="10"
                      className="font-mono-tabular"
                    >
                      保留期
                    </text>
                  </svg>
                </div>
              )}

              {/* Representative Stocks */}
              <div className="space-y-1.5">
                <div className="text-xs font-medium text-slate-300">代表個股</div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-400 font-mono-tabular">
                  {selectedCluster.representativeStocks.slice(0, 6).map((st) => (
                    <span key={st.code}>
                      {st.code} {st.name}
                    </span>
                  ))}
                </div>
              </div>

              {/* On-Demand Gemini Summary */}
              <div className="pt-3 border-t border-slate-800/80 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-200 inline-flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                    群組 AI 歸納摘要
                  </span>
                  <button
                    type="button"
                    disabled={nlpLoadingId !== null}
                    onClick={() =>
                      handleRequestNlpSummary(selectedCluster.clusterId, Boolean(activeNlp))
                    }
                    className="px-3 py-1.5 text-[11px] font-medium bg-sky-500 text-slate-950 rounded hover:bg-sky-400 disabled:opacity-50 inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
                  >
                    <RefreshCw
                      className={`w-3 h-3 ${nlpLoadingId === selectedCluster.clusterId ? 'animate-spin' : ''}`}
                    />
                    {nlpLoadingId === selectedCluster.clusterId
                      ? '生成中...'
                      : activeNlp
                        ? '重新生成歸納'
                        : '一鍵生成 AI 歸納'}
                  </button>
                </div>

                {nlpError && (
                  <div className="p-2.5 bg-rose-950/40 border border-rose-900/70 rounded text-[11px] text-rose-300">
                    {nlpError}
                  </div>
                )}

                {activeNlp ? (
                  <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-2 text-xs text-slate-300 leading-relaxed">
                    <p>{activeNlp.executiveSummary}</p>
                    {activeNlp.regimeDrivers?.length > 0 && (
                      <div className="text-[11px] text-slate-400">
                        驅動特徵：{activeNlp.regimeDrivers.join(' · ')}
                      </div>
                    )}
                    {activeNlp.riskNote && (
                      <div className="text-[11px] text-amber-300/90">
                        風險提示：{activeNlp.riskNote}
                      </div>
                    )}
                    <div className="text-[11px] text-slate-400 font-mono-tabular pt-1 border-t border-slate-800/70">
                      模型：{activeNlp.modelName} · 產生時間：{activeNlp.generatedAt.slice(0, 16).replace('T', ' ')}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-400">
                    尚未載入此群組的 Gemini 歸納，點擊右上角按鈕即可即時生成，或前往「09. 群組深度歸納與文獻」查看完整論文引註。
                  </p>
                )}
              </div>
            </>
          ) : (
            <div className="py-12 text-center text-xs text-slate-400">
              尚未有實驗群組資料
            </div>
          )}
        </section>
      </div>

      {/* 4. Compact 4-Architecture Cross-Factor Strip */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              跨 RL 架構快速交叉檢定（因子 C：4 種強化學習演算法）
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              固定目前分群設定 K={kCount}，一次跑完 TD Q-Learning、Double Q、SARSA 與 Actor-Critic PPO 驗證分群超額效益 Δ
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={Boolean(crossJob?.running) || busy}
              onClick={() => onStartCrossMatrix(6)}
              className="px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-sky-300 border border-sky-500/50 rounded-md hover:bg-sky-500/15 disabled:opacity-50 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${crossJob?.running ? 'animate-spin' : ''}`} />
              {crossJob?.running
                ? `交叉驗證中 (${crossJob.completedCount}/${crossJob.totalCount})...`
                : '一鍵驗證 4 種 RL 架構'}
            </button>
            <button
              type="button"
              onClick={() => onNavigateTab('cross-matrix')}
              className="px-3 py-1.5 text-xs bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-slate-500 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <Grid className="w-3.5 h-3.5 text-slate-400" />
              完整 ANOVA 矩陣
            </button>
          </div>
        </div>

        {crossJob?.result ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {crossJob.result.archSummaries.map((arch) => {
              const delta = arch.overallClusterTestSharpe - arch.overallGammaTestSharpe;
              return (
                <div
                  key={arch.rlArchitecture}
                  className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-1"
                >
                  <div className="text-xs font-medium text-slate-200">{arch.shortName}</div>
                  <div className="flex items-baseline justify-between font-mono-tabular">
                    <span className="text-sm font-semibold text-sky-400">
                      Sharpe {arch.overallClusterTestSharpe.toFixed(2)}
                    </span>
                    <span
                      className={`text-xs ${delta >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}
                    >
                      Δ {delta >= 0 ? '+' : ''}
                      {delta.toFixed(2)}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400 font-mono-tabular">
                    對照 {arch.overallGammaTestSharpe.toFixed(2)} · 勝出 {arch.clusterWinCount}/
                    {crossJob.result?.clusteringConfig.k ?? kCount} 群
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="text-xs text-slate-400 font-mono-tabular">
            尚未執行 4 架構交叉實驗；點選「一鍵驗證 4 種 RL 架構」即可在背景同步完成全部交叉檢定。
          </div>
        )}
      </section>
    </div>
  );
};
