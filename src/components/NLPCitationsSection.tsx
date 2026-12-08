import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  Check,
  Copy,
  Layers,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import {
  ACADEMIC_CITATIONS,
  CLUSTERING_ALGORITHMS,
  ClusterTrainResult,
  CrossFactorMatrixResult,
  H1VerdictResult,
  MarketUniverseResponse,
  ModelPolicySnapshot,
  NLPSummaryResponse,
  RL_ARCHITECTURES,
  RL_STATE_FEATURES,
  RealExperimentResult,
  evaluateH1Verdict,
} from '../shared/quantModel';

interface NLPCitationsSectionProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  crossMatrix?: CrossFactorMatrixResult | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  onNavigateToCrossMatrix?: () => void;
}

interface MonographSynthesis {
  h1Test: H1VerdictResult;
  h1Reserve: H1VerdictResult;
  coreTakeaway: string;
  algoLabel: string;
  distanceMetric: string;
  standardization: string;
  momentumWindowDays: number;
  riskNote: string;
  sectors: string[];
  silhouetteScore: number | null;
  withinVar: number | null;
  boundaryCount: number;
  topPolicyDrivers: Array<{
    key: string;
    label: string;
    longWeight: number;
    defWeight: number;
    gammaLongWeight: number;
    deltaVsGamma: number;
  }>;
  modelPolicy: ModelPolicySnapshot | null;
  gammaPolicy: ModelPolicySnapshot | null;
}

function buildClusterMonograph(
  c: ClusterTrainResult,
  exp: RealExperimentResult
): MonographSynthesis {
  const algoMeta =
    CLUSTERING_ALGORITHMS[exp.config.clustering.algorithm] ??
    CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;
  const members = exp.stockResults.filter((s) => s.clusterId === c.clusterId);
  const sectorCounts = new Map<string, number>();
  for (const m of members) {
    sectorCounts.set(m.sector, (sectorCounts.get(m.sector) ?? 0) + 1);
  }
  const topSectors = Array.from(sectorCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map((x) => x[0]);

  const clusterQual = exp.clusteringDiagnostics?.perClusterQuality.find(
    (q) => q.clusterId === c.clusterId
  );
  const boundaryAudits = (exp.clusteringDiagnostics?.boundaryAudit ?? []).filter(
    (b) => b.assignedClusterId === c.clusterId
  );
  const boundaryCount = boundaryAudits.filter((b) => b.margin < 0.35).length;

  const h1Test = evaluateH1Verdict(c.testMetrics, c.gammaOnClusterTest);
  const h1Reserve = evaluateH1Verdict(c.reserveMetrics, c.gammaOnClusterReserve);

  const modelPolicy =
    exp.policySnapshots?.clusterModels.find((m) => m.clusterId === c.clusterId) ?? null;
  const gammaPolicy = exp.policySnapshots?.gammaModel ?? null;

  const topPolicyDrivers = RL_STATE_FEATURES.map((feat, idx) => {
    const longWeight = modelPolicy ? modelPolicy.actionWeights[2][idx] : 0;
    const defWeight = modelPolicy ? modelPolicy.actionWeights[0][idx] : 0;
    const gammaLongWeight = gammaPolicy ? gammaPolicy.actionWeights[2][idx] : 0;
    return {
      key: feat.key,
      label: feat.label,
      longWeight,
      defWeight,
      gammaLongWeight,
      deltaVsGamma: longWeight - gammaLongWeight,
    };
  })
    .sort((a, b) => Math.abs(b.longWeight) - Math.abs(a.longWeight))
    .slice(0, 4);

  const primaryDriver = topPolicyDrivers[0];
  let coreTakeaway = '';
  if (h1Test.status === 'supported') {
    coreTakeaway = primaryDriver
      ? `群組邊界濃縮有效訊號，強化「${primaryDriver.label}」權重使測試夏普領先 ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}。`
      : `分群獨立訓練模型有效隔離跨產業雜訊，測試期風險調整後績效全面優於未分群之對照模型。`;
  } else if (h1Test.status === 'rejected') {
    coreTakeaway =
      boundaryCount > Math.max(3, Math.floor(c.memberCount * 0.25))
        ? `低邊界樣本偏多（${boundaryCount} 檔 Margin < 0.35），使未分群之對照模型跨群共享樣本更具泛化優勢。`
        : `測試期盤勢結構轉換使精簡樣本對極端波動較敏感，未分群之對照模型於此群組佔優。`;
  } else {
    coreTakeaway = `分群獨立訓練模型與未分群之對照模型各有勝負（ΔSharpe ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}、ΔReturn ${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(2)}%），宜跨因子交叉檢定。`;
  }

  const riskNote =
    c.centroid.annualVolPct > 35
      ? `高波動群組（年化 ${c.centroid.annualVolPct.toFixed(1)}% · 低邊界 ${boundaryCount} 檔），交易摩擦（${exp.config.txCostBps} bps）升溫時易放大換手回撤。`
      : `中低波動群組（年化 ${c.centroid.annualVolPct.toFixed(1)}%），主要風險為宏觀利率與產業輪動導致測試／保留期狀態轉移偏移。`;

  return {
    h1Test,
    h1Reserve,
    coreTakeaway,
    algoLabel: algoMeta.label,
    distanceMetric: exp.config.clustering.distanceMetric,
    standardization: exp.config.clustering.standardization,
    momentumWindowDays: exp.config.clustering.momentumWindowDays,
    riskNote,
    sectors: topSectors,
    silhouetteScore: clusterQual ? clusterQual.avgSilhouette : null,
    withinVar: clusterQual ? clusterQual.withinVariance : null,
    boundaryCount,
    topPolicyDrivers,
    modelPolicy,
    gammaPolicy,
  };
}

export const NLPCitationsSection: React.FC<NLPCitationsSectionProps> = ({
  universe,
  experiment,
  crossMatrix,
  selectedClusterId,
  onSelectClusterId,
  onNavigateToCrossMatrix,
}) => {
  const [citationFormat, setCitationFormat] = useState<'apa' | 'ieee'>('apa');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandAllMonograph, setExpandAllMonograph] = useState(false);

  const [liveSummaries, setLiveSummaries] = useState<Record<string, NLPSummaryResponse>>({});
  const [loadingClusterId, setLoadingClusterId] = useState<number | null>(null);
  const [batchGenerating, setBatchGenerating] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{
    current: number;
    total: number;
    clusterName: string;
  } | null>(null);
  const [nlpError, setNlpError] = useState<string | null>(null);
  const [lastFailedClusterId, setLastFailedClusterId] = useState<number | null>(null);

  const activeArch = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;

  const k = experiment?.clusters.length ?? 6;
  const selectedCluster =
    experiment?.clusters.find((c) => c.clusterId === selectedClusterId) ??
    experiment?.clusters[0];

  // Hydrate pre-cached Gemini summaries for current experiment runId and discard stale runs
  useEffect(() => {
    const currentRunId = experiment?.runId;
    if (!currentRunId) return;
    let cancelled = false;
    fetch('/api/nlp/cached')
      .then((res) => (res.ok ? res.json() : null))
      .then(
        (
          payload: {
            runId: string | null;
            summaries: Record<string, NLPSummaryResponse>;
          } | null
        ) => {
          if (cancelled || !payload || payload.runId !== currentRunId) return;
          const nextMap: Record<string, NLPSummaryResponse> = {};
          for (const [cid, item] of Object.entries(payload.summaries ?? {})) {
            nextMap[`${currentRunId}_${cid}`] = item;
          }
          setLiveSummaries(nextMap);
          setNlpError(null);
          setLastFailedClusterId(null);
        }
      )
      .catch(() => undefined);

    return () => {
      cancelled = true;
    };
  }, [experiment?.runId]);

  const clusterLiveSnapshotStats = useMemo(() => {
    const stocks = universe?.stocks ?? [];
    type StockUniverseSnapshot = { code: string; name: string; changePct: number };
    const map = new Map<
      number,
      { avgChangePct: number; topMovers: Array<StockUniverseSnapshot> }
    >();
    const stockPriceMap = new Map<string, StockUniverseSnapshot>();
    for (const s of stocks) {
      stockPriceMap.set(s.code, { code: s.code, name: s.name, changePct: s.changePct });
    }

    for (const c of experiment?.clusters ?? []) {
      const matched = c.memberCodes
        .map((code) => stockPriceMap.get(code))
        .filter((x): x is StockUniverseSnapshot => Boolean(x));
      const avgChangePct =
        matched.length > 0
          ? matched.reduce((sum, m) => sum + m.changePct, 0) / matched.length
          : 0;
      const topMovers = [...matched]
        .sort((a, b) => Math.abs(b.changePct) - Math.abs(a.changePct))
        .slice(0, 5);
      map.set(c.clusterId, { avgChangePct, topMovers });
    }
    return map;
  }, [universe, experiment]);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // ignore
    }
  };

  const handleGenerateLiveSummary = async (clusterId: number, forceRefresh = false) => {
    setLoadingClusterId(clusterId);
    setNlpError(null);
    setLastFailedClusterId(null);
    const snapStats = clusterLiveSnapshotStats.get(clusterId);

    try {
      const res = await fetch('/api/nlp/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clusterId,
          avgChangePct: snapStats?.avgChangePct ?? 0,
          topMovers: snapStats?.topMovers ?? [],
          tradeDate: universe?.meta.tradeDate ?? experiment?.splitBoundaries.reserveEnd,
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
            ? `伺服器目前忙碌或正在重啟（HTTP ${res.status}），請稍候數秒再點選「立即重試」。`
            : `伺服器回傳非 JSON 格式（HTTP ${res.status}），請稍後重試。`
        );
      }
      if (!res.ok) {
        throw new Error(data.error || `無法生成即時 NLP 摘要（HTTP ${res.status}）`);
      }

      const key = `${experiment?.runId ?? 'init'}_${clusterId}`;
      setLiveSummaries((prev) => ({
        ...prev,
        [key]: data as NLPSummaryResponse,
      }));
      return true;
    } catch (err) {
      setLastFailedClusterId(clusterId);
      setNlpError(err instanceof Error ? err.message : 'NLP 摘要生成發生錯誤');
      return false;
    } finally {
      setLoadingClusterId(null);
    }
  };

  const handleBatchGenerateAll = async () => {
    if (!experiment || batchGenerating) return;
    setBatchGenerating(true);
    setNlpError(null);
    setLastFailedClusterId(null);

    const targets = experiment.clusters.filter(
      (c) => !liveSummaries[`${experiment.runId}_${c.clusterId}`]
    );
    const listToRun = targets.length > 0 ? targets : experiment.clusters;
    const forceAll = targets.length === 0;

    try {
      for (let i = 0; i < listToRun.length; i++) {
        const c = listToRun[i];
        setBatchProgress({
          current: i + 1,
          total: listToRun.length,
          clusterName: c.modelName,
        });
        const ok = await handleGenerateLiveSummary(c.clusterId, forceAll);
        if (!ok) break;
        if (i < listToRun.length - 1) {
          await new Promise((resolve) => window.setTimeout(resolve, 250));
        }
      }
    } finally {
      setBatchGenerating(false);
      setBatchProgress(null);
    }
  };

  const clustersToRender = useMemo(() => {
    if (!experiment) return [];
    if (expandAllMonograph) return experiment.clusters;
    return selectedCluster ? [selectedCluster] : [];
  }, [experiment, expandAllMonograph, selectedCluster]);

  return (
    <div className="space-y-8">
      {/* Chapter Header & Monograph Controls */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-6 space-y-5">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              09. 群組深度歸納與研究專論（含文獻引文）
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              群組 1～{k} 三因子實證彙整：因子 A 群組邊界 · 因子 B（H₁：分群獨立訓練模型 vs. 未分群之對照模型） · 因子 C（{activeArch.shortName} 及四架構穩健性）
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => setExpandAllMonograph((v) => !v)}
              className={`px-3.5 py-2 text-xs font-medium rounded-md border transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                expandAllMonograph
                  ? 'bg-[#161F30] text-sky-400 border-sky-500/80'
                  : 'bg-[#090D16] text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              {expandAllMonograph ? '切換為單一群組深研視圖' : `展開全部群組 1～${k} 完整專論總覽`}
            </button>

            {experiment && experiment.clusters.length > 0 && (
              <button
                type="button"
                disabled={batchGenerating || loadingClusterId !== null}
                onClick={handleBatchGenerateAll}
                className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 disabled:opacity-60 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
              >
                {batchGenerating && batchProgress ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin text-sky-400" />
                    正在生成 {batchProgress.clusterName}（{batchProgress.current} / {batchProgress.total}）...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                    一鍵生成全部群組 Gemini 摘要
                  </>
                )}
              </button>
            )}

            {selectedCluster && (
              <button
                type="button"
                disabled={batchGenerating || loadingClusterId === selectedCluster.clusterId}
                onClick={() =>
                  handleGenerateLiveSummary(
                    selectedCluster.clusterId,
                    Boolean(liveSummaries[`${experiment?.runId ?? 'init'}_${selectedCluster.clusterId}`])
                  )
                }
                className="px-4 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
              >
                {loadingClusterId === selectedCluster.clusterId ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    正在透過 Gemini 分析實測數據...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-3.5 h-3.5" />
                    {liveSummaries[`${experiment?.runId ?? 'init'}_${selectedCluster.clusterId}`]
                      ? `重新生成 ${selectedCluster.modelName} Gemini 摘要`
                      : `生成 ${selectedCluster.modelName} Gemini 實證摘要`}
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* Dynamic 1~K Cluster Selector */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(experiment?.clusters ?? []).map((c) => {
            const hasCached = Boolean(liveSummaries[`${experiment?.runId ?? 'init'}_${c.clusterId}`]);
            return (
              <button
                key={c.clusterId}
                type="button"
                onClick={() => {
                  onSelectClusterId(c.clusterId);
                  if (expandAllMonograph) {
                    setExpandAllMonograph(false);
                  }
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                  !expandAllMonograph && selectedCluster?.clusterId === c.clusterId
                    ? 'bg-[#161F30] text-slate-50 border-sky-500'
                    : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                }`}
              >
                <span
                  className="w-2 h-2 rounded-xs shrink-0"
                  style={{ backgroundColor: c.color }}
                />
                {c.modelName} · {c.label.replace(/^(?:聚落|群組) \d+（|）$/g, '')} ({c.memberCount} 檔)
                {hasCached && (
                  <span className="text-[10px] text-emerald-400 font-mono-tabular">✓</span>
                )}
              </button>
            );
          })}
        </div>

        {nlpError && (
          <div className="p-3 bg-rose-950/40 border border-rose-900/70 rounded-md text-xs text-rose-300 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{nlpError}</span>
            </div>
            <button
              type="button"
              disabled={batchGenerating || loadingClusterId !== null}
              onClick={() =>
                handleGenerateLiveSummary(
                  lastFailedClusterId ?? selectedCluster?.clusterId ?? 0,
                  true
                )
              }
              className="px-3 py-1 text-xs font-medium bg-rose-900/60 hover:bg-rose-800/70 text-rose-100 rounded transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
              立即重試
            </button>
          </div>
        )}
      </section>

      {/* Structured Three-Factor & H1 Hypothesis Monographs */}
      {experiment && clustersToRender.length > 0 ? (
        <div className="space-y-6">
          {clustersToRender.map((cluster) => {
            const synth = buildClusterMonograph(cluster, experiment);
            const liveKey = `${experiment.runId}_${cluster.clusterId}`;
            const liveData = liveSummaries[liveKey];

            const clusterCrossCells = crossMatrix
              ? crossMatrix.cells.filter((cell) => cell.clusterId === cluster.clusterId)
              : [];
            const bestFitRow = crossMatrix
              ? crossMatrix.bestFitByCluster.find((b) => b.clusterId === cluster.clusterId)
              : null;

            const h1TestColor =
              synth.h1Test.status === 'supported'
                ? 'text-emerald-400'
                : synth.h1Test.status === 'rejected'
                  ? 'text-rose-400'
                  : 'text-amber-400';

            const h1ReserveColor =
              synth.h1Reserve.status === 'supported'
                ? 'text-emerald-400'
                : synth.h1Reserve.status === 'rejected'
                  ? 'text-rose-400'
                  : 'text-amber-400';

            return (
              <article
                key={cluster.clusterId}
                className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden"
              >
                {/* Monograph Banner Header */}
                <div className="px-6 py-4 border-b border-slate-800/80 bg-[#0D131F] flex flex-col md:flex-row md:items-center justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400 font-mono-tabular">
                      <span
                        className="w-2.5 h-2.5 rounded-xs shrink-0"
                        style={{ backgroundColor: cluster.color }}
                      />
                      <span className="font-semibold text-slate-100 font-sans">
                        {cluster.modelName}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>因子 A: {synth.algoLabel}</span>
                      <span aria-hidden="true">·</span>
                      <span>{cluster.memberCount} 檔合格個股</span>
                      {synth.silhouetteScore !== null && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="text-sky-400">
                            Silhouette {synth.silhouetteScore.toFixed(3)}
                          </span>
                        </>
                      )}
                    </div>
                    <h3 className="text-lg font-semibold text-slate-50">{cluster.label}</h3>
                  </div>

                  <button
                    type="button"
                    disabled={batchGenerating || loadingClusterId === cluster.clusterId}
                    onClick={() => handleGenerateLiveSummary(cluster.clusterId, Boolean(liveData))}
                    className="px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-sky-400 border border-slate-700 rounded-md hover:border-sky-500 disabled:opacity-60 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 self-start md:self-center cursor-pointer"
                  >
                    {loadingClusterId === cluster.clusterId ? (
                      <>
                        <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                        生成中...
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-3.5 h-3.5" />
                        {liveData ? '重新萃取 Gemini 專論' : '呼叫 Gemini 萃取專論'}
                      </>
                    )}
                  </button>
                </div>

                {/* H1 Hypothesis Verdict Strip */}
                <div className="px-6 py-3.5 border-b border-slate-800/80 bg-[#090D16] flex flex-col xl:flex-row xl:items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
                    <span className="text-slate-400 font-medium">測試集 H₁ 判決</span>
                    <span className={`font-semibold ${h1TestColor}`}>{synth.h1Test.label}</span>
                    <span className="text-slate-500 font-mono-tabular">
                      ΔSharpe{' '}
                      <span className="text-slate-200">
                        {synth.h1Test.sharpeDelta >= 0 ? '+' : ''}
                        {synth.h1Test.sharpeDelta.toFixed(2)}
                      </span>
                      {' · '}ΔReturn{' '}
                      <span className="text-slate-200">
                        {synth.h1Test.returnDelta >= 0 ? '+' : ''}
                        {synth.h1Test.returnDelta.toFixed(2)}%
                      </span>
                      {' · '}ΔAcc{' '}
                      <span className="text-slate-200">
                        {synth.h1Test.accDelta >= 0 ? '+' : ''}
                        {synth.h1Test.accDelta.toFixed(2)}%
                      </span>
                      {' · '}ΔRMSE{' '}
                      <span className="text-slate-200">
                        {synth.h1Test.rmseReduction >= 0 ? '-' : '+'}
                        {Math.abs(synth.h1Test.rmseReduction).toFixed(3)}%
                      </span>
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono-tabular">
                    <span className="text-slate-400 font-sans">保留集 H₁</span>
                    <span className={`font-semibold font-sans ${h1ReserveColor}`}>
                      {synth.h1Reserve.shortLabel}
                    </span>
                    <span className="text-slate-400">
                      ΔSharpe {synth.h1Reserve.sharpeDelta >= 0 ? '+' : ''}
                      {synth.h1Reserve.sharpeDelta.toFixed(2)} · ΔReturn{' '}
                      {synth.h1Reserve.returnDelta >= 0 ? '+' : ''}
                      {synth.h1Reserve.returnDelta.toFixed(2)}%
                    </span>
                  </div>
                </div>

                {/* Core One-Line Empirical Takeaway */}
                <div className="px-6 py-2.5 border-b border-slate-800/60 bg-[#0D131F]/60 text-xs text-slate-300 flex items-center justify-between gap-4">
                  <span>{synth.coreTakeaway}</span>
                  <span className="text-[11px] text-slate-500 font-mono-tabular whitespace-nowrap shrink-0">
                    控制變因: {activeArch.shortName} · γ={experiment.config.gamma} · {experiment.config.txCostBps} bps
                  </span>
                </div>

                {/* Structured Two-Column Factor Breakdown + Quantitative Comparison Ledger */}
                <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left Column: Structured Factor A / B / C Modules */}
                  <div className="lg:col-span-7 space-y-5">
                    {/* Factor A: Clustering Geometry & Boundaries */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                          因子 A｜群組幾何與訓練期邊界
                        </h4>
                        <span className="text-[11px] text-slate-500 font-mono-tabular">
                          {experiment.splitBoundaries.trainStart} ~ {experiment.splitBoundaries.trainEnd}（{experiment.splitBoundaries.trainDays} 日）
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                        <div className="p-3 bg-[#0B101B] border border-slate-800/80 rounded-md">
                          <div className="text-[11px] text-slate-400">年化波動</div>
                          <div className="text-sm font-semibold font-mono-tabular text-slate-100 mt-0.5">
                            {cluster.centroid.annualVolPct.toFixed(1)}%
                          </div>
                        </div>
                        <div className="p-3 bg-[#0B101B] border border-slate-800/80 rounded-md">
                          <div className="text-[11px] text-slate-400">
                            {synth.momentumWindowDays}日動能
                          </div>
                          <div
                            className={`text-sm font-semibold font-mono-tabular mt-0.5 ${
                              cluster.centroid.momentum60dPct >= 0
                                ? 'text-emerald-400'
                                : 'text-rose-400'
                            }`}
                          >
                            {cluster.centroid.momentum60dPct >= 0 ? '+' : ''}
                            {cluster.centroid.momentum60dPct.toFixed(1)}%
                          </div>
                        </div>
                        <div className="p-3 bg-[#0B101B] border border-slate-800/80 rounded-md">
                          <div className="text-[11px] text-slate-400">訓練最大回撤</div>
                          <div className="text-sm font-semibold font-mono-tabular text-rose-400 mt-0.5">
                            {cluster.centroid.maxDrawdownPct.toFixed(1)}%
                          </div>
                        </div>
                        <div className="p-3 bg-[#0B101B] border border-slate-800/80 rounded-md">
                          <div className="text-[11px] text-slate-400">趨勢穩定度 R²</div>
                          <div className="text-sm font-semibold font-mono-tabular text-sky-400 mt-0.5">
                            {cluster.centroid.trendR2.toFixed(2)}
                          </div>
                        </div>
                      </div>
                      <div className="px-3.5 py-2 bg-[#0B101B] border border-slate-800/80 rounded-md flex flex-wrap items-center justify-between gap-2 text-xs font-mono-tabular text-slate-300">
                        <span>
                          距離 {synth.distanceMetric} · 標準化 {synth.standardization}
                        </span>
                        <span>
                          Silhouette {synth.silhouetteScore !== null ? synth.silhouetteScore.toFixed(3) : '--'} · 群內變異 {synth.withinVar !== null ? synth.withinVar.toFixed(3) : '--'} · 低邊界(&lt;0.35) {synth.boundaryCount} 檔
                        </span>
                      </div>
                    </div>

                    {/* Factor B: Policy Weight Attribution (Cluster vs. Gamma) */}
                    <div className="space-y-2.5 pt-4 border-t border-slate-800/70">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                          因子 B｜策略權重歸因（{cluster.modelName} vs. 未分群之對照模型）
                        </h4>
                        {synth.modelPolicy && synth.gammaPolicy && (
                          <span className="text-[11px] text-slate-400 font-mono-tabular">
                            多 / 平 / 防守：{cluster.modelName}{' '}
                            <span className="text-sky-400">
                              {synth.modelPolicy.avgActionFreqPct.long.toFixed(0)}/
                              {synth.modelPolicy.avgActionFreqPct.cash.toFixed(0)}/
                              {synth.modelPolicy.avgActionFreqPct.defensive.toFixed(0)}%
                            </span>{' '}
                            vs. 未分群對照{' '}
                            <span className="text-amber-400">
                              {synth.gammaPolicy.avgActionFreqPct.long.toFixed(0)}/
                              {synth.gammaPolicy.avgActionFreqPct.cash.toFixed(0)}/
                              {synth.gammaPolicy.avgActionFreqPct.defensive.toFixed(0)}%
                            </span>
                          </span>
                        )}
                      </div>

                      {synth.topPolicyDrivers.length > 0 && (
                        <div className="border border-slate-800/80 bg-[#0B101B] rounded-md overflow-hidden">
                          <table className="w-full text-xs text-left">
                            <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                              <tr>
                                <th className="py-2 px-3 font-medium">主要驅動狀態因子</th>
                                <th className="py-2 px-3 font-medium text-right">
                                  {cluster.modelName} 作多權重
                                </th>
                                <th className="py-2 px-3 font-medium text-right">未分群對照作多權重</th>
                                <th className="py-2 px-3 font-medium text-right">專業化差值 Δ</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                              {synth.topPolicyDrivers.map((d) => (
                                <tr key={d.key}>
                                  <td className="py-2 px-3 font-sans text-slate-200">{d.label}</td>
                                  <td
                                    className={`py-2 px-3 text-right ${
                                      d.longWeight >= 0 ? 'text-sky-400' : 'text-rose-400'
                                    }`}
                                  >
                                    {d.longWeight >= 0 ? '+' : ''}
                                    {d.longWeight.toFixed(3)}
                                  </td>
                                  <td className="py-2 px-3 text-right text-amber-400">
                                    {d.gammaLongWeight >= 0 ? '+' : ''}
                                    {d.gammaLongWeight.toFixed(3)}
                                  </td>
                                  <td
                                    className={`py-2 px-3 text-right font-semibold ${
                                      d.deltaVsGamma >= 0 ? 'text-emerald-400' : 'text-slate-300'
                                    }`}
                                  >
                                    {d.deltaVsGamma >= 0 ? '+' : ''}
                                    {d.deltaVsGamma.toFixed(3)}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {/* Factor C: Cross-Architecture H1 Robustness */}
                    <div className="space-y-2.5 pt-4 border-t border-slate-800/70">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                          因子 C｜跨 4 種 RL 架構對照檢定
                        </h4>
                        {bestFitRow && (
                          <span className="text-[11px] font-mono-tabular text-emerald-400">
                            最適配 {RL_ARCHITECTURES[bestFitRow.bestArchId].shortName} · 夏普{' '}
                            {bestFitRow.bestTestSharpe.toFixed(2)}（H₁ Δ{' '}
                            {bestFitRow.bestSharpeAlpha >= 0 ? '+' : ''}
                            {bestFitRow.bestSharpeAlpha.toFixed(2)}）
                          </span>
                        )}
                      </div>

                      {clusterCrossCells.length > 0 ? (
                        <div className="border border-slate-800/80 bg-[#0B101B] rounded-md overflow-hidden">
                          <table className="w-full text-xs text-left">
                            <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                              <tr>
                                <th className="py-2 px-3 font-medium">RL 架構</th>
                                <th className="py-2 px-3 font-medium text-right">分群夏普</th>
                                <th className="py-2 px-3 font-medium text-right">未分群夏普</th>
                                <th className="py-2 px-3 font-medium text-right">分群超額效益 ΔSharpe</th>
                                <th className="py-2 px-3 font-medium text-right">測試累積報酬</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                              {clusterCrossCells.map((cell) => {
                                const isBest = bestFitRow?.bestArchId === cell.rlArchitecture;
                                return (
                                  <tr
                                    key={cell.rlArchitecture}
                                    className={isBest ? 'bg-emerald-950/20' : ''}
                                  >
                                    <td className="py-2 px-3 font-sans text-slate-200">
                                      {RL_ARCHITECTURES[cell.rlArchitecture].shortName}
                                      {isBest && (
                                        <span className="ml-2 text-[10px] text-emerald-400 font-medium">
                                          最適配
                                        </span>
                                      )}
                                    </td>
                                    <td className="py-2 px-3 text-right text-sky-400 font-semibold">
                                      {cell.clusterTestSharpe.toFixed(2)}
                                    </td>
                                    <td className="py-2 px-3 text-right text-amber-400">
                                      {cell.gammaTestSharpe.toFixed(2)}
                                    </td>
                                    <td
                                      className={`py-2 px-3 text-right font-semibold ${
                                        cell.sharpeAlpha >= 0
                                          ? 'text-emerald-400'
                                          : 'text-rose-400'
                                      }`}
                                    >
                                      {cell.sharpeAlpha >= 0 ? '+' : ''}
                                      {cell.sharpeAlpha.toFixed(2)}
                                    </td>
                                    <td className="py-2 px-3 text-right text-slate-200">
                                      {cell.clusterTestReturnPct >= 0 ? '+' : ''}
                                      {cell.clusterTestReturnPct.toFixed(2)}%
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <div className="p-3 bg-[#090D16] border border-slate-800 rounded-md flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                          <span className="text-xs text-slate-400">
                            尚未執行「4 架構 × {k} 群組」交叉矩陣（鎖定因子 A 檢驗因子 B × 因子 C）。
                          </span>
                          {onNavigateToCrossMatrix && (
                            <button
                              type="button"
                              onClick={onNavigateToCrossMatrix}
                              className="px-3 py-1.5 text-xs font-medium bg-[#161F30] text-sky-400 border border-slate-700 rounded hover:border-sky-500 inline-flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              前往 07. 跨架構交叉矩陣與 ANOVA
                              <ArrowRight className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Live Gemini Synthesis (only when generated or cached) */}
                    {liveData && (
                      <div className="space-y-2 pt-4 border-t border-slate-800/70">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="text-xs font-semibold tracking-wider text-emerald-400 uppercase">
                            Gemini 即時三因子歸納（結合最新收盤報價）
                          </h4>
                          <span className="text-[11px] font-mono-tabular text-slate-400">
                            {liveData.modelName}
                            {liveData.usedFallback ? ' · 自動備援輕量模型' : ''}
                            {liveData.cacheHit ? ' · 快取命中' : ''}
                          </span>
                        </div>
                        <p className="text-xs text-slate-200 leading-relaxed max-w-3xl">
                          {liveData.executiveSummary}
                        </p>
                        <div className="grid grid-cols-1 gap-1.5 text-xs text-slate-300">
                          {liveData.regimeDrivers.map((item, idx) => (
                            <div
                              key={idx}
                              className="px-3 py-1.5 bg-[#0B101B] border border-slate-800/70 rounded"
                            >
                              {item}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="pt-3 border-t border-slate-800/80 text-xs text-slate-400">
                      <span className="text-amber-400 font-medium mr-1.5">風險稽核：</span>
                      {liveData ? liveData.riskNote : synth.riskNote}
                    </div>
                  </div>

                  {/* Right Column: Dual-Model Quantitative Comparison Ledger */}
                  <div className="lg:col-span-5 bg-[#0D131F] border border-slate-800 rounded-md p-5 flex flex-col justify-between space-y-5">
                    <div className="space-y-3">
                      <div className="flex items-center justify-between text-xs font-medium text-slate-200 pb-2 border-b border-slate-800/70">
                        <span>雙模型實證對照帳本</span>
                        <span className="text-sky-400 font-mono-tabular">{activeArch.shortName}</span>
                      </div>

                      <div className="border border-slate-800/80 bg-[#090D16] rounded overflow-hidden">
                        <table className="w-full text-xs text-left">
                          <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                            <tr>
                              <th className="py-2 px-2.5 font-medium">樣本外指標</th>
                              <th className="py-2 px-2.5 font-medium text-right text-sky-400">
                                {cluster.modelName}
                              </th>
                              <th className="py-2 px-2.5 font-medium text-right text-amber-400">
                                未分群對照
                              </th>
                              <th className="py-2 px-2.5 font-medium text-right">Δ (H₁)</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                            <tr>
                              <td className="py-2 px-2.5 font-sans text-slate-300">測試集夏普</td>
                              <td className="py-2 px-2.5 text-right text-sky-400 font-semibold">
                                {cluster.testMetrics.sharpeRatio.toFixed(2)}
                              </td>
                              <td className="py-2 px-2.5 text-right text-amber-400">
                                {cluster.gammaOnClusterTest.sharpeRatio.toFixed(2)}
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right font-semibold ${
                                  synth.h1Test.sharpeDelta >= 0
                                    ? 'text-emerald-400'
                                    : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Test.sharpeDelta >= 0 ? '+' : ''}
                                {synth.h1Test.sharpeDelta.toFixed(2)}
                              </td>
                            </tr>
                            <tr>
                              <td className="py-2 px-2.5 font-sans text-slate-300">測試累積報酬</td>
                              <td className="py-2 px-2.5 text-right text-sky-400">
                                {cluster.testMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                                {cluster.testMetrics.cumulativeReturnPct.toFixed(2)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-amber-400">
                                {cluster.gammaOnClusterTest.cumulativeReturnPct >= 0 ? '+' : ''}
                                {cluster.gammaOnClusterTest.cumulativeReturnPct.toFixed(2)}%
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right ${
                                  synth.h1Test.returnDelta >= 0
                                    ? 'text-emerald-400'
                                    : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Test.returnDelta >= 0 ? '+' : ''}
                                {synth.h1Test.returnDelta.toFixed(2)}%
                              </td>
                            </tr>
                            <tr>
                              <td className="py-2 px-2.5 font-sans text-slate-300">測試準確率</td>
                              <td className="py-2 px-2.5 text-right text-slate-200">
                                {cluster.testMetrics.directionalAccuracy.toFixed(1)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-slate-400">
                                {cluster.gammaOnClusterTest.directionalAccuracy.toFixed(1)}%
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right ${
                                  synth.h1Test.accDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Test.accDelta >= 0 ? '+' : ''}
                                {synth.h1Test.accDelta.toFixed(1)}%
                              </td>
                            </tr>
                            <tr>
                              <td className="py-2 px-2.5 font-sans text-slate-300">測試 RMSE</td>
                              <td className="py-2 px-2.5 text-right text-slate-200">
                                {cluster.testMetrics.rmsePct.toFixed(3)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-slate-400">
                                {cluster.gammaOnClusterTest.rmsePct.toFixed(3)}%
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right ${
                                  synth.h1Test.rmseReduction >= 0
                                    ? 'text-emerald-400'
                                    : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Test.rmseReduction >= 0 ? '-' : '+'}
                                {Math.abs(synth.h1Test.rmseReduction).toFixed(3)}%
                              </td>
                            </tr>
                            <tr>
                              <td className="py-2 px-2.5 font-sans text-slate-300">測試 MDD</td>
                              <td className="py-2 px-2.5 text-right text-rose-300">
                                {cluster.testMetrics.maxDrawdownPct.toFixed(2)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-slate-400">
                                {cluster.gammaOnClusterTest.maxDrawdownPct.toFixed(2)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-slate-300">
                                {(
                                  cluster.testMetrics.maxDrawdownPct -
                                  cluster.gammaOnClusterTest.maxDrawdownPct
                                ) >= 0
                                  ? '+'
                                  : ''}
                                {(
                                  cluster.testMetrics.maxDrawdownPct -
                                  cluster.gammaOnClusterTest.maxDrawdownPct
                                ).toFixed(2)}%
                              </td>
                            </tr>
                            <tr className="bg-[#0D131F]/70">
                              <td className="py-2 px-2.5 font-sans text-slate-300">保留集夏普</td>
                              <td className="py-2 px-2.5 text-right text-violet-400 font-semibold">
                                {cluster.reserveMetrics.sharpeRatio.toFixed(2)}
                              </td>
                              <td className="py-2 px-2.5 text-right text-amber-400">
                                {cluster.gammaOnClusterReserve.sharpeRatio.toFixed(2)}
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right font-semibold ${
                                  synth.h1Reserve.sharpeDelta >= 0
                                    ? 'text-emerald-400'
                                    : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Reserve.sharpeDelta >= 0 ? '+' : ''}
                                {synth.h1Reserve.sharpeDelta.toFixed(2)}
                              </td>
                            </tr>
                            <tr className="bg-[#0D131F]/70">
                              <td className="py-2 px-2.5 font-sans text-slate-300">保留累積報酬</td>
                              <td className="py-2 px-2.5 text-right text-violet-400">
                                {cluster.reserveMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                                {cluster.reserveMetrics.cumulativeReturnPct.toFixed(2)}%
                              </td>
                              <td className="py-2 px-2.5 text-right text-amber-400">
                                {cluster.gammaOnClusterReserve.cumulativeReturnPct >= 0 ? '+' : ''}
                                {cluster.gammaOnClusterReserve.cumulativeReturnPct.toFixed(2)}%
                              </td>
                              <td
                                className={`py-2 px-2.5 text-right ${
                                  synth.h1Reserve.returnDelta >= 0
                                    ? 'text-emerald-400'
                                    : 'text-rose-400'
                                }`}
                              >
                                {synth.h1Reserve.returnDelta >= 0 ? '+' : ''}
                                {synth.h1Reserve.returnDelta.toFixed(2)}%
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>

                      <dl className="divide-y divide-slate-800/70 text-xs">
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400 shrink-0">主要產業構成</dt>
                          <dd className="text-slate-200 text-right">
                            {synth.sectors.length > 0 ? synth.sectors.join('、') : '--'}
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400 shrink-0">群內代表企業</dt>
                          <dd className="text-slate-200 font-mono-tabular text-right">
                            {cluster.representativeStocks
                              .map((s) => `${s.code} ${s.name}`)
                              .join(' · ')}
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400 shrink-0">統一控制參數</dt>
                          <dd className="text-slate-300 font-mono-tabular text-right">
                            η={experiment.config.learningRate} · γ={experiment.config.gamma} · {experiment.config.txCostBps} bps
                          </dd>
                        </div>
                      </dl>
                    </div>

                    {liveData && (
                      <div className="pt-3 border-t border-slate-800 space-y-2">
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>即時實驗引文（{citationFormat.toUpperCase()}）</span>
                          <button
                            type="button"
                            onClick={() =>
                              handleCopy(
                                `live-cit-${cluster.clusterId}`,
                                citationFormat === 'apa'
                                  ? liveData.formattedCitationAPA
                                  : liveData.formattedCitationIEEE
                              )
                            }
                            className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300 cursor-pointer"
                          >
                            {copiedId === `live-cit-${cluster.clusterId}` ? (
                              <>
                                <Check className="w-3 h-3" /> 已複製
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" /> 複製引文
                              </>
                            )}
                          </button>
                        </div>
                        <p className="text-[11px] text-slate-300 leading-relaxed font-mono-tabular break-all">
                          {citationFormat === 'apa'
                            ? liveData.formattedCitationAPA
                            : liveData.formattedCitationIEEE}
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="py-12 border border-slate-800/90 bg-[#111827] rounded-lg text-center text-xs text-slate-400">
          正在載入真實五年期訓練群組專論...
        </div>
      )}

      {/* Academic & Data Source References */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-4 h-4 text-sky-400 shrink-0" />
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                學術理論、分群診斷與四種統一 RL 架構參考文獻清單
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                涵蓋分群演算法（K-Means / K-Means++ / Spherical Cosine / GMM-EM）與 Silhouette 理論、Q-Learning、Double Q-Learning、Expected SARSA、PPO Actor-Critic 及台股公開資料來源
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
            <button
              type="button"
              onClick={() => setCitationFormat('apa')}
              className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                citationFormat === 'apa'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              APA 7th
            </button>
            <button
              type="button"
              onClick={() => setCitationFormat('ieee')}
              className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                citationFormat === 'ieee'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              IEEE
            </button>
          </div>
        </div>

        <div className="divide-y divide-slate-800/70">
          {ACADEMIC_CITATIONS.map((cit) => {
            const text = citationFormat === 'apa' ? cit.apa : cit.ieee;
            const isCopied = copiedId === cit.id;
            return (
              <div
                key={cit.id}
                className="px-6 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4 hover:bg-[#161F30]/50 transition-colors"
              >
                <div className="space-y-1 max-w-4xl">
                  <div className="text-[11px] text-slate-400">
                    {cit.category} · {cit.year}
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed font-mono-tabular">
                    {text}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(cit.id, text)}
                  className="px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-300 hover:text-white hover:border-slate-500 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 self-start sm:self-center cursor-pointer"
                >
                  {isCopied ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                      已複製
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      複製引文
                    </>
                  )}
                </button>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
