import React, { useMemo, useState } from 'react';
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
  MarketUniverseResponse,
  ModelPolicySnapshot,
  NLPSummaryResponse,
  RL_ARCHITECTURES,
  RL_STATE_FEATURES,
  RealExperimentResult,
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
  chapterOneProse: string;
  chapterTwoProse: string;
  drivers: string[];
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
  const arch = RL_ARCHITECTURES[exp.config.rlArchitecture] ?? RL_ARCHITECTURES.TD_Q_LEARNING;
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

  // Diagnostics alignment
  const clusterQual = exp.clusteringDiagnostics?.perClusterQuality.find(
    (q) => q.clusterId === c.clusterId
  );
  const boundaryAudits = (exp.clusteringDiagnostics?.boundaryAudit ?? []).filter(
    (b) => b.assignedClusterId === c.clusterId
  );
  const boundaryCount = boundaryAudits.filter((b) => b.margin < 0.35).length;

  const sharpeDiffTest = c.testMetrics.sharpeRatio - c.gammaOnClusterTest.sharpeRatio;
  const retDiffTest = c.testMetrics.cumulativeReturnPct - c.gammaOnClusterTest.cumulativeReturnPct;
  const rmseImprove = c.gammaOnClusterTest.rmsePct - c.testMetrics.rmsePct;

  const chapterOneProse =
    `本聚落係於純訓練集期間（${exp.splitBoundaries.trainStart} 至 ${exp.splitBoundaries.trainEnd}，共 ${exp.splitBoundaries.trainDays} 交易日）採用「${algoMeta.label}」（${exp.config.clustering.distanceMetric} 距離與 ${exp.config.clustering.standardization} 標準化）自動萃取，計納入 ${c.memberCount} 檔合格上市櫃標的。產業構成以${topSectors.length ? topSectors.join('、') : '跨產業混合'}為主軸。群心呈現年化波動度 ${c.centroid.annualVolPct.toFixed(1)}%、${exp.config.clustering.momentumWindowDays}日動能 ${c.centroid.momentum60dPct >= 0 ? '+' : ''}${c.centroid.momentum60dPct.toFixed(1)}%、訓練期最大回撤 ${c.centroid.maxDrawdownPct.toFixed(1)}%，以及趨勢穩定度 R²=${c.centroid.trendR2.toFixed(2)}。` +
    (clusterQual
      ? ` 在幾何結構檢驗中，該聚落平均輪廓係數（Silhouette）為 ${clusterQual.avgSilhouette.toFixed(3)}、群內變異 ${clusterQual.withinVariance.toFixed(3)}，其中有 ${boundaryCount} 檔樣本的邊界間隔（Margin）低於 0.35，代表其股價行為正處於跨族群轉換的臨界帶。`
      : '');

  // Policy attribution alignment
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
  const chapterTwoProse =
    (sharpeDiffTest >= 0
      ? `在完全相同的「${arch.fullName}」統一架構下，${c.modelName}於樣本外測試集（${exp.splitBoundaries.testStart} ~ ${exp.splitBoundaries.testEnd}）取得夏普比率 ${c.testMetrics.sharpeRatio.toFixed(2)}（對照組 Gamma 為 ${c.gammaOnClusterTest.sharpeRatio.toFixed(2)}，差距 ${sharpeDiffTest >= 0 ? '+' : ''}${sharpeDiffTest.toFixed(2)}），報酬 RMSE 亦縮減 ${rmseImprove >= 0 ? rmseImprove.toFixed(3) : '0.000'}%，印證專一聚落路徑訓練能有效濃縮同質梯度訊號。`
      : `在採用相同「${arch.shortName}」統一架構下，${c.modelName}於測試集夏普為 ${c.testMetrics.sharpeRatio.toFixed(2)}（對照組 Gamma 為 ${c.gammaOnClusterTest.sharpeRatio.toFixed(2)}），累積報酬差距 ${retDiffTest >= 0 ? '+' : ''}${retDiffTest.toFixed(2)}%，顯示本聚落在測試區間經歷較顯著的盤勢結構轉換，或因成員數較精簡（${c.memberCount} 檔）導致在線權重更新對極端波動較為敏感。`) +
    (modelPolicy && gammaPolicy && primaryDriver
      ? ` 從策略權重歸因觀之，${c.modelName}在測試與保留區間的積極作多比例為 ${modelPolicy.avgActionFreqPct.long.toFixed(1)}%（Gamma 全市場模型為 ${gammaPolicy.avgActionFreqPct.long.toFixed(1)}%），作多決策最依賴「${primaryDriver.label}」（權重 ${primaryDriver.longWeight >= 0 ? '+' : ''}${primaryDriver.longWeight.toFixed(3)}，與 Gamma 差異 ${primaryDriver.deltaVsGamma >= 0 ? '+' : ''}${primaryDriver.deltaVsGamma.toFixed(3)}）。`
      : '');

  const drivers = [
    `訓練期多維特徵座標：年化波動 ${c.centroid.annualVolPct.toFixed(1)}% · 下行波動 ${c.centroid.downsideVolPct.toFixed(1)}% · 最大回撤 ${c.centroid.maxDrawdownPct.toFixed(1)}% · 趨勢 R² ${c.centroid.trendR2.toFixed(2)}。`,
    `統一演算法控制變因：1~${exp.config.clustering.k} 號模型與 Gamma 全數鎖定為 ${arch.fullName}（η=${exp.config.learningRate}、γ=${exp.config.gamma}、交易成本 ${exp.config.txCostBps} bps），測試集超額報酬 ${retDiffTest >= 0 ? '+' : ''}${retDiffTest.toFixed(2)}%。`,
    `近期保留集（${exp.splitBoundaries.reserveStart} ~ ${exp.splitBoundaries.reserveEnd}）樣本外表現：${c.modelName} 累積報酬 ${c.reserveMetrics.cumulativeReturnPct >= 0 ? '+' : ''}${c.reserveMetrics.cumulativeReturnPct.toFixed(2)}%（夏普 ${c.reserveMetrics.sharpeRatio.toFixed(2)}），Gamma 為 ${c.gammaOnClusterReserve.cumulativeReturnPct >= 0 ? '+' : ''}${c.gammaOnClusterReserve.cumulativeReturnPct.toFixed(2)}%（夏普 ${c.gammaOnClusterReserve.sharpeRatio.toFixed(2)}）。`,
  ];

  const riskNote =
    c.centroid.annualVolPct > 35
      ? `高波動警訊：本聚落年化波動達 ${c.centroid.annualVolPct.toFixed(1)}% 且包含 ${boundaryCount} 檔低邊界間隔個股，當市場遭遇流動性衝擊或交易摩擦成本上升（${exp.config.txCostBps} bps）時，策略部位轉換頻率提高易擴大淨值回撤。`
      : `結構偏移警訊：本聚落屬中低波動屬性（年化 ${c.centroid.annualVolPct.toFixed(1)}%），主要風險在於宏觀利率循環或產業輪動導致訓練期與近期保留集之狀態轉移機率出現偏移。`;

  return {
    chapterOneProse,
    chapterTwoProse,
    drivers,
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
  const [nlpError, setNlpError] = useState<string | null>(null);

  const activeArch = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;

  const k = experiment?.clusters.length ?? 6;
  const selectedCluster =
    experiment?.clusters.find((c) => c.clusterId === selectedClusterId) ??
    experiment?.clusters[0];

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

  const handleGenerateLiveSummary = async (clusterId: number) => {
    setLoadingClusterId(clusterId);
    setNlpError(null);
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
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || '無法生成即時 NLP 摘要');
      }

      const key = `${experiment?.runId ?? 'init'}_${clusterId}`;
      setLiveSummaries((prev) => ({
        ...prev,
        [key]: data as NLPSummaryResponse,
      }));
    } catch (err) {
      setNlpError(err instanceof Error ? err.message : 'NLP 摘要生成發生錯誤');
    } finally {
      setLoadingClusterId(null);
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
              08. 分群深度歸納與研究專論（含文獻引文）
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              整合 1～{k} 號聚落之訓練集物理邊界、統一架構（{activeArch.shortName}）決策權重歸因、四架構交叉因子實證與即時盤勢萃取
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
              {expandAllMonograph ? '切換為單一聚落深研視圖' : `展開全部 1～${k} 群完整專論總覽`}
            </button>

            {selectedCluster && (
              <button
                type="button"
                disabled={loadingClusterId === selectedCluster.clusterId}
                onClick={() => handleGenerateLiveSummary(selectedCluster.clusterId)}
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
                    生成 {selectedCluster.modelName} Gemini 實證摘要
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* Dynamic 1~K Cluster Selector */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(experiment?.clusters ?? []).map((c) => (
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
              {c.modelName} · {c.label.replace(/^聚落 \d+（|）$/g, '')} ({c.memberCount} 檔)
            </button>
          ))}
        </div>

        {nlpError && (
          <div className="p-3 bg-rose-950/40 border border-rose-900/70 rounded-md text-xs text-rose-300 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
            <span>{nlpError}</span>
          </div>
        )}
      </section>

      {/* Long-Form Institutional Monograph Blocks */}
      {experiment && clustersToRender.length > 0 ? (
        <div className="space-y-6">
          {clustersToRender.map((cluster) => {
            const synth = buildClusterMonograph(cluster, experiment);
            const liveKey = `${experiment.runId}_${cluster.clusterId}`;
            const liveData = liveSummaries[liveKey];

            // Cross-matrix cells for this cluster (if computed)
            const clusterCrossCells = crossMatrix
              ? crossMatrix.cells.filter((cell) => cell.clusterId === cluster.clusterId)
              : [];
            const bestFitRow = crossMatrix
              ? crossMatrix.bestFitByCluster.find((b) => b.clusterId === cluster.clusterId)
              : null;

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
                      <span>
                        訓練期 {experiment.splitBoundaries.trainStart} ~{' '}
                        {experiment.splitBoundaries.trainEnd}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{cluster.memberCount} 檔合格企業</span>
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
                    disabled={loadingClusterId === cluster.clusterId}
                    onClick={() => handleGenerateLiveSummary(cluster.clusterId)}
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

                {/* Institutional Two-Column Editorial + Quantitative Ledger */}
                <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left Column: Long-Form Editorial Prose */}
                  <div className="lg:col-span-7 space-y-6">
                    {/* I. Physical & Behavioral Boundaries */}
                    <div className="space-y-2">
                      <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                        I. 聚落股價行為與物理邊界稽核
                      </h4>
                      <p className="text-sm text-slate-300 leading-relaxed max-w-3xl">
                        {synth.chapterOneProse}
                      </p>
                    </div>

                    {/* II. Unified RL Policy Attribution */}
                    <div className="space-y-2 pt-4 border-t border-slate-800/70">
                      <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                        II. 統一強化學習策略歸因（模型決策權重與 Gamma 差異）
                      </h4>
                      <p className="text-sm text-slate-300 leading-relaxed max-w-3xl">
                        {synth.chapterTwoProse}
                      </p>

                      {synth.topPolicyDrivers.length > 0 && (
                        <div className="mt-3 border border-slate-800/80 bg-[#0B101B] rounded-md overflow-hidden">
                          <table className="w-full text-xs text-left">
                            <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                              <tr>
                                <th className="py-2 px-3 font-medium">主要驅動狀態因子</th>
                                <th className="py-2 px-3 font-medium text-right">
                                  {cluster.modelName} 作多權重
                                </th>
                                <th className="py-2 px-3 font-medium text-right">Gamma 作多權重</th>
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

                    {/* III. Cross-Factor Architecture Empirical Matrix */}
                    <div className="space-y-2.5 pt-4 border-t border-slate-800/70">
                      <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
                        III. 跨架構交叉因子實證對照（4 種統一 RL 架構）
                      </h4>
                      {clusterCrossCells.length > 0 ? (
                        <div className="space-y-2.5">
                          <p className="text-xs text-slate-300 leading-relaxed max-w-3xl">
                            在相同聚落成員與零洩漏切分下，四種 RL 架構於此群集之測試集實證結果如下
                            {bestFitRow ? (
                              <>
                                ：最適配架構為{' '}
                                <span className="text-emerald-400 font-semibold">
                                  {RL_ARCHITECTURES[bestFitRow.bestArchId].fullName}
                                </span>
                                （測試集夏普{' '}
                                <span className="font-mono-tabular">
                                  {bestFitRow.bestTestSharpe.toFixed(2)}
                                </span>
                                ，超越對照組 Gamma 計{' '}
                                <span className="font-mono-tabular">
                                  {bestFitRow.bestSharpeAlpha >= 0 ? '+' : ''}
                                  {bestFitRow.bestSharpeAlpha.toFixed(2)}
                                </span>
                                ）。
                              </>
                            ) : (
                              '。'
                            )}
                          </p>
                          <div className="border border-slate-800/80 bg-[#0B101B] rounded-md overflow-hidden">
                            <table className="w-full text-xs text-left">
                              <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                                <tr>
                                  <th className="py-2 px-3 font-medium">RL 架構</th>
                                  <th className="py-2 px-3 font-medium text-right">測試夏普</th>
                                  <th className="py-2 px-3 font-medium text-right">Gamma 夏普</th>
                                  <th className="py-2 px-3 font-medium text-right">夏普差 Alpha</th>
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
                                        className={`py-2 px-3 text-right ${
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
                        </div>
                      ) : (
                        <div className="p-3.5 bg-[#090D16] border border-slate-800 rounded-md flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                          <p className="text-xs text-slate-400 leading-relaxed">
                            尚未執行「4 架構 × {k} 聚落」全交叉矩陣實驗。執行後將自動於此章節寫入四種演算法在本聚落的夏普比較與最適配架構判定。
                          </p>
                          {onNavigateToCrossMatrix && (
                            <button
                              type="button"
                              onClick={onNavigateToCrossMatrix}
                              className="px-3 py-1.5 text-xs font-medium bg-[#161F30] text-sky-400 border border-slate-700 rounded hover:border-sky-500 inline-flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              前往 06. 架構交叉因子分析
                              <ArrowRight className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      )}
                    </div>

                    {/* IV. Live Gemini Synthesis & Risk Note */}
                    {liveData && (
                      <div className="space-y-2 pt-4 border-t border-slate-800/70">
                        <h4 className="text-xs font-semibold tracking-wider text-emerald-400 uppercase">
                          IV. Gemini 即時實證摘要（結合最新盤勢報價）
                        </h4>
                        <p className="text-sm text-slate-200 leading-relaxed max-w-3xl">
                          {liveData.executiveSummary}
                        </p>
                        <ul className="space-y-1 text-xs text-slate-300 leading-relaxed list-disc list-inside">
                          {liveData.regimeDrivers.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    <div className="pt-3 border-t border-slate-800/80 text-xs text-slate-400 leading-relaxed">
                      <span className="text-amber-400 font-medium mr-1.5">風險稽核備註：</span>
                      {liveData ? liveData.riskNote : synth.riskNote}
                    </div>
                  </div>

                  {/* Right Column: Statistical Margin Ledger & Attribution */}
                  <div className="lg:col-span-5 bg-[#0D131F] border border-slate-800 rounded-md p-5 flex flex-col justify-between space-y-5">
                    <div className="space-y-3">
                      <div className="flex items-center justify-between text-xs font-medium text-slate-200 pb-2 border-b border-slate-800/70">
                        <span>聚落實證帳本與統計邊界</span>
                        <span className="text-sky-400 font-mono-tabular">{activeArch.shortName}</span>
                      </div>

                      <dl className="divide-y divide-slate-800/70 text-xs">
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">主要產業構成</dt>
                          <dd className="text-slate-200 text-right">
                            {synth.sectors.length > 0 ? synth.sectors.join('、') : '--'}
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">群內代表企業</dt>
                          <dd className="text-slate-200 font-mono-tabular text-right">
                            {cluster.representativeStocks
                              .map((s) => `${s.code} ${s.name}`)
                              .join(' · ')}
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">訓練特徵（波動 / 動能 / 回撤）</dt>
                          <dd className="text-slate-200 font-mono-tabular text-right">
                            {cluster.centroid.annualVolPct.toFixed(1)}% /{' '}
                            {cluster.centroid.momentum60dPct >= 0 ? '+' : ''}
                            {cluster.centroid.momentum60dPct.toFixed(1)}% /{' '}
                            {cluster.centroid.maxDrawdownPct.toFixed(1)}%
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">輪廓係數 / 低邊界樣本</dt>
                          <dd className="text-slate-200 font-mono-tabular text-right">
                            {synth.silhouetteScore !== null
                              ? synth.silhouetteScore.toFixed(3)
                              : '--'}{' '}
                            / {synth.boundaryCount} 檔
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">測試集夏普 (模型 vs Gamma)</dt>
                          <dd className="font-mono-tabular text-right">
                            <span className="text-sky-400 font-semibold">
                              {cluster.testMetrics.sharpeRatio.toFixed(2)}
                            </span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400">
                              {cluster.gammaOnClusterTest.sharpeRatio.toFixed(2)}
                            </span>
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">測試集累積報酬 (vs Gamma)</dt>
                          <dd className="font-mono-tabular text-right">
                            <span className="text-sky-400">
                              {cluster.testMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                              {cluster.testMetrics.cumulativeReturnPct.toFixed(2)}%
                            </span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400">
                              {cluster.gammaOnClusterTest.cumulativeReturnPct >= 0 ? '+' : ''}
                              {cluster.gammaOnClusterTest.cumulativeReturnPct.toFixed(2)}%
                            </span>
                          </dd>
                        </div>
                        <div className="py-2 flex justify-between gap-4">
                          <dt className="text-slate-400">近期保留集夏普 (vs Gamma)</dt>
                          <dd className="font-mono-tabular text-right">
                            <span className="text-violet-400 font-semibold">
                              {cluster.reserveMetrics.sharpeRatio.toFixed(2)}
                            </span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400">
                              {cluster.gammaOnClusterReserve.sharpeRatio.toFixed(2)}
                            </span>
                          </dd>
                        </div>
                        {synth.modelPolicy && synth.gammaPolicy && (
                          <div className="py-2 flex justify-between gap-4">
                            <dt className="text-slate-400">測試期多 / 平 / 防守動作佔比</dt>
                            <dd className="text-slate-200 font-mono-tabular text-right">
                              {synth.modelPolicy.avgActionFreqPct.long.toFixed(0)}% /{' '}
                              {synth.modelPolicy.avgActionFreqPct.cash.toFixed(0)}% /{' '}
                              {synth.modelPolicy.avgActionFreqPct.defensive.toFixed(0)}%
                            </dd>
                          </div>
                        )}
                      </dl>
                    </div>

                    <div className="space-y-2 pt-3 border-t border-slate-800/80">
                      <div className="text-[11px] font-medium text-slate-300">實驗參數實證軌跡</div>
                      <ul className="space-y-1.5 text-[11px] text-slate-400 leading-relaxed">
                        {synth.drivers.map((d, idx) => (
                          <li key={idx}>{d}</li>
                        ))}
                      </ul>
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
          正在載入真實五年期訓練聚落專論...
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
                涵蓋 K-Means / Silhouette 分群品質理論、Q-Learning、Double Q-Learning、Expected SARSA、PPO Actor-Critic 及台股公開資料來源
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
