import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDownRight,
  ArrowUpRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Copy,
  Crosshair,
  Download,
  Grid,
  Layers,
  RefreshCw,
  Search,
  Sliders,
  Sparkles,
} from 'lucide-react';
import {
  ACADEMIC_CITATIONS,
  CLUSTERING_ALGORITHMS,
  CLUSTER_FEATURE_META,
  CLUSTER_PROFILES,
  ClusterTrainResult,
  CrossFactorMatrixResult,
  DataSyncStatus,
  MarketType,
  MarketUniverseResponse,
  ModelPolicySnapshot,
  NLPSummaryResponse,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RL_STATE_FEATURES,
  RealExperimentResult,
  SplitSegment,
  StockBoundaryAuditRow,
  StockClusterPoint,
  StockDayTraceRow,
  StockTimeSeriesDetail,
  StockTrainingProfileResponse,
  StockVerificationRow,
  evaluateH1Verdict,
} from '../shared/quantModel';
import { buildSingleArchAnovaFromStockResults } from '../shared/anovaStats';
import { AnovaAnalysisPanel } from '../components/AnovaAnalysisPanel';
import type { ExportedReportSnapshot, ExportedStockTraceBundle } from './types';

function escapeCsvCell(val: string | number): string {
  const s = String(val ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/* ============================================================================
 * 00. Read-Only Express Research Summary
 * ========================================================================== */
export const ReadOnlyExpressSummary: React.FC<{
  snapshot: ExportedReportSnapshot;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  onNavigateTab: (
    tab:
      | 'clustering-diag'
      | 'clustering'
      | 'rl-lab'
      | 'attribution'
      | 'backtest'
      | 'cross-matrix'
      | 'overview'
      | 'nlp-citations',
    clusterId?: number
  ) => void;
}> = ({ snapshot, selectedClusterId, onSelectClusterId, onNavigateTab }) => {
  const { experiment, syncStatus, crossMatrix, nlpSummaries } = snapshot;
  const cfg = experiment.config.clustering;
  const kCount = cfg.k;
  const activeArchMeta = RL_ARCHITECTURES[experiment.config.rlArchitecture];
  const activeAlgoMeta = CLUSTERING_ALGORITHMS[cfg.algorithm];

  const h1Test = useMemo(
    () => evaluateH1Verdict(experiment.overallClusterRLTest, experiment.overallGammaTest),
    [experiment]
  );
  const h1Reserve = useMemo(
    () => evaluateH1Verdict(experiment.overallClusterRLReserve, experiment.overallGammaReserve),
    [experiment]
  );

  const winTestCount = useMemo(
    () =>
      experiment.clusters.filter(
        (c) => c.testMetrics.sharpeRatio > c.gammaOnClusterTest.sharpeRatio
      ).length,
    [experiment]
  );
  const winReserveCount = useMemo(
    () =>
      experiment.clusters.filter(
        (c) => c.reserveMetrics.sharpeRatio > c.gammaOnClusterReserve.sharpeRatio
      ).length,
    [experiment]
  );

  const selectedCluster = useMemo(
    () =>
      experiment.clusters.find((c) => c.clusterId === selectedClusterId) ??
      experiment.clusters[0] ??
      null,
    [experiment, selectedClusterId]
  );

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

    const xAt = (i: number) => pad.l + (i / Math.max(1, n - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minV) / span) * (H - pad.t - pad.b);
    const buildPath = (arr: number[]) =>
      arr
        .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
        .join(' ');

    return {
      W,
      H,
      pad,
      cPath: buildPath(cAll),
      gPath: buildPath(gAll),
      splitX: xAt(Math.max(0, cTest.length - 1)),
      baseY: yAt(1),
      cEndPct: ((cAll[cAll.length - 1] ?? 1) - 1) * 100,
      gEndPct: ((gAll[gAll.length - 1] ?? 1) - 1) * 100,
    };
  }, [selectedCluster]);

  const activeNlp = selectedCluster ? nlpSummaries[String(selectedCluster.clusterId)] : undefined;

  return (
    <div className="space-y-6">
      {/* 1. Snapshot Locked Configuration Banner */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div className="space-y-1">
            <p className="text-xs font-medium text-sky-400">
              00. 實證快照總覽 · 單頁整合分群規格、RL 訓練驗證、H₁ 判決與交叉因子檢定（唯讀公開展示版）
            </p>
            <h1 className="text-lg sm:text-xl font-semibold text-slate-50">
              TW-ClusterRL 實證研究快照總覽（K={kCount} · {activeAlgoMeta.label} × {activeArchMeta.shortName}）
            </h1>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 font-mono-tabular">
              <span>資料基準日：{snapshot.tradeDate}</span>
              <span aria-hidden="true">·</span>
              <span>距離尺度：{cfg.distanceMetric} · 標準化：{cfg.standardization} · 動能：{cfg.momentumWindowDays}D</span>
              <span aria-hidden="true">·</span>
              <span>快取母體 {syncStatus.cachedCount.toLocaleString()} / {syncStatus.totalUniverse.toLocaleString()} 檔</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onNavigateTab('rl-lab')}
              className="px-3.5 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors whitespace-nowrap cursor-pointer"
            >
              檢視 04. 個股訓練剖析
            </button>
            <button
              type="button"
              onClick={() => onNavigateTab('clustering')}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 whitespace-nowrap cursor-pointer"
            >
              檢視 03. 全市場分群光譜
            </button>
          </div>
        </div>

        {/* Locked Factor Summary Grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-1">
            <div className="text-slate-400 text-[11px]">因子 A：股價行為分群方法</div>
            <div className="font-semibold text-slate-100">
              K = {kCount} 群組 · {activeAlgoMeta.label}
            </div>
            <div className="text-[11px] text-slate-400 font-mono-tabular">
              {cfg.distanceMetric} · {cfg.standardization} · {cfg.momentumWindowDays}D 動能
            </div>
          </div>
          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-1">
            <div className="text-slate-400 text-[11px]">因子 B：對照組設計 (H₁)</div>
            <div className="font-semibold text-slate-100">
              群組 1～{kCount} 模型 vs. 未分群之對照模型
            </div>
            <div className="text-[11px] text-slate-400 font-mono-tabular">
              零資料洩漏切分 {experiment.config.trainPct}% / {experiment.config.testPct}% / {experiment.config.reservePct}%
            </div>
          </div>
          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3.5 space-y-1">
            <div className="text-slate-400 text-[11px]">因子 C：統一控制強化學習架構</div>
            <div className="font-semibold text-slate-100">{activeArchMeta.fullName}</div>
            <div className="text-[11px] text-slate-400 font-mono-tabular">
              {experiment.config.passes} Passes · α={experiment.config.learningRate} · γ={experiment.config.gamma} · {experiment.config.txCostBps} bps
            </div>
          </div>
        </div>
      </section>

      {/* 2. H1 Hypothesis Verdict + Core 4 KPI Strip */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pb-5 border-b border-slate-800/80">
          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">
                測試集實證判決 (TEST · {experiment.splitBoundaries.testDays} 日)
              </div>
              <div
                className={`text-sm font-semibold ${
                  h1Test.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Test.status === 'rejected'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                }`}
              >
                {h1Test.label}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-sky-400 font-semibold">{winTestCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {h1Test.sharpeDelta >= 0 ? '+' : ''}{h1Test.sharpeDelta.toFixed(2)} · ΔReturn{' '}
                {h1Test.returnDelta >= 0 ? '+' : ''}{h1Test.returnDelta.toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">
                近期保留集實證判決 (RESERVE · {experiment.splitBoundaries.reserveDays} 日)
              </div>
              <div
                className={`text-sm font-semibold ${
                  h1Reserve.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Reserve.status === 'rejected'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                }`}
              >
                {h1Reserve.label}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-violet-400 font-semibold">{winReserveCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {h1Reserve.sharpeDelta >= 0 ? '+' : ''}{h1Reserve.sharpeDelta.toFixed(2)} · ΔReturn{' '}
                {h1Reserve.returnDelta >= 0 ? '+' : ''}{h1Reserve.returnDelta.toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-6">
          <div className="space-y-1">
            <p className="text-xs text-slate-400">五年期合格實盤樣本</p>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {experiment.eligibleStockCount.toLocaleString()}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                檔（排除 {experiment.excludedStockCount} 檔）
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              訓練 {experiment.splitBoundaries.trainDays} 日 · 測試 {experiment.splitBoundaries.testDays} 日 · 保留 {experiment.splitBoundaries.reserveDays} 日
            </p>
          </div>

          <div className="space-y-1 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">測試集夏普比率（分群 vs. 未分群對照）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-sky-400 font-mono-tabular">
                {experiment.overallClusterRLTest.sharpeRatio.toFixed(2)}
              </span>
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
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              未分群之對照模型：{experiment.overallGammaTest.sharpeRatio.toFixed(2)}
            </p>
          </div>

          <div className="space-y-1 xl:border-l xl:border-slate-800/80 xl:pl-6">
            <p className="text-xs text-slate-400">近期保留集累計報酬</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {experiment.overallClusterRLReserve.cumulativeReturnPct >= 0 ? '+' : ''}
                {experiment.overallClusterRLReserve.cumulativeReturnPct.toFixed(1)}%
              </span>
              <span
                className={`text-xs font-mono-tabular ${
                  h1Reserve.returnDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                Δ {h1Reserve.returnDelta >= 0 ? '+' : ''}
                {h1Reserve.returnDelta.toFixed(1)}%
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              未分群對照：{experiment.overallGammaReserve.cumulativeReturnPct.toFixed(1)}%
            </p>
          </div>

          <div className="space-y-1 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">訓練集平均輪廓係數 (Silhouette)</p>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl font-semibold text-emerald-400 font-mono-tabular">
                {experiment.clusteringDiagnostics.avgSilhouette.toFixed(3)}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                DB {experiment.clusteringDiagnostics.daviesBouldin.toFixed(2)}
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-tabular">
              {activeAlgoMeta.label} · 耗時 {(experiment.durationMs / 1000).toFixed(1)}s
            </p>
          </div>
        </div>
      </section>

      {/* 3. Cluster 1..K Matrix Table (Left) + Selected Cluster Curve & Summary (Right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <section className="xl:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                群組 1～{kCount} 模型 vs. 未分群之對照模型 實證對照表
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                點選任一群組列可於右側檢視樣本外淨值曲線、代表個股與歸納摘要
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
                {experiment.clusters.map((c) => {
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
              </tbody>
            </table>
          </div>
        </section>

        {/* Right: Quick Cluster Inspector */}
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

              <div className="pt-3 border-t border-slate-800/80 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-200 inline-flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                    群組快照歸納摘要
                  </span>
                  <button
                    type="button"
                    onClick={() => onNavigateTab('nlp-citations', selectedCluster.clusterId)}
                    className="px-3 py-1 text-[11px] bg-[#161F30] text-sky-300 border border-sky-500/50 rounded hover:bg-sky-500/15 cursor-pointer whitespace-nowrap"
                  >
                    檢視完整專論與文獻
                  </button>
                </div>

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
                  </div>
                ) : (
                  <p className="text-xs text-slate-400">
                    本群組年化波動 {selectedCluster.centroid.annualVolPct.toFixed(1)}%、動能{' '}
                    {selectedCluster.centroid.momentum60dPct >= 0 ? '+' : ''}
                    {selectedCluster.centroid.momentum60dPct.toFixed(1)}%，測試集夏普{' '}
                    {selectedCluster.testMetrics.sharpeRatio.toFixed(2)} vs. 對照模型{' '}
                    {selectedCluster.gammaOnClusterTest.sharpeRatio.toFixed(2)}。
                  </p>
                )}
              </div>
            </>
          ) : null}
        </section>
      </div>

      {/* 4. Compact 4-Architecture Cross-Factor Strip */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              跨 RL 架構交叉檢定摘要（因子 C：4 種強化學習演算法）
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              固定目前分群設定 K={kCount}，比較 TD Q-Learning、Double Q、SARSA 與 Actor-Critic PPO 之樣本外分群超額效益 Δ
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigateTab('cross-matrix')}
            className="px-3 py-1.5 text-xs bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-slate-500 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
          >
            <Grid className="w-3.5 h-3.5 text-slate-400" />
            完整 ANOVA 矩陣
          </button>
        </div>

        {crossMatrix ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {crossMatrix.archSummaries.map((arch) => {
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
                    <span className={`text-xs ${delta >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      Δ {delta >= 0 ? '+' : ''}
                      {delta.toFixed(2)}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400 font-mono-tabular">
                    對照 {arch.overallGammaTestSharpe.toFixed(2)} · 勝出 {arch.clusterWinCount}/
                    {crossMatrix.clusteringConfig.k} 群
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="text-xs text-slate-400 font-mono-tabular">
            本次快照未附帶 4 架構交叉矩陣資料，可於「07. 跨架構交叉矩陣與 ANOVA」檢視單架構雙因子檢定。
          </div>
        )}
      </section>
    </div>
  );
};

/* ============================================================================
 * 02. Read-Only Clustering Diagnostics
 * ========================================================================== */
export const ReadOnlyClusteringDiagnostics: React.FC<{
  experiment: RealExperimentResult;
}> = ({ experiment }) => {
  const diagnostics = experiment.clusteringDiagnostics;
  const cfg = diagnostics.config;
  const [boundaryClusterFilter, setBoundaryClusterFilter] = useState<number | 'all'>('all');
  const [boundarySort, setBoundarySort] = useState<'ambiguous' | 'core'>('ambiguous');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedBoundaryStock, setSelectedBoundaryStock] =
    useState<StockBoundaryAuditRow | null>(diagnostics.boundaryAudit[0] ?? null);

  const elbowSvg = useMemo(() => {
    const pts = diagnostics.elbowCurve ?? [];
    if (pts.length === 0) return null;
    const W = 620;
    const H = 220;
    const pad = { l: 54, r: 48, t: 20, b: 28 };
    const maxIn = Math.max(100, ...pts.map((p) => p.inertia)) * 1.08;
    const minIn = Math.min(...pts.map((p) => p.inertia)) * 0.9;
    const spanIn = Math.max(1, maxIn - minIn);
    const minSil = Math.min(0, ...pts.map((p) => p.avgSilhouette)) - 0.03;
    const maxSil = Math.max(0.5, ...pts.map((p) => p.avgSilhouette)) + 0.05;
    const spanSil = Math.max(0.1, maxSil - minSil);

    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, pts.length - 1)) * (W - pad.l - pad.r);
    const yIn = (val: number) => H - pad.b - ((val - minIn) / spanIn) * (H - pad.t - pad.b);
    const ySil = (val: number) => H - pad.b - ((val - minSil) / spanSil) * (H - pad.t - pad.b);

    const inPath = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yIn(p.inertia).toFixed(1)}`)
      .join(' ');
    const silPath = pts
      .map(
        (p, i) =>
          `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${ySil(p.avgSilhouette).toFixed(1)}`
      )
      .join(' ');

    const bestSilPoint = [...pts].sort((a, b) => b.avgSilhouette - a.avgSilhouette)[0];
    return { W, H, pad, pts, xAt, yIn, ySil, inPath, silPath, minIn, maxIn, minSil, maxSil, bestSilPoint };
  }, [diagnostics.elbowCurve]);

  const iterSvg = useMemo(() => {
    const trace = diagnostics.iterationTrace ?? [];
    if (trace.length === 0) return null;
    const W = 520;
    const H = 185;
    const pad = { l: 52, r: 44, t: 18, b: 26 };
    const minIn = Math.min(...trace.map((t) => t.inertia)) * 0.98;
    const maxIn = Math.max(...trace.map((t) => t.inertia)) * 1.02;
    const spanIn = Math.max(1, maxIn - minIn);
    const maxShift = Math.max(0.05, ...trace.map((t) => t.centroidShift));
    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, trace.length - 1)) * (W - pad.l - pad.r);
    const yIn = (v: number) => H - pad.b - ((v - minIn) / spanIn) * (H - pad.t - pad.b);
    const yShift = (v: number) => H - pad.b - (v / maxShift) * (H - pad.t - pad.b);
    const inPath = trace
      .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yIn(t.inertia).toFixed(1)}`)
      .join(' ');
    const shiftPath = trace
      .map(
        (t, i) =>
          `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yShift(t.centroidShift).toFixed(1)}`
      )
      .join(' ');
    return { W, H, pad, trace, xAt, yIn, yShift, inPath, shiftPath, minIn, maxIn, maxShift };
  }, [diagnostics.iterationTrace]);

  const filteredBoundaryRows = useMemo(() => {
    const all = diagnostics.boundaryAudit ?? [];
    const q = searchQuery.trim().toLowerCase();
    const filtered = all.filter((r) => {
      if (boundaryClusterFilter !== 'all' && r.assignedClusterId !== boundaryClusterFilter)
        return false;
      if (
        q &&
        !r.code.toLowerCase().includes(q) &&
        !r.name.toLowerCase().includes(q) &&
        !r.sector.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
    return boundarySort === 'ambiguous'
      ? [...filtered].sort((a, b) => a.margin - b.margin)
      : [...filtered].sort((a, b) => b.margin - a.margin);
  }, [diagnostics.boundaryAudit, boundaryClusterFilter, boundarySort, searchQuery]);

  return (
    <div className="space-y-6">
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-2">
        <p className="text-xs font-medium text-sky-400">
          02. 分群實驗設定與數學診斷（Train Set Only · 零資料洩漏）
        </p>
        <h2 className="text-lg font-semibold text-slate-50">
          已鎖定分群參數、特徵權重與中間分離度檢驗（Elbow / Silhouette / 邊界餘裕）
        </h2>
        <p className="text-xs text-slate-400">
          訓練期範圍：{diagnostics.trainDateRange} · 合格個股 {diagnostics.eligibleStockCount} 檔
        </p>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <section className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800/80">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Sliders className="w-4 h-4 text-sky-400" />
              實驗採用分群參數（唯讀）
            </div>
            <span className="text-[11px] font-mono-tabular text-sky-400">K = {cfg.k}</span>
          </div>

          <dl className="divide-y divide-slate-800/70 text-xs">
            <div className="py-2 flex justify-between gap-4">
              <dt className="text-slate-400">分群演算法</dt>
              <dd className="text-slate-100 font-medium text-right">
                {CLUSTERING_ALGORITHMS[cfg.algorithm].label}
              </dd>
            </div>
            <div className="py-2 flex justify-between gap-4">
              <dt className="text-slate-400">距離尺度</dt>
              <dd className="text-slate-200 font-mono-tabular">{cfg.distanceMetric}</dd>
            </div>
            <div className="py-2 flex justify-between gap-4">
              <dt className="text-slate-400">特徵標準化</dt>
              <dd className="text-slate-200 font-mono-tabular">{cfg.standardization}</dd>
            </div>
            <div className="py-2 flex justify-between gap-4">
              <dt className="text-slate-400">動能視窗 / 最大迭代</dt>
              <dd className="text-slate-200 font-mono-tabular">
                {cfg.momentumWindowDays}D / {cfg.maxIterations} 輪
              </dd>
            </div>
          </dl>

          <div className="space-y-2 pt-2 border-t border-slate-800/80">
            <div className="text-xs font-medium text-slate-200">行為特徵權重配置</div>
            {CLUSTER_FEATURE_META.map((feat) => {
              const w = cfg.featureWeights[feat.key] ?? 0;
              return (
                <div key={feat.key} className="space-y-1 text-[11px]">
                  <div className="flex justify-between">
                    <span className="text-slate-300">{feat.label}</span>
                    <span className="font-mono-tabular text-sky-400">{w.toFixed(1)}×</span>
                  </div>
                  <div className="h-1.5 bg-[#090D16] rounded overflow-hidden">
                    <div
                      className="h-full bg-sky-500 rounded"
                      style={{ width: `${Math.min(100, (w / 2) * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="xl:col-span-8 space-y-6">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">平均 Silhouette 輪廓係數</div>
              <div className="text-xl font-semibold font-mono-tabular text-sky-400">
                {diagnostics.avgSilhouette.toFixed(3)}
              </div>
              <div className="text-[11px] text-slate-400">
                {diagnostics.avgSilhouette >= 0.35 ? '結構良好 · 群間清晰' : '中等重疊 · 建議觀察邊界'}
              </div>
            </div>
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">Davies-Bouldin 指數</div>
              <div className="text-xl font-semibold font-mono-tabular text-slate-100">
                {diagnostics.daviesBouldin.toFixed(3)}
              </div>
              <div className="text-[11px] text-slate-400">越低代表群內緊密、群距越遠</div>
            </div>
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">群內總慣性 (WCSS)</div>
              <div className="text-xl font-semibold font-mono-tabular text-slate-100">
                {diagnostics.finalInertia.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                於第 {diagnostics.convergedIterations} 輪收斂
              </div>
            </div>
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">PCA 雙軸解釋變異比</div>
              <div className="text-xl font-semibold font-mono-tabular text-emerald-400">
                {(
                  diagnostics.explainedPcaVariancePct[0] + diagnostics.explainedPcaVariancePct[1]
                ).toFixed(1)}
                %
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                PC1 {diagnostics.explainedPcaVariancePct[0]}% + PC2{' '}
                {diagnostics.explainedPcaVariancePct[1]}%
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Elbow 慣性曲線 vs. Silhouette 係數（K=2～10）
                  </h3>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    {elbowSvg?.bestSilPoint
                      ? `最佳輪廓係數點落於 K=${elbowSvg.bestSilPoint.k}（${elbowSvg.bestSilPoint.avgSilhouette.toFixed(3)}），本次選定 K=${cfg.k}`
                      : ''}
                  </p>
                </div>
                <div className="flex items-center gap-3 text-[11px]">
                  <span className="inline-flex items-center gap-1 text-sky-400">
                    <span className="w-2.5 h-0.5 bg-sky-400 inline-block" /> WCSS
                  </span>
                  <span className="inline-flex items-center gap-1 text-emerald-400">
                    <span className="w-2.5 h-0.5 bg-emerald-400 inline-block" /> Silhouette
                  </span>
                </div>
              </div>
              {elbowSvg && (
                <svg viewBox={`0 0 ${elbowSvg.W} ${elbowSvg.H}`} className="w-full h-[215px]">
                  {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
                    const y =
                      elbowSvg.H -
                      elbowSvg.pad.b -
                      t * (elbowSvg.H - elbowSvg.pad.t - elbowSvg.pad.b);
                    const inVal = elbowSvg.minIn + t * (elbowSvg.maxIn - elbowSvg.minIn);
                    const silVal = elbowSvg.minSil + t * (elbowSvg.maxSil - elbowSvg.minSil);
                    return (
                      <g key={i}>
                        <line
                          x1={elbowSvg.pad.l}
                          y1={y}
                          x2={elbowSvg.W - elbowSvg.pad.r}
                          y2={y}
                          stroke="rgba(148,163,184,0.1)"
                        />
                        <text
                          x={elbowSvg.pad.l - 6}
                          y={y + 3}
                          textAnchor="end"
                          fill="#64748B"
                          fontSize="9"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {Math.round(inVal)}
                        </text>
                        <text
                          x={elbowSvg.W - elbowSvg.pad.r + 6}
                          y={y + 3}
                          textAnchor="start"
                          fill="#34D399"
                          fontSize="9"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {silVal.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}
                  <path d={elbowSvg.inPath} fill="none" stroke="#38BDF8" strokeWidth="2.2" />
                  <path
                    d={elbowSvg.silPath}
                    fill="none"
                    stroke="#34D399"
                    strokeWidth="2.2"
                    strokeDasharray="4 2"
                  />
                  {elbowSvg.pts.map((p, i) => {
                    const cx = elbowSvg.xAt(i);
                    const cyIn = elbowSvg.yIn(p.inertia);
                    const cySil = elbowSvg.ySil(p.avgSilhouette);
                    const isSelected = p.k === cfg.k;
                    return (
                      <g key={p.k}>
                        {isSelected && (
                          <line
                            x1={cx}
                            y1={elbowSvg.pad.t}
                            x2={cx}
                            y2={elbowSvg.H - elbowSvg.pad.b}
                            stroke="rgba(245, 158, 11, 0.55)"
                            strokeWidth="1.5"
                            strokeDasharray="3 3"
                          />
                        )}
                        <circle cx={cx} cy={cyIn} r={isSelected ? 4.5 : 3} fill={isSelected ? '#F59E0B' : '#38BDF8'} />
                        <circle cx={cx} cy={cySil} r={isSelected ? 4.5 : 3} fill={isSelected ? '#F59E0B' : '#34D399'} />
                        <text
                          x={cx}
                          y={elbowSvg.H - 8}
                          textAnchor="middle"
                          fill={isSelected ? '#F59E0B' : '#94A3B8'}
                          fontSize="10"
                          fontWeight={isSelected ? '700' : '400'}
                          fontFamily="JetBrains Mono, monospace"
                        >
                          K={p.k}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>

            <div className="lg:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">演算法迭代收斂過程</h3>
                <p className="text-[11px] text-slate-400 mt-0.5">WCSS 目標函數下降與群心位移收斂</p>
              </div>
              {iterSvg && (
                <svg viewBox={`0 0 ${iterSvg.W} ${iterSvg.H}`} className="w-full h-[180px]">
                  <line
                    x1={iterSvg.pad.l}
                    y1={iterSvg.H - iterSvg.pad.b}
                    x2={iterSvg.W - iterSvg.pad.r}
                    y2={iterSvg.H - iterSvg.pad.b}
                    stroke="rgba(148,163,184,0.2)"
                  />
                  <path d={iterSvg.inPath} fill="none" stroke="#38BDF8" strokeWidth="2.2" />
                  <path d={iterSvg.shiftPath} fill="none" stroke="#F59E0B" strokeWidth="1.8" strokeDasharray="3 3" />
                  <text x={iterSvg.pad.l - 6} y={iterSvg.pad.t + 6} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    {Math.round(iterSvg.maxIn)}
                  </text>
                  <text x={iterSvg.pad.l - 6} y={iterSvg.H - iterSvg.pad.b} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    {Math.round(iterSvg.minIn)}
                  </text>
                  <text x={iterSvg.pad.l} y={iterSvg.H - 8} fill="#94A3B8" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    Iter 1
                  </text>
                  <text x={iterSvg.W - iterSvg.pad.r} y={iterSvg.H - 8} textAnchor="end" fill="#94A3B8" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    Iter {iterSvg.trace.length}
                  </text>
                </svg>
              )}
              <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono-tabular pt-1 border-t border-slate-800/70">
                <span className="text-sky-400">實線：WCSS 目標函數</span>
                <span className="text-amber-400">虛線：最大群心位移</span>
              </div>
            </div>
          </div>

          <div className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-800/80 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                各群組內聚度與分離品質明細（K = {cfg.k}）
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                    <th className="py-2.5 px-4">群組標籤</th>
                    <th className="py-2.5 px-3 text-right">群內個股數</th>
                    <th className="py-2.5 px-3 text-right">群內變異數</th>
                    <th className="py-2.5 px-3 text-right">平均 Silhouette</th>
                    <th className="py-2.5 px-3 text-right">最低 Silhouette</th>
                    <th className="py-2.5 px-4 text-right">邊界曖昧股數</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
                  {diagnostics.perClusterQuality.map((row) => (
                    <tr key={row.clusterId} className="hover:bg-[#161F30]/60">
                      <td className="py-2.5 px-4 font-sans">
                        <div className="flex items-center gap-2">
                          <span className="w-2.5 h-2.5 rounded-xs shrink-0" style={{ backgroundColor: row.color }} />
                          <span className="text-slate-100 font-medium">{row.modelName}</span>
                          <span className="text-slate-400">· {row.label}</span>
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">{row.memberCount} 檔</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{row.withinVariance.toFixed(3)}</td>
                      <td className={`py-2.5 px-3 text-right font-semibold ${row.avgSilhouette >= 0.25 ? 'text-emerald-400' : row.avgSilhouette >= 0.1 ? 'text-sky-400' : 'text-amber-400'}`}>
                        {row.avgSilhouette.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">{row.minSilhouette.toFixed(3)}</td>
                      <td className="py-2.5 px-4 text-right text-amber-400">{row.boundaryStockCount} 檔</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>

      {/* Boundary Margin Audit */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              個股分群邊界診斷：指派群心距離 (d₁) vs. 次近替代群距離 (d₂)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              餘裕 Δ = d₂ - d₁ 越小表示愈接近兩群交界
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative w-44">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="搜尋代號/名稱..."
                className="w-full pl-7 pr-2.5 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
              />
            </div>
            <select
              value={boundaryClusterFilter === 'all' ? 'all' : String(boundaryClusterFilter)}
              onChange={(e) =>
                setBoundaryClusterFilter(e.target.value === 'all' ? 'all' : Number(e.target.value))
              }
              className="px-2.5 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-200 focus:outline-none focus:border-sky-500"
            >
              <option value="all">全部群組 (K={cfg.k})</option>
              {diagnostics.perClusterQuality.map((c) => (
                <option key={c.clusterId} value={c.clusterId}>
                  {c.modelName} ({c.memberCount} 檔)
                </option>
              ))}
            </select>
            <div className="flex items-center gap-1 p-0.5 bg-[#090D16] border border-slate-800 rounded">
              <button
                type="button"
                onClick={() => setBoundarySort('ambiguous')}
                className={`px-2.5 py-1 text-[11px] rounded cursor-pointer ${
                  boundarySort === 'ambiguous' ? 'bg-amber-500 text-slate-950 font-medium' : 'text-slate-400'
                }`}
              >
                最接近邊界優先
              </button>
              <button
                type="button"
                onClick={() => setBoundarySort('core')}
                className={`px-2.5 py-1 text-[11px] rounded cursor-pointer ${
                  boundarySort === 'core' ? 'bg-sky-500 text-slate-950 font-medium' : 'text-slate-400'
                }`}
              >
                核心典型股優先
              </button>
            </div>
          </div>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12">
          <div className="lg:col-span-8 overflow-y-auto max-h-[380px] border-b lg:border-b-0 lg:border-r border-slate-800/80">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#0D131F] border-b border-slate-800 text-[11px] text-slate-400">
                <tr>
                  <th className="py-2.5 px-4">代號 / 股名</th>
                  <th className="py-2.5 px-3">指派群組</th>
                  <th className="py-2.5 px-3">次近替代群</th>
                  <th className="py-2.5 px-3 text-right">距離 d₁ / d₂</th>
                  <th className="py-2.5 px-3 text-right">邊界餘裕 Δ</th>
                  <th className="py-2.5 px-4 text-right">Silhouette</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                {filteredBoundaryRows.slice(0, 120).map((row) => (
                  <tr
                    key={row.code}
                    onClick={() => setSelectedBoundaryStock(row)}
                    className={`cursor-pointer transition-colors ${
                      selectedBoundaryStock?.code === row.code ? 'bg-[#161F30]' : 'hover:bg-[#161F30]/60'
                    }`}
                  >
                    <td className="py-2 px-4 whitespace-nowrap">
                      <span className="text-slate-100 font-semibold mr-1.5">{row.code}</span>
                      <span className="font-sans text-slate-300">{row.name}</span>
                    </td>
                    <td className="py-2 px-3 font-sans text-sky-400 whitespace-nowrap">{row.assignedModelName}</td>
                    <td className="py-2 px-3 font-sans text-slate-400 whitespace-nowrap">{row.nearestAltModelName}</td>
                    <td className="py-2 px-3 text-right text-slate-300">
                      {row.distAssigned.toFixed(2)} / {row.distNearestAlt.toFixed(2)}
                    </td>
                    <td className={`py-2 px-3 text-right font-semibold ${row.margin < 0.25 ? 'text-amber-400' : row.margin >= 0.8 ? 'text-emerald-400' : 'text-slate-200'}`}>
                      +{row.margin.toFixed(3)}
                    </td>
                    <td className={`py-2 px-4 text-right ${row.silhouette < 0 ? 'text-rose-400' : 'text-slate-200'}`}>
                      {row.silhouette.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="lg:col-span-4 p-5 bg-[#0D131F] space-y-4">
            {selectedBoundaryStock ? (
              <>
                <div className="border-b border-slate-800 pb-3">
                  <div className="text-xs text-slate-400">
                    {selectedBoundaryStock.market} · {selectedBoundaryStock.sector}
                  </div>
                  <div className="text-base font-semibold text-slate-50 mt-0.5">
                    {selectedBoundaryStock.code} {selectedBoundaryStock.name}
                  </div>
                  <div className="text-xs font-mono-tabular text-sky-400 mt-1">
                    指派 {selectedBoundaryStock.assignedModelName} (d₁={selectedBoundaryStock.distAssigned.toFixed(3)}) vs. 次近 {selectedBoundaryStock.nearestAltModelName} (d₂={selectedBoundaryStock.distNearestAlt.toFixed(3)})
                  </div>
                </div>
                <dl className="divide-y divide-slate-800/70 text-xs">
                  {CLUSTER_FEATURE_META.map((feat) => {
                    const val = selectedBoundaryStock.features[feat.key];
                    const w = cfg.featureWeights[feat.key] ?? 1;
                    return (
                      <div key={feat.key} className="py-1.5 flex items-center justify-between">
                        <dt className="text-slate-400">
                          {feat.label}{' '}
                          <span className="text-[10px] font-mono-tabular text-slate-500">({w.toFixed(1)}×)</span>
                        </dt>
                        <dd className="font-mono-tabular text-slate-100">
                          {feat.key === 'trendR2' ? val.toFixed(3) : val.toFixed(2)}
                          {feat.unit}
                        </dd>
                      </div>
                    );
                  })}
                </dl>
              </>
            ) : (
              <div className="text-xs text-slate-400">點選左側個股檢視邊界距離分析。</div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};

/* ============================================================================
 * 03. Read-Only Market Spectrum Explorer
 * ========================================================================== */
export const ReadOnlySpectrumExplorer: React.FC<{
  universe: MarketUniverseResponse;
  experiment: RealExperimentResult;
  selectedClusterId: number | 'all';
  onSelectClusterId: (id: number | 'all') => void;
  availableSeriesCodes: string[];
}> = ({ universe, experiment, selectedClusterId, onSelectClusterId, availableSeriesCodes }) => {
  const [spectrumMode, setSpectrumMode] = useState<'train_5y' | 'snapshot_1d'>('train_5y');
  const [marketFilter, setMarketFilter] = useState<'ALL' | MarketType>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [axisMode, setAxisMode] = useState<'pca' | 'risk_return'>('pca');
  const [selected5YStock, setSelected5YStock] = useState<StockVerificationRow | null>(
    experiment.stockResults.find((s) => s.code === '2330') ?? experiment.stockResults[0] ?? null
  );
  const [hovered5YStock, setHovered5YStock] = useState<{
    stock: StockVerificationRow;
    x: number;
    y: number;
  } | null>(null);
  const [selectedSnapshotStock, setSelectedSnapshotStock] = useState<StockClusterPoint | null>(
    universe.stocks.find((s) => s.code === '2330') ?? universe.stocks[0] ?? null
  );
  const [hoveredSnapshotStock, setHoveredSnapshotStock] = useState<{
    stock: StockClusterPoint;
    x: number;
    y: number;
  } | null>(null);
  const [seriesDetail, setSeriesDetail] = useState<StockTimeSeriesDetail | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const seriesCacheRef = useRef<Map<string, StockTimeSeriesDetail>>(new Map());
  const availableSet = useMemo(() => new Set(availableSeriesCodes), [availableSeriesCodes]);

  const activeArchMeta = RL_ARCHITECTURES[experiment.config.rlArchitecture];

  const filtered5YStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return experiment.stockResults.filter((s) => {
      if (marketFilter !== 'ALL' && s.market !== marketFilter) return false;
      if (selectedClusterId !== 'all' && s.clusterId !== selectedClusterId) return false;
      if (q && !s.code.toLowerCase().includes(q) && !s.name.toLowerCase().includes(q) && !s.sector.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [experiment.stockResults, marketFilter, selectedClusterId, searchQuery]);

  const filteredSnapshotStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return universe.stocks.filter((s) => {
      if (marketFilter !== 'ALL' && s.market !== marketFilter) return false;
      if (selectedClusterId !== 'all' && s.clusterId !== selectedClusterId) return false;
      if (q && !s.code.toLowerCase().includes(q) && !s.name.toLowerCase().includes(q) && !s.sector.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [universe.stocks, marketFilter, selectedClusterId, searchQuery]);

  const activeCode = spectrumMode === 'train_5y' ? selected5YStock?.code : selectedSnapshotStock?.code;

  useEffect(() => {
    if (!activeCode) return;
    const cached = seriesCacheRef.current.get(activeCode);
    if (cached) {
      setSeriesDetail(cached);
      setSeriesError(null);
      setSeriesLoading(false);
      return;
    }
    if (!availableSet.has(activeCode)) {
      setSeriesDetail(null);
      setSeriesError(`代號 ${activeCode} 未包含於本次靜態匯出的五年期個股序列快照中。`);
      setSeriesLoading(false);
      return;
    }
    let cancelled = false;
    setSeriesLoading(true);
    setSeriesError(null);
    fetch(`./data/series/${encodeURIComponent(activeCode)}.json`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`無法讀取 ${activeCode} 靜態序列檔案`);
        return (await res.json()) as StockTimeSeriesDetail;
      })
      .then((d) => {
        if (!cancelled) {
          seriesCacheRef.current.set(activeCode, d);
          setSeriesDetail(d);
          setSeriesLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSeriesError(err instanceof Error ? err.message : '載入失敗');
          setSeriesLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeCode, availableSet]);

  const bounds = useMemo(() => {
    if (spectrumMode === 'train_5y') {
      if (axisMode === 'pca') {
        return {
          minX: -3.6,
          maxX: 3.9,
          minY: -3.3,
          maxY: 3.3,
          labelX: '訓練集行為 PCA 主成分 1（波動與回撤風險軸）',
          labelY: 'PCA 2（動能成長軸）',
        };
      }
      const vols = filtered5YStocks.map((s) => s.trainAnnualVolPct);
      const moms = filtered5YStocks.map((s) => s.trainMom60dPct);
      const minVol = vols.length ? Math.max(4, Math.floor(Math.min(...vols) - 4)) : 10;
      const maxVol = vols.length ? Math.ceil(Math.max(...vols) + 4) : 70;
      const minMom = moms.length ? Math.floor(Math.min(...moms) - 4) : -15;
      const maxMom = moms.length ? Math.ceil(Math.max(...moms) + 4) : 35;
      return {
        minX: minVol,
        maxX: Math.max(minVol + 10, maxVol),
        minY: minMom,
        maxY: Math.max(minMom + 10, maxMom),
        labelX: '訓練集年化波動率 (%)',
        labelY: '訓練集平均動能 (%)',
      };
    }
    if (axisMode === 'pca') {
      return {
        minX: -3.2,
        maxX: 3.6,
        minY: -2.8,
        maxY: 2.6,
        labelX: 'PCA 主成分 1（波動與動能因子）',
        labelY: 'PCA 主成分 2（成長與流動性結構）',
      };
    }
    return {
      minX: 6,
      maxX: 62,
      minY: -15,
      maxY: 36,
      labelX: '年化股價波動率 (%)',
      labelY: '60日動能報酬 (%)',
    };
  }, [spectrumMode, axisMode, filtered5YStocks]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const width = container.clientWidth || 720;
    const height = 380;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const pad = { left: 48, right: 20, top: 20, bottom: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const toX = (val: number) =>
      pad.left + ((val - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
    const toY = (val: number) =>
      height - pad.bottom - ((val - bounds.minY) / (bounds.maxY - bounds.minY)) * plotH;

    ctx.fillStyle = '#0D131F';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';

    for (let i = 0; i <= 4; i++) {
      const vx = bounds.minX + ((bounds.maxX - bounds.minX) * i) / 4;
      const x = toX(vx);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, height - pad.bottom);
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.fillText(axisMode === 'pca' ? vx.toFixed(1) : `${vx.toFixed(0)}%`, x, height - pad.bottom + 14);

      const vy = bounds.minY + ((bounds.maxY - bounds.minY) * i) / 4;
      const y = toY(vy);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(axisMode === 'pca' ? vy.toFixed(1) : `${vy.toFixed(0)}%`, pad.left - 6, y + 3);
    }

    ctx.fillStyle = '#94A3B8';
    ctx.font = '11px "Plus Jakarta Sans", "Noto Sans TC", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(bounds.labelX, pad.left + plotW / 2, height - 6);

    if (spectrumMode === 'train_5y') {
      filtered5YStocks.forEach((stock) => {
        const vx = axisMode === 'pca' ? stock.pcaX : stock.trainAnnualVolPct;
        const vy = axisMode === 'pca' ? stock.pcaY : stock.trainMom60dPct;
        const x = toX(vx);
        const y = toY(vy);
        if (x < pad.left || x > width - pad.right || y < pad.top || y > height - pad.bottom) return;
        const color = experiment.clusters[stock.clusterId]?.color ?? '#94A3B8';
        const isSelected = selected5YStock?.code === stock.code;
        const isHovered = hovered5YStock?.stock.code === stock.code;
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 6.5 : isHovered ? 5.5 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isSelected || isHovered ? 1 : 0.85;
        ctx.fill();
        if (isSelected || isHovered) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#F8FAFC';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;
      experiment.clusters.forEach((c) => {
        if (c.memberCount === 0) return;
        if (selectedClusterId !== 'all' && selectedClusterId !== c.clusterId) return;
        const cx = toX(axisMode === 'pca' ? c.centroid.pcaX : c.centroid.annualVolPct);
        const cy = toY(axisMode === 'pca' ? c.centroid.pcaY : c.centroid.momentum60dPct);
        ctx.fillStyle = 'rgba(9, 13, 22, 0.88)';
        ctx.fillRect(cx - 26, cy - 10, 52, 18);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 1;
        ctx.strokeRect(cx - 26, cy - 10, 52, 18);
        ctx.fillStyle = '#F8FAFC';
        ctx.font = '600 10px "JetBrains Mono", "Noto Sans TC", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(c.modelName, cx, cy + 3);
      });
    } else {
      filteredSnapshotStocks.forEach((stock) => {
        const vx = axisMode === 'pca' ? stock.pcaX : stock.annualVolPct;
        const vy = axisMode === 'pca' ? stock.pcaY : stock.momentum60dPct;
        const x = toX(vx);
        const y = toY(vy);
        if (x < pad.left || x > width - pad.right || y < pad.top || y > height - pad.bottom) return;
        const color = CLUSTER_PROFILES[stock.clusterId]?.color ?? '#94A3B8';
        const isSelected = selectedSnapshotStock?.code === stock.code;
        const isHovered = hoveredSnapshotStock?.stock.code === stock.code;
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 6 : isHovered ? 5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isSelected || isHovered ? 1 : 0.72;
        ctx.fill();
        if (isSelected || isHovered) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#F8FAFC';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;
    }
  }, [
    spectrumMode,
    experiment,
    filtered5YStocks,
    filteredSnapshotStocks,
    axisMode,
    bounds,
    selectedClusterId,
    selected5YStock,
    hovered5YStock,
    selectedSnapshotStock,
    hoveredSnapshotStock,
  ]);

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const width = rect.width;
    const height = 380;
    const pad = { left: 48, right: 20, top: 20, bottom: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const toX = (val: number) =>
      pad.left + ((val - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
    const toY = (val: number) =>
      height - pad.bottom - ((val - bounds.minY) / (bounds.maxY - bounds.minY)) * plotH;

    let bestDist = 196;
    if (spectrumMode === 'train_5y') {
      let closest: StockVerificationRow | null = null;
      for (const s of filtered5YStocks) {
        const sx = toX(axisMode === 'pca' ? s.pcaX : s.trainAnnualVolPct);
        const sy = toY(axisMode === 'pca' ? s.pcaY : s.trainMom60dPct);
        const dist = (sx - mx) ** 2 + (sy - my) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          closest = s;
        }
      }
      setHovered5YStock(closest ? { stock: closest, x: mx, y: my } : null);
      setHoveredSnapshotStock(null);
    } else {
      let closest: StockClusterPoint | null = null;
      for (const s of filteredSnapshotStocks) {
        const sx = toX(axisMode === 'pca' ? s.pcaX : s.annualVolPct);
        const sy = toY(axisMode === 'pca' ? s.pcaY : s.momentum60dPct);
        const dist = (sx - mx) ** 2 + (sy - my) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          closest = s;
        }
      }
      setHoveredSnapshotStock(closest ? { stock: closest, x: mx, y: my } : null);
      setHovered5YStock(null);
    }
  };

  const series5YSvg = useMemo(() => {
    if (!seriesDetail || seriesDetail.processedRows.length === 0) return null;
    const rows = seriesDetail.processedRows;
    const step = Math.max(1, Math.floor(rows.length / 240));
    const sampled = rows.filter((_r, idx) => idx % step === 0 || idx === rows.length - 1);
    const prices = sampled.map((r) => r.close);
    const minP = Math.min(...prices) * 0.96;
    const maxP = Math.max(...prices) * 1.04;
    const span = Math.max(0.01, maxP - minP);
    const W = 540;
    const H = 210;
    const pad = { l: 46, r: 16, t: 18, b: 28 };
    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, sampled.length - 1)) * (W - pad.l - pad.r);
    const yAt = (price: number) => H - pad.b - ((price - minP) / span) * (H - pad.t - pad.b);
    const testStartIdx = sampled.findIndex((r) => r.split === 'TEST');
    const reserveStartIdx = sampled.findIndex((r) => r.split === 'RESERVE');
    const buildSplitPath = (targetSplit: SplitSegment) => {
      const pts: string[] = [];
      sampled.forEach((r, idx) => {
        if (r.split === targetSplit) {
          pts.push(`${pts.length === 0 ? 'M' : 'L'} ${xAt(idx).toFixed(1)} ${yAt(r.close).toFixed(1)}`);
        }
      });
      return pts.join(' ');
    };
    const yTicks = [0, 0.33, 0.66, 1].map((t) => ({ val: minP + span * t, y: yAt(minP + span * t) }));
    return {
      W,
      H,
      pad,
      trainPath: buildSplitPath('TRAIN'),
      testPath: buildSplitPath('TEST'),
      reservePath: buildSplitPath('RESERVE'),
      testSplitX: testStartIdx >= 0 ? xAt(testStartIdx) : null,
      reserveSplitX: reserveStartIdx >= 0 ? xAt(reserveStartIdx) : null,
      yTicks,
      startDate: rows[0].date,
      endDate: rows[rows.length - 1].date,
      latestRow: rows[rows.length - 1],
    };
  }, [seriesDetail]);

  const clusterButtons =
    spectrumMode === 'train_5y'
      ? experiment.clusters.map((c) => ({ id: c.clusterId, shortLabel: c.modelName, color: c.color }))
      : CLUSTER_PROFILES.map((c) => ({ id: c.id, shortLabel: c.shortLabel, color: c.color }));

  const canvasWidth = containerRef.current?.clientWidth || 720;

  return (
    <div className="space-y-6">
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-3">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setSpectrumMode('train_5y')}
                className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${
                  spectrumMode === 'train_5y' ? 'bg-sky-500 text-slate-950' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                五年期訓練集分群（1～{experiment.config.clustering.k} 群）
              </button>
              <button
                type="button"
                onClick={() => {
                  if (typeof selectedClusterId === 'number' && selectedClusterId >= 6) {
                    onSelectClusterId('all');
                  }
                  setSpectrumMode('snapshot_1d');
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${
                  spectrumMode === 'snapshot_1d' ? 'bg-sky-500 text-slate-950' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                全市場快照（{universe.meta.totalCount.toLocaleString()} 檔）
              </button>
            </div>
            <span className="text-[11px] text-slate-400 font-mono-tabular">
              統一架構：{activeArchMeta.shortName}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative flex-1 sm:w-56">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="搜尋代號、股名或產業..."
                className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
              />
            </div>
            <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setAxisMode('pca')}
                className={`px-2.5 py-1 text-xs rounded cursor-pointer ${axisMode === 'pca' ? 'bg-slate-700 text-slate-50' : 'text-slate-400'}`}
              >
                PCA 空間
              </button>
              <button
                type="button"
                onClick={() => setAxisMode('risk_return')}
                className={`px-2.5 py-1 text-xs rounded cursor-pointer ${axisMode === 'risk_return' ? 'bg-slate-700 text-slate-50' : 'text-slate-400'}`}
              >
                波動 × 動能
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            {(['ALL', 'TWSE', 'TPEx'] as const).map((mkt) => (
              <button
                key={mkt}
                type="button"
                onClick={() => setMarketFilter(mkt)}
                className={`px-2.5 py-1 text-xs font-medium rounded cursor-pointer ${
                  marketFilter === mkt ? 'bg-slate-700 text-slate-50' : 'text-slate-400'
                }`}
              >
                {mkt === 'ALL' ? '全部上市櫃' : mkt}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            <button
              type="button"
              onClick={() => onSelectClusterId('all')}
              className={`px-2.5 py-1 text-xs font-medium rounded cursor-pointer ${
                selectedClusterId === 'all' ? 'bg-slate-700 text-slate-50' : 'text-slate-400'
              }`}
            >
              全群組
            </button>
            {clusterButtons.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onSelectClusterId(c.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded inline-flex items-center gap-1.5 cursor-pointer ${
                  selectedClusterId === c.id ? 'bg-[#161F30] text-slate-50 border border-slate-600' : 'text-slate-400'
                }`}
              >
                <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: c.color }} />
                {c.shortLabel}
              </button>
            ))}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <section className="xl:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-slate-100">
              {spectrumMode === 'train_5y'
                ? `五年期訓練集行為分群光譜（${filtered5YStocks.length} 檔合格）`
                : `全市場橫斷面分群散佈圖（${filteredSnapshotStocks.length.toLocaleString()} 檔）`}
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">點擊任一個股即可於右側檢視五年期三段式路徑與指標</p>
          </div>
          <div ref={containerRef} className="relative w-full rounded-md overflow-hidden border border-slate-800">
            <canvas
              ref={canvasRef}
              onMouseMove={handleCanvasMouseMove}
              onMouseLeave={() => {
                setHovered5YStock(null);
                setHoveredSnapshotStock(null);
              }}
              onClick={() => {
                if (spectrumMode === 'train_5y' && hovered5YStock) setSelected5YStock(hovered5YStock.stock);
                else if (spectrumMode === 'snapshot_1d' && hoveredSnapshotStock) setSelectedSnapshotStock(hoveredSnapshotStock.stock);
              }}
              className="block w-full cursor-crosshair"
            />
            {spectrumMode === 'train_5y' && hovered5YStock && (
              <div
                className="pointer-events-none absolute z-10 bg-[#090D16]/95 border border-slate-700 rounded-md px-3 py-2 text-xs shadow-lg"
                style={{
                  left: Math.min(canvasWidth - 205, Math.max(10, hovered5YStock.x + 12)),
                  top: Math.max(10, hovered5YStock.y - 72),
                }}
              >
                <div className="font-medium text-slate-100">
                  {hovered5YStock.stock.code} {hovered5YStock.stock.name} ·{' '}
                  <span className="text-sky-400">{hovered5YStock.stock.modelName}</span>
                </div>
                <div className="text-[11px] font-mono-tabular text-slate-300 mt-1">
                  波動 {hovered5YStock.stock.trainAnnualVolPct.toFixed(1)}% · 動能 {hovered5YStock.stock.trainMom60dPct.toFixed(1)}%
                </div>
              </div>
            )}
            {spectrumMode === 'snapshot_1d' && hoveredSnapshotStock && (
              <div
                className="pointer-events-none absolute z-10 bg-[#090D16]/95 border border-slate-700 rounded-md px-3 py-2 text-xs shadow-lg"
                style={{
                  left: Math.min(canvasWidth - 185, Math.max(10, hoveredSnapshotStock.x + 12)),
                  top: Math.max(10, hoveredSnapshotStock.y - 68),
                }}
              >
                <div className="font-medium text-slate-100">
                  {hoveredSnapshotStock.stock.code} {hoveredSnapshotStock.stock.name}
                </div>
                <div className="text-[11px] font-mono-tabular text-slate-300 mt-1">
                  收盤 {hoveredSnapshotStock.stock.price.toFixed(2)} ({hoveredSnapshotStock.stock.changePct >= 0 ? '+' : ''}
                  {hoveredSnapshotStock.stock.changePct.toFixed(2)}%)
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="xl:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          {selected5YStock && (
            <div className="flex items-start justify-between gap-4 pb-3 border-b border-slate-800/80">
              <div>
                <div className="text-xs text-slate-400">
                  {(spectrumMode === 'train_5y' ? selected5YStock.market : selectedSnapshotStock?.market) ?? 'TWSE'} ·{' '}
                  {(spectrumMode === 'train_5y' ? selected5YStock.sector : selectedSnapshotStock?.sector) ?? ''}
                </div>
                <h3 className="text-lg font-semibold text-slate-50 mt-0.5">
                  {spectrumMode === 'train_5y'
                    ? `${selected5YStock.code} ${selected5YStock.name}`
                    : `${selectedSnapshotStock?.code ?? ''} ${selectedSnapshotStock?.name ?? ''}`}
                </h3>
              </div>
              {spectrumMode === 'train_5y' && (
                <div className="text-right font-mono-tabular">
                  <div className="text-xs text-slate-400">測試超額 Δ vs. 未分群對照</div>
                  <div className={`text-lg font-semibold ${selected5YStock.outperformanceTestPct >= 0 ? 'text-sky-400' : 'text-amber-400'}`}>
                    {selected5YStock.outperformanceTestPct >= 0 ? '+' : ''}
                    {selected5YStock.outperformanceTestPct.toFixed(2)}%
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="space-y-2">
            <div className="text-xs text-slate-300 font-medium inline-flex items-center gap-1.5">
              <Crosshair className="w-3.5 h-3.5 text-sky-400" />
              五年真實收盤路徑（訓練 / 測試 / 保留區間）
            </div>
            {seriesLoading ? (
              <div className="h-[205px] rounded-md bg-[#0D131F] border border-slate-800 flex items-center justify-center text-xs text-slate-400 gap-2">
                <RefreshCw className="w-4 h-4 animate-spin text-sky-400" /> 讀取靜態日線序列中...
              </div>
            ) : seriesError ? (
              <div className="h-[205px] rounded-md bg-[#0D131F] border border-slate-800 flex items-center justify-center text-xs text-slate-400 px-4 text-center">
                {seriesError}
              </div>
            ) : series5YSvg ? (
              <div className="bg-[#0D131F] border border-slate-800 rounded-md p-2">
                <svg viewBox={`0 0 ${series5YSvg.W} ${series5YSvg.H}`} className="w-full h-[196px]">
                  {series5YSvg.yTicks.map((t, i) => (
                    <g key={i}>
                      <line x1={series5YSvg.pad.l} y1={t.y} x2={series5YSvg.W - series5YSvg.pad.r} y2={t.y} stroke="rgba(148,163,184,0.1)" />
                      <text x={series5YSvg.pad.l - 6} y={t.y + 3} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                        {t.val.toFixed(1)}
                      </text>
                    </g>
                  ))}
                  {series5YSvg.testSplitX !== null && (
                    <line x1={series5YSvg.testSplitX} y1={series5YSvg.pad.t} x2={series5YSvg.testSplitX} y2={series5YSvg.H - series5YSvg.pad.b} stroke="rgba(245, 158, 11, 0.45)" strokeDasharray="3 3" />
                  )}
                  {series5YSvg.reserveSplitX !== null && (
                    <line x1={series5YSvg.reserveSplitX} y1={series5YSvg.pad.t} x2={series5YSvg.reserveSplitX} y2={series5YSvg.H - series5YSvg.pad.b} stroke="rgba(167, 139, 250, 0.45)" strokeDasharray="3 3" />
                  )}
                  <path d={series5YSvg.trainPath} fill="none" stroke="#38BDF8" strokeWidth="1.8" />
                  <path d={series5YSvg.testPath} fill="none" stroke="#F59E0B" strokeWidth="1.8" />
                  <path d={series5YSvg.reservePath} fill="none" stroke="#A78BFA" strokeWidth="1.9" />
                  <text x={series5YSvg.pad.l} y={series5YSvg.H - 8} fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    {series5YSvg.startDate}
                  </text>
                  <text x={series5YSvg.W - series5YSvg.pad.r} y={series5YSvg.H - 8} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    {series5YSvg.endDate}
                  </text>
                </svg>
                <div className="flex items-center justify-between text-[11px] text-slate-400 px-2 pt-1 font-mono-tabular">
                  <span className="text-sky-400">藍：TRAIN</span>
                  <span className="text-amber-400">琥珀：TEST</span>
                  <span className="text-violet-400">紫：RESERVE</span>
                </div>
              </div>
            ) : null}
          </div>

          {series5YSvg && (
            <div className="grid grid-cols-2 gap-3 text-xs font-mono-tabular bg-[#0D131F] border border-slate-800 rounded-md p-3">
              <div>
                <span className="text-slate-500 block text-[11px]">最新收盤 / 日報酬</span>
                <span className="text-slate-100">
                  {series5YSvg.latestRow.close.toFixed(2)} ({series5YSvg.latestRow.ret1dPct >= 0 ? '+' : ''}
                  {series5YSvg.latestRow.ret1dPct.toFixed(2)}%)
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[11px]">RSI14 / 20D 波動</span>
                <span className="text-slate-100">
                  {series5YSvg.latestRow.rsi14.toFixed(1)} / {series5YSvg.latestRow.vol20dPct.toFixed(1)}%
                </span>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

/* ============================================================================
 * 04. Read-Only RL Convergence, Constituents & Per-Enterprise Training Inspector
 * ========================================================================== */
export const ReadOnlyRLConvergence: React.FC<{
  experiment: RealExperimentResult;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  availableTrainingCodes?: string[];
}> = ({ experiment, selectedClusterId, onSelectClusterId, availableTrainingCodes = [] }) => {
  const [showExcludedList, setShowExcludedList] = useState(false);
  const [stockSearch, setStockSearch] = useState('');
  const [stockClusterFilter, setStockClusterFilter] = useState<number | 'all'>('all');
  const [stockSortBy, setStockSortBy] = useState<
    'reward_delta' | 'final_reward' | 'test_outperf' | 'code'
  >('reward_delta');
  const availableTrainingSet = useMemo(
    () => new Set(availableTrainingCodes),
    [availableTrainingCodes]
  );
  const [selectedStockCode, setSelectedStockCode] = useState<string>(
    availableTrainingCodes.includes('2330')
      ? '2330'
      : (availableTrainingCodes[0] ?? experiment.stockResults[0]?.code ?? '2330')
  );
  const [stockProfile, setStockProfile] = useState<StockTrainingProfileResponse | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [weightActionTab, setWeightActionTab] = useState<0 | 1 | 2>(2);
  const profileCacheRef = useRef<Map<string, StockTrainingProfileResponse>>(new Map());

  const cfg = experiment.config;
  const archMeta = RL_ARCHITECTURES[cfg.rlArchitecture];
  const activeCluster =
    experiment.clusters.find((c) => c.clusterId === selectedClusterId) ?? experiment.clusters[0];

  const clusterColorMap = useMemo(() => {
    const m = new Map<number, string>();
    for (const c of experiment.clusters) {
      m.set(c.clusterId, c.color);
    }
    return m;
  }, [experiment.clusters]);

  const convergenceSvg = useMemo(() => {
    const traces = experiment.passTraces ?? [];
    if (traces.length === 0) return null;
    const W = 680;
    const H = 240;
    const pad = { l: 50, r: 20, t: 20, b: 28 };
    const clusterVals = traces.map((t) => t.clusterAvgRewards[selectedClusterId] ?? 0);
    const gammaVals = traces.map((t) => t.gammaAvgReward);
    const allVals = [...clusterVals, ...gammaVals];
    const minY = Math.min(-0.1, Math.min(...allVals) - 0.05);
    const maxY = Math.max(0.15, Math.max(...allVals) + 0.05);
    const spanY = Math.max(0.05, maxY - minY);
    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, traces.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);
    const cPath = clusterVals
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');
    const gPath = gammaVals
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');
    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => ({
      val: minY + spanY * t,
      y: yAt(minY + spanY * t),
    }));
    return { W, H, pad, cPath, gPath, yTicks, xAt, zeroY: yAt(0), traces };
  }, [experiment.passTraces, selectedClusterId]);

  const lossSvg = useMemo(() => {
    const traces = experiment.passTraces ?? [];
    if (traces.length === 0) return null;
    const W = 680;
    const H = 125;
    const pad = { l: 50, r: 20, t: 14, b: 22 };
    const vals = traces.flatMap((t) => [t.clusterAvgTdLoss, t.gammaTdLoss]);
    const maxL = Math.max(0.2, Math.max(...vals) * 1.1);
    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, traces.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - (v / maxL) * (H - pad.t - pad.b);
    const cLossPath = traces
      .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(t.clusterAvgTdLoss).toFixed(1)}`)
      .join(' ');
    const gLossPath = traces
      .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(t.gammaTdLoss).toFixed(1)}`)
      .join(' ');
    return { W, H, pad, cLossPath, gLossPath, maxL };
  }, [experiment.passTraces]);

  const filteredStockRows = useMemo(() => {
    const all = experiment.stockResults ?? [];
    const q = stockSearch.trim().toLowerCase();
    const list = all.filter((r) => {
      if (stockClusterFilter !== 'all' && r.clusterId !== stockClusterFilter) return false;
      if (
        q &&
        !r.code.toLowerCase().includes(q) &&
        !r.name.toLowerCase().includes(q) &&
        !r.sector.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
    return [...list].sort((a, b) => {
      if (stockSortBy === 'code') return a.code.localeCompare(b.code);
      if (stockSortBy === 'final_reward') {
        return (b.trainFinalReward ?? -999) - (a.trainFinalReward ?? -999);
      }
      if (stockSortBy === 'test_outperf') {
        return b.outperformanceTestPct - a.outperformanceTestPct;
      }
      return (b.trainRewardDelta ?? -999) - (a.trainRewardDelta ?? -999);
    });
  }, [experiment.stockResults, stockSearch, stockClusterFilter, stockSortBy]);

  useEffect(() => {
    if (!selectedStockCode) return;
    const cached = profileCacheRef.current.get(selectedStockCode);
    if (cached) {
      setStockProfile(cached);
      setProfileError(null);
      setProfileLoading(false);
      return;
    }
    if (!availableTrainingSet.has(selectedStockCode)) {
      setStockProfile(null);
      setProfileError(
        availableTrainingCodes.length === 0
          ? '本次靜態快照尚未匯出逐輪個股訓練詳情檔案；請先於列表查看所有企業 Pass 1 / 最終獎勵與報酬指標。'
          : `代號 ${selectedStockCode} 未包含於本次靜態匯出的個股逐輪訓練明細（已匯出重點代表股 ${availableTrainingCodes.length} 檔），其摘要數據仍可於上方列表查閱。`
      );
      setProfileLoading(false);
      return;
    }
    let cancelled = false;
    setProfileLoading(true);
    setProfileError(null);
    fetch(`./data/training/${encodeURIComponent(selectedStockCode)}.json`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`無法載入 ${selectedStockCode} 個股訓練明細`);
        return (await res.json()) as StockTrainingProfileResponse;
      })
      .then((d) => {
        if (!cancelled) {
          profileCacheRef.current.set(selectedStockCode, d);
          setStockProfile(d);
          setProfileLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setProfileError(err instanceof Error ? err.message : '載入失敗');
          setProfileLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedStockCode, availableTrainingSet, availableTrainingCodes.length]);

  const stockRewardSvg = useMemo(() => {
    const series = stockProfile?.passSeries ?? [];
    if (series.length === 0) return null;
    const W = 540;
    const H = 180;
    const pad = { l: 46, r: 16, t: 16, b: 24 };
    const vals = series.flatMap((p) => [p.clusterAvgReward, p.gammaAvgReward]);
    const minY = Math.min(-0.1, Math.min(...vals) - 0.04);
    const maxY = Math.max(0.15, Math.max(...vals) + 0.04);
    const spanY = Math.max(0.05, maxY - minY);
    const xAt = (i: number) => pad.l + (i / Math.max(1, series.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);
    return {
      W,
      H,
      pad,
      series,
      minY,
      maxY,
      zeroY: yAt(0),
      xAt,
      cPath: series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterAvgReward).toFixed(1)}`).join(' '),
      gPath: series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.gammaAvgReward).toFixed(1)}`).join(' '),
    };
  }, [stockProfile]);

  const stockQSvg = useMemo(() => {
    const series = stockProfile?.passSeries ?? [];
    if (series.length === 0) return null;
    const W = 540;
    const H = 180;
    const pad = { l: 46, r: 16, t: 16, b: 24 };
    const vals = series.flatMap((p) => [p.clusterQDef, p.clusterQCash, p.clusterQLong]);
    const minY = Math.min(-0.08, Math.min(...vals) - 0.03);
    const maxY = Math.max(0.12, Math.max(...vals) + 0.03);
    const spanY = Math.max(0.05, maxY - minY);
    const xAt = (i: number) => pad.l + (i / Math.max(1, series.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);
    return {
      W,
      H,
      pad,
      series,
      minY,
      maxY,
      zeroY: yAt(0),
      xAt,
      defPath: series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQDef).toFixed(1)}`).join(' '),
      cashPath: series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQCash).toFixed(1)}`).join(' '),
      longPath: series.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQLong).toFixed(1)}`).join(' '),
    };
  }, [stockProfile]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <section className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          <div className="border-b border-slate-800/80 pb-3">
            <h2 className="text-sm font-semibold text-slate-100">
              04. 統一強化學習架構與無洩漏切分（唯讀）
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              群組 1～{cfg.clustering.k} 模型與未分群之對照模型皆鎖定同一架構與超參數
            </p>
          </div>

          <div className="p-3.5 bg-[#0D131F] border border-slate-800 rounded-md space-y-1.5">
            <div className="text-xs font-semibold text-sky-400">{archMeta.fullName}</div>
            <div className="text-[11px] text-slate-400">{archMeta.updateRuleSummary}</div>
          </div>

          <div className="space-y-2 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-200 font-medium">時序切分比例</span>
              <span className="font-mono-tabular text-sky-400">
                {cfg.trainPct}% / {cfg.testPct}% / {cfg.reservePct}%
              </span>
            </div>
            <div className="w-full h-2.5 rounded overflow-hidden flex border border-slate-800 bg-[#090D16]">
              <div className="bg-sky-500 h-full" style={{ width: `${cfg.trainPct}%` }} />
              <div className="bg-amber-500 h-full" style={{ width: `${cfg.testPct}%` }} />
              <div className="bg-violet-500 h-full" style={{ width: `${cfg.reservePct}%` }} />
            </div>
          </div>

          <dl className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
            <div className="py-2 flex justify-between">
              <dt className="font-sans text-slate-400">排除新股門檻</dt>
              <dd className="text-slate-200">{cfg.minTradingDays} 交易日</dd>
            </div>
            <div className="py-2 flex justify-between">
              <dt className="font-sans text-slate-400">遍歷輪數 (Passes)</dt>
              <dd className="text-slate-200">{cfg.passes} 輪</dd>
            </div>
            <div className="py-2 flex justify-between">
              <dt className="font-sans text-slate-400">學習率 α / 折扣 γ</dt>
              <dd className="text-slate-200">
                {cfg.learningRate} / {cfg.gamma}
              </dd>
            </div>
            <div className="py-2 flex justify-between">
              <dt className="font-sans text-slate-400">交易滑價與稅費成本</dt>
              <dd className="text-slate-200">{cfg.txCostBps} bps</dd>
            </div>
          </dl>
        </section>

        <section className="xl:col-span-8 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                逐輪收斂曲線（{archMeta.shortName}）：{activeCluster?.modelName} vs. 未分群之對照模型
              </h3>
              <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
                訓練期 {experiment.splitBoundaries.trainStart} ~ {experiment.splitBoundaries.trainEnd} · {experiment.eligibleStockCount.toLocaleString()} 檔合格
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {experiment.clusters.map((c) => (
                <button
                  key={c.clusterId}
                  type="button"
                  onClick={() => onSelectClusterId(c.clusterId)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border inline-flex items-center gap-1.5 cursor-pointer ${
                    selectedClusterId === c.clusterId
                      ? 'bg-[#161F30] text-slate-50 border-sky-500'
                      : 'bg-[#090D16] text-slate-400 border-slate-800'
                  }`}
                >
                  <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: c.color }} />
                  {c.modelName}
                </button>
              ))}
            </div>
          </div>

          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
            {convergenceSvg && (
              <svg viewBox={`0 0 ${convergenceSvg.W} ${convergenceSvg.H}`} className="w-full h-[225px]">
                {convergenceSvg.yTicks.map((t, i) => (
                  <g key={i}>
                    <line x1={convergenceSvg.pad.l} y1={t.y} x2={convergenceSvg.W - convergenceSvg.pad.r} y2={t.y} stroke="rgba(148,163,184,0.1)" />
                    <text x={convergenceSvg.pad.l - 6} y={t.y + 3} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                      {t.val.toFixed(3)}
                    </text>
                  </g>
                ))}
                <line x1={convergenceSvg.pad.l} y1={convergenceSvg.zeroY} x2={convergenceSvg.W - convergenceSvg.pad.r} y2={convergenceSvg.zeroY} stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />
                {convergenceSvg.traces.map((tr, i) => (
                  <text key={tr.pass} x={convergenceSvg.xAt(i)} y={convergenceSvg.H - 8} textAnchor="middle" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                    P{tr.pass}
                  </text>
                ))}
                <path d={convergenceSvg.gPath} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
                <path d={convergenceSvg.cPath} fill="none" stroke="#38BDF8" strokeWidth="2.5" />
              </svg>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 bg-[#0D131F] border border-slate-800 rounded-md p-3">
              <div className="text-xs text-slate-300 font-medium mb-1">TD / Advantage 誤差收斂</div>
              {lossSvg && (
                <svg viewBox={`0 0 ${lossSvg.W} ${lossSvg.H}`} className="w-full h-[110px]">
                  <path d={lossSvg.gLossPath} fill="none" stroke="#F59E0B" strokeWidth="1.6" strokeDasharray="3 3" />
                  <path d={lossSvg.cLossPath} fill="none" stroke="#A78BFA" strokeWidth="2.1" />
                </svg>
              )}
            </div>
            <div className="lg:col-span-6 bg-[#0D131F] border border-slate-800 rounded-md p-3 flex flex-col justify-between space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  {activeCluster?.modelName} 群內個股（{activeCluster?.memberCount ?? 0} 檔）
                </span>
                <span className="font-mono-tabular text-[11px] text-slate-400">
                  年化波動 {activeCluster?.centroid.annualVolPct.toFixed(1)}%
                </span>
              </div>
              <p className="text-[11px] text-slate-400 font-mono-tabular leading-relaxed">
                {activeCluster?.memberCodes.slice(0, 18).join(' · ')}
                {(activeCluster?.memberCount ?? 0) > 18 ? ` ...等 ${(activeCluster?.memberCount ?? 0) - 18} 檔` : ''}
              </p>
              <div className="pt-2 border-t border-slate-800/70 flex items-center justify-between text-[11px]">
                <span className="text-slate-400">排除新創／日數不足企業：{experiment.excludedStockCount} 檔</span>
                {experiment.excludedStockCount > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowExcludedList((v) => !v)}
                    className="text-sky-400 hover:text-sky-300 inline-flex items-center gap-1 cursor-pointer"
                  >
                    {showExcludedList ? '收合名單' : '檢視排除名單'}
                    {showExcludedList ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                  </button>
                )}
              </div>
            </div>
          </div>

          {showExcludedList && experiment.excludedSample.length > 0 && (
            <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 text-xs space-y-2">
              <div className="font-medium text-amber-400">
                交易歷史不足（&lt; {cfg.minTradingDays} 日）排除清單：
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 font-mono-tabular text-[11px]">
                {experiment.excludedSample.slice(0, 12).map((ex) => (
                  <div key={ex.code} className="p-2 bg-[#111827] border border-slate-800 rounded">
                    <span className="text-slate-100 font-semibold">{ex.code}</span>{' '}
                    <span className="font-sans text-slate-300">{ex.name}</span>
                    <div className="text-slate-400 mt-0.5">{ex.barCount} 交易日 · 上市 {ex.listingDate}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Per-Enterprise RL Training Directory + Pre/Post Weights & Q-Value Inspector */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div className="space-y-1">
            <h3 className="text-base font-semibold text-slate-50">
              個別企業強化學習訓練視覺化（全體合格企業搜尋與訓練前後對照）
            </h3>
            <p className="text-xs text-slate-400">
              共 {experiment.stockResults.length.toLocaleString()} 檔合格企業（含 {availableTrainingCodes.length} 檔已匯出逐輪明細）· 點選企業列查看訓練前後策略權重與 Q 值軌跡
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={stockSearch}
                onChange={(e) => setStockSearch(e.target.value)}
                placeholder="搜尋代號、名稱或產業..."
                className="pl-8 pr-3 py-1.5 text-xs bg-[#090D16] text-slate-100 border border-slate-700 rounded-md focus:outline-none focus:border-sky-500 w-52"
              />
            </div>

            <select
              value={stockSortBy}
              onChange={(e) =>
                setStockSortBy(
                  e.target.value as 'reward_delta' | 'final_reward' | 'test_outperf' | 'code'
                )
              }
              aria-label="企業訓練列表排序方式"
              className="px-2.5 py-1.5 text-xs bg-[#090D16] text-slate-200 border border-slate-700 rounded-md focus:outline-none focus:border-sky-500 cursor-pointer"
            >
              <option value="reward_delta">依訓練獎勵改善排序</option>
              <option value="final_reward">依最終輪獎勵排序</option>
              <option value="test_outperf">依測試超額報酬排序</option>
              <option value="code">依證券代號排序</option>
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setStockClusterFilter('all')}
            className={`px-2.5 py-1 text-xs rounded border whitespace-nowrap cursor-pointer ${
              stockClusterFilter === 'all'
                ? 'bg-[#161F30] text-sky-300 border-sky-500 font-medium'
                : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            全部企業 ({experiment.stockResults.length})
          </button>
          {experiment.clusters.map((c) => (
            <button
              key={c.clusterId}
              type="button"
              onClick={() => setStockClusterFilter(c.clusterId)}
              className={`px-2.5 py-1 text-xs rounded border inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                stockClusterFilter === c.clusterId
                  ? 'bg-[#161F30] text-slate-50 border-sky-500 font-medium'
                  : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
              }`}
            >
              <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: c.color }} />
              <span>
                {c.modelName} ({c.memberCount})
              </span>
            </button>
          ))}
        </div>

        <div className="border border-slate-800 rounded-md overflow-hidden">
          <div className="max-h-[300px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-[#0D131F] text-slate-400 sticky top-0 z-10 border-b border-slate-800">
                <tr>
                  <th className="py-2.5 px-4 font-medium">企業代號 / 名稱</th>
                  <th className="py-2.5 px-3 font-medium">產業別</th>
                  <th className="py-2.5 px-3 font-medium">所屬模型</th>
                  <th className="py-2.5 px-3 font-medium text-right">Pass 1 獎勵</th>
                  <th className="py-2.5 px-3 font-medium text-right">最終輪獎勵</th>
                  <th className="py-2.5 px-3 font-medium text-right">獎勵改善 Δ</th>
                  <th className="py-2.5 px-3 font-medium text-right">訓練做多佔比</th>
                  <th className="py-2.5 px-4 font-medium text-right">測試期報酬 (分群/對照)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {filteredStockRows.slice(0, 300).map((row) => {
                  const isSel = row.code === selectedStockCode;
                  const cColor = clusterColorMap.get(row.clusterId) ?? '#38BDF8';
                  const hasTrainStats = typeof row.trainFinalReward === 'number';
                  const delta = row.trainRewardDelta ?? 0;
                  const hasDetail = availableTrainingSet.has(row.code);
                  return (
                    <tr
                      key={row.code}
                      onClick={() => setSelectedStockCode(row.code)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? 'bg-sky-500/15' : 'hover:bg-[#161F30]/65'
                      }`}
                    >
                      <td className="py-2 px-4 whitespace-nowrap">
                        <span className="font-mono-tabular font-semibold text-slate-100">
                          {row.code}
                        </span>{' '}
                        <span className="text-slate-300">{row.name}</span>
                        {hasDetail && (
                          <span className="ml-1.5 text-[10px] text-sky-400 font-mono-tabular">
                            [明細]
                          </span>
                        )}
                      </td>
                      <td className="py-2 px-3 text-slate-400 whitespace-nowrap">{row.sector}</td>
                      <td className="py-2 px-3 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5 text-slate-300">
                          <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: cColor }} />
                          {row.modelName}
                        </span>
                      </td>
                      <td className="py-2 px-3 text-right font-mono-tabular text-slate-400">
                        {hasTrainStats ? (row.trainPass1Reward ?? 0).toFixed(3) : '--'}
                      </td>
                      <td className="py-2 px-3 text-right font-mono-tabular text-slate-200">
                        {hasTrainStats ? (row.trainFinalReward ?? 0).toFixed(3) : '--'}
                      </td>
                      <td
                        className={`py-2 px-3 text-right font-mono-tabular font-medium ${
                          !hasTrainStats
                            ? 'text-slate-500'
                            : delta >= 0
                              ? 'text-emerald-400'
                              : 'text-rose-400'
                        }`}
                      >
                        {hasTrainStats ? `${delta >= 0 ? '+' : ''}${delta.toFixed(3)}` : '--'}
                      </td>
                      <td className="py-2 px-3 text-right font-mono-tabular text-sky-300">
                        {typeof row.trainLongPct === 'number'
                          ? `${row.trainLongPct.toFixed(1)}%`
                          : '--'}
                      </td>
                      <td className="py-2 px-4 text-right font-mono-tabular whitespace-nowrap">
                        <span
                          className={
                            row.testClusterReturnPct >= row.testGammaReturnPct
                              ? 'text-sky-400 font-medium'
                              : 'text-slate-300'
                          }
                        >
                          {row.testClusterReturnPct >= 0 ? '+' : ''}
                          {row.testClusterReturnPct.toFixed(1)}%
                        </span>
                        <span className="text-slate-500"> / </span>
                        <span className="text-amber-400/90">
                          {row.testGammaReturnPct >= 0 ? '+' : ''}
                          {row.testGammaReturnPct.toFixed(1)}%
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {filteredStockRows.length === 0 && (
                  <tr>
                    <td colSpan={8} className="py-8 text-center text-slate-400">
                      沒有符合搜尋條件的企業
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Single-Enterprise RL Training Inspector */}
        <div className="bg-[#0D131F] border border-slate-800 rounded-lg p-5 space-y-5">
          {profileLoading && !stockProfile ? (
            <div className="space-y-4">
              <div className="h-6 w-72 bg-slate-800/70 rounded animate-pulse" />
              <div className="h-44 bg-slate-800/40 rounded animate-pulse" />
            </div>
          ) : profileError ? (
            <div className="p-4 text-xs text-slate-400 text-center">{profileError}</div>
          ) : stockProfile ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
                <div className="space-y-0.5">
                  <div className="text-xs text-sky-400 font-medium">
                    個股訓練深度解析 · {stockProfile.modelName}（{stockProfile.clusterLabel}）
                  </div>
                  <h4 className="text-base font-semibold text-slate-50">
                    {stockProfile.code} {stockProfile.name}
                    <span className="text-xs font-normal text-slate-400 ml-2.5 font-mono-tabular">
                      {stockProfile.market} · {stockProfile.sector} · 訓練區間{' '}
                      {stockProfile.trainDateRange}（{stockProfile.trainSampleDays} 步 ×{' '}
                      {stockProfile.passes} 輪）
                    </span>
                  </h4>
                </div>
                <div className="text-xs text-slate-400 font-mono-tabular">
                  架構：{stockProfile.rlArchName}
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">
                      訓練前後三動作平均 Q 值 / 分數對照
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono-tabular">
                      Pass 1 → Pass {stockProfile.passes}
                    </span>
                  </div>
                  <div className="space-y-2.5 text-xs">
                    {(
                      [
                        { idx: 2, label: '多頭持倉 (+1)', accent: 'bg-sky-500', textCls: 'text-sky-400' },
                        { idx: 1, label: '現金觀望 (0)', accent: 'bg-slate-400', textCls: 'text-slate-300' },
                        { idx: 0, label: '防禦減碼 (-1)', accent: 'bg-rose-400', textCls: 'text-rose-400' },
                      ] as const
                    ).map((act) => {
                      const qBefore = stockProfile.preVsPost.pass1.clusterQ[act.idx];
                      const qAfter = stockProfile.preVsPost.finalPass.clusterQ[act.idx];
                      const gAfter = stockProfile.preVsPost.finalPass.gammaQ[act.idx];
                      const qDelta = qAfter - qBefore;
                      return (
                        <div key={act.idx} className="p-2.5 bg-[#090D16] border border-slate-800/80 rounded space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className={`font-medium ${act.textCls}`}>{act.label}</span>
                            <div className="font-mono-tabular text-[11px] flex items-center gap-2">
                              <span className="text-slate-400">
                                初始 {qBefore.toFixed(3)} → 收斂{' '}
                                <strong className="text-slate-100">{qAfter.toFixed(3)}</strong>
                              </span>
                              <span className={qDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                                ({qDelta >= 0 ? '+' : ''}{qDelta.toFixed(3)})
                              </span>
                              <span className="text-slate-500">·</span>
                              <span className="text-amber-400">對照 {gAfter.toFixed(3)}</span>
                            </div>
                          </div>
                          <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden flex">
                            <div
                              className={`${act.accent} h-full`}
                              style={{ width: `${Math.min(100, Math.max(4, Math.abs(qAfter) * 140))}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">訓練期動作佔比演變與獎勵提升</span>
                    <span className="text-[11px] text-slate-400 font-mono-tabular">
                      分群步獎勵 {stockProfile.preVsPost.pass1.clusterReward.toFixed(3)} →{' '}
                      <strong className="text-sky-400">
                        {stockProfile.preVsPost.finalPass.clusterReward.toFixed(3)}
                      </strong>
                    </span>
                  </div>

                  <div className="space-y-3 pt-1 text-xs">
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400 font-mono-tabular">
                        <span>Pass 1（探索初期 ε=0.32）</span>
                        <span>
                          防禦 {stockProfile.preVsPost.pass1.clusterActionPct[0].toFixed(1)}% · 觀望{' '}
                          {stockProfile.preVsPost.pass1.clusterActionPct[1].toFixed(1)}% · 做多{' '}
                          {stockProfile.preVsPost.pass1.clusterActionPct[2].toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-3 rounded overflow-hidden flex border border-slate-800">
                        <div className="bg-rose-500/80" style={{ width: `${stockProfile.preVsPost.pass1.clusterActionPct[0]}%` }} />
                        <div className="bg-slate-600" style={{ width: `${stockProfile.preVsPost.pass1.clusterActionPct[1]}%` }} />
                        <div className="bg-sky-500" style={{ width: `${stockProfile.preVsPost.pass1.clusterActionPct[2]}%` }} />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-300 font-mono-tabular">
                        <span>Pass {stockProfile.passes}（收斂期 ε=0.03）</span>
                        <span>
                          防禦 {stockProfile.preVsPost.finalPass.clusterActionPct[0].toFixed(1)}% · 觀望{' '}
                          {stockProfile.preVsPost.finalPass.clusterActionPct[1].toFixed(1)}% · 做多{' '}
                          {stockProfile.preVsPost.finalPass.clusterActionPct[2].toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-3 rounded overflow-hidden flex border border-slate-800">
                        <div className="bg-rose-500" style={{ width: `${stockProfile.preVsPost.finalPass.clusterActionPct[0]}%` }} />
                        <div className="bg-slate-500" style={{ width: `${stockProfile.preVsPost.finalPass.clusterActionPct[1]}%` }} />
                        <div className="bg-sky-400" style={{ width: `${stockProfile.preVsPost.finalPass.clusterActionPct[2]}%` }} />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-800/70 font-mono-tabular text-[11px]">
                      <div className="p-2 bg-[#090D16] border border-slate-800 rounded">
                        <div className="text-slate-400">分群模型訓練報酬變化</div>
                        <div
                          className={`text-sm font-semibold mt-0.5 ${
                            stockProfile.preVsPost.finalPass.clusterReward -
                              stockProfile.preVsPost.pass1.clusterReward >=
                            0
                              ? 'text-emerald-400'
                              : 'text-rose-400'
                          }`}
                        >
                          {stockProfile.preVsPost.finalPass.clusterReward -
                            stockProfile.preVsPost.pass1.clusterReward >=
                          0
                            ? '+'
                            : ''}
                          {(
                            stockProfile.preVsPost.finalPass.clusterReward -
                            stockProfile.preVsPost.pass1.clusterReward
                          ).toFixed(4)}
                        </div>
                      </div>
                      <div className="p-2 bg-[#090D16] border border-slate-800 rounded">
                        <div className="text-slate-400">未分群之對照模型最終步獎勵</div>
                        <div className="text-sm font-semibold text-amber-400 mt-0.5">
                          {stockProfile.preVsPost.finalPass.gammaReward.toFixed(4)}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h5 className="text-xs font-semibold text-slate-100">
                      個股訓練前後 8 維狀態特徵策略權重對照與企業狀態實質曝險 (φ × w)
                    </h5>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      顯示訓練前零初始化（0.000）至收斂後權重，並乘上 {stockProfile.code} 訓練期平均狀態 φ 計算實質貢獻
                    </p>
                  </div>
                  <div className="flex items-center gap-1">
                    {(
                      [
                        { idx: 2, label: '做多權重 (+1)' },
                        { idx: 1, label: '觀望權重 (0)' },
                        { idx: 0, label: '防禦權重 (-1)' },
                      ] as const
                    ).map((t) => (
                      <button
                        key={t.idx}
                        type="button"
                        onClick={() => setWeightActionTab(t.idx)}
                        className={`px-2.5 py-1 text-[11px] rounded border cursor-pointer whitespace-nowrap ${
                          weightActionTab === t.idx
                            ? 'bg-sky-500 text-slate-950 border-sky-500 font-semibold'
                            : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                        }`}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-800 text-[11px] text-slate-400 bg-[#090D16]">
                        <th className="py-2 px-3 font-medium">狀態特徵維度</th>
                        <th className="py-2 px-3 font-medium text-right">個股均值 φ</th>
                        <th className="py-2 px-3 font-medium text-right">訓練前權重</th>
                        <th className="py-2 px-3 font-medium text-right">訓練後權重 (分群)</th>
                        <th className="py-2 px-3 font-medium text-right">對照模型權重</th>
                        <th className="py-2 px-3 font-medium text-right">個股實質貢獻 (φ×w)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                      {stockProfile.featureWeights.map((fw) => {
                        const wBefore = fw.clusterWeightBefore[weightActionTab];
                        const wAfter = fw.clusterWeightAfter[weightActionTab];
                        const gAfter = fw.gammaWeightAfter[weightActionTab];
                        const expAfter = fw.stockExposureAfter[weightActionTab];
                        return (
                          <tr key={fw.key} className="hover:bg-[#161F30]/50">
                            <td className="py-2 px-3 font-sans text-slate-200">{fw.label}</td>
                            <td className="py-2 px-3 text-right text-slate-300">
                              {fw.meanStockPhi >= 0 ? '+' : ''}
                              {fw.meanStockPhi.toFixed(3)}
                            </td>
                            <td className="py-2 px-3 text-right text-slate-500">{wBefore.toFixed(3)}</td>
                            <td className={`py-2 px-3 text-right font-medium ${wAfter >= 0 ? 'text-sky-300' : 'text-rose-300'}`}>
                              {wAfter >= 0 ? '+' : ''}
                              {wAfter.toFixed(3)}
                            </td>
                            <td className="py-2 px-3 text-right text-amber-400/90">
                              {gAfter >= 0 ? '+' : ''}
                              {gAfter.toFixed(3)}
                            </td>
                            <td className={`py-2 px-3 text-right font-semibold ${expAfter >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                              {expAfter >= 0 ? '+' : ''}
                              {expAfter.toFixed(4)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">{stockProfile.code} 逐輪訓練步獎勵曲線</span>
                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-sky-400">分群模型</span>
                      <span className="text-amber-400">未分群對照</span>
                    </div>
                  </div>
                  {stockRewardSvg && (
                    <svg viewBox={`0 0 ${stockRewardSvg.W} ${stockRewardSvg.H}`} className="w-full h-[170px]">
                      <line x1={stockRewardSvg.pad.l} y1={stockRewardSvg.zeroY} x2={stockRewardSvg.W - stockRewardSvg.pad.r} y2={stockRewardSvg.zeroY} stroke="rgba(148,163,184,0.25)" strokeDasharray="3 3" />
                      <text x={stockRewardSvg.pad.l - 6} y={stockRewardSvg.pad.t + 6} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                        {stockRewardSvg.maxY.toFixed(2)}
                      </text>
                      <text x={stockRewardSvg.pad.l - 6} y={stockRewardSvg.H - stockRewardSvg.pad.b} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                        {stockRewardSvg.minY.toFixed(2)}
                      </text>
                      {stockRewardSvg.series.map((pt, i) => (
                        <text key={pt.pass} x={stockRewardSvg.xAt(i)} y={stockRewardSvg.H - 8} textAnchor="middle" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                          P{pt.pass}
                        </text>
                      ))}
                      <path d={stockRewardSvg.gPath} fill="none" stroke="#F59E0B" strokeWidth="1.8" strokeDasharray="4 3" />
                      <path d={stockRewardSvg.cPath} fill="none" stroke="#38BDF8" strokeWidth="2.3" />
                    </svg>
                  )}
                </div>

                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">{stockProfile.code} 三動作平均 Q 值逐輪分化軌跡</span>
                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-sky-400">做多 (+1)</span>
                      <span className="text-slate-300">觀望 (0)</span>
                      <span className="text-rose-400">防禦 (-1)</span>
                    </div>
                  </div>
                  {stockQSvg && (
                    <svg viewBox={`0 0 ${stockQSvg.W} ${stockQSvg.H}`} className="w-full h-[170px]">
                      <line x1={stockQSvg.pad.l} y1={stockQSvg.zeroY} x2={stockQSvg.W - stockQSvg.pad.r} y2={stockQSvg.zeroY} stroke="rgba(148,163,184,0.25)" strokeDasharray="3 3" />
                      <text x={stockQSvg.pad.l - 6} y={stockQSvg.pad.t + 6} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                        {stockQSvg.maxY.toFixed(2)}
                      </text>
                      <text x={stockQSvg.pad.l - 6} y={stockQSvg.H - stockQSvg.pad.b} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                        {stockQSvg.minY.toFixed(2)}
                      </text>
                      {stockQSvg.series.map((pt, i) => (
                        <text key={pt.pass} x={stockQSvg.xAt(i)} y={stockQSvg.H - 8} textAnchor="middle" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono, monospace">
                          P{pt.pass}
                        </text>
                      ))}
                      <path d={stockQSvg.defPath} fill="none" stroke="#FB7185" strokeWidth="1.8" />
                      <path d={stockQSvg.cashPath} fill="none" stroke="#94A3B8" strokeWidth="1.6" strokeDasharray="3 3" />
                      <path d={stockQSvg.longPath} fill="none" stroke="#38BDF8" strokeWidth="2.3" />
                    </svg>
                  )}
                </div>
              </div>
            </>
          ) : (
            <div className="py-8 text-center text-xs text-slate-400">
              請於上方列表點選任意企業以展開訓練視覺化
            </div>
          )}
        </div>
      </section>
    </div>
  );
};

/* ============================================================================
 * 05. Read-Only Decision Attribution & Daily Trace
 * ========================================================================== */
const ACTION_LABELS = ['防禦減碼 (-1)', '現金觀望 (0)', '多頭持倉 (+1)'];

function heatBg(val: number, maxAbs: number): string {
  const norm = Math.min(1, Math.abs(val) / Math.max(0.05, maxAbs));
  return val >= 0
    ? `rgba(56, 189, 248, ${(0.08 + norm * 0.42).toFixed(2)})`
    : `rgba(244, 63, 94, ${(0.08 + norm * 0.42).toFixed(2)})`;
}

function actionBadgeText(act: -1 | 0 | 1): { text: string; cls: string } {
  if (act === 1) return { text: '多頭 +1', cls: 'text-sky-400 font-semibold' };
  if (act === -1) return { text: '防禦 -1', cls: 'text-rose-400 font-semibold' };
  return { text: '觀望 0', cls: 'text-slate-400' };
}

export const ReadOnlyDecisionAttribution: React.FC<{
  experiment: RealExperimentResult;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  availableTraceCodes: string[];
}> = ({ experiment, selectedClusterId, onSelectClusterId, availableTraceCodes }) => {
  const [matrixMode, setMatrixMode] = useState<'side_by_side' | 'delta'>('side_by_side');
  const [splitWindow, setSplitWindow] = useState<'TEST' | 'RESERVE'>('TEST');
  const [stockFilter, setStockFilter] = useState('');
  const [selectedCode, setSelectedCode] = useState('');
  const [traceBundle, setTraceBundle] = useState<ExportedStockTraceBundle | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);
  const [selectedDayIdx, setSelectedDayIdx] = useState(0);

  const traceCacheRef = useRef<Map<string, ExportedStockTraceBundle>>(new Map());
  const availableSet = useMemo(() => new Set(availableTraceCodes), [availableTraceCodes]);

  const activeCluster =
    experiment.clusters.find((c) => c.clusterId === selectedClusterId) ?? experiment.clusters[0];
  const clusterSnap: ModelPolicySnapshot | undefined =
    experiment.policySnapshots?.clusterModels.find((m) => m.clusterId === activeCluster?.clusterId) ??
    experiment.policySnapshots?.clusterModels[0];
  const gammaSnap: ModelPolicySnapshot | undefined = experiment.policySnapshots?.gammaModel;
  const activeArch = RL_ARCHITECTURES[experiment.config.rlArchitecture];

  const clusterStocks = useMemo(() => {
    const rows = experiment.stockResults.filter(
      (s) => s.clusterId === (activeCluster?.clusterId ?? 0)
    );
    const q = stockFilter.trim().toLowerCase();
    return q ? rows.filter((s) => s.code.toLowerCase().includes(q) || s.name.toLowerCase().includes(q)) : rows;
  }, [experiment.stockResults, activeCluster?.clusterId, stockFilter]);

  useEffect(() => {
    if (!clusterStocks.length) return;
    if (!selectedCode || !clusterStocks.some((s) => s.code === selectedCode)) {
      const preferred = clusterStocks.find((s) => availableSet.has(s.code)) ?? clusterStocks[0];
      setSelectedCode(preferred.code);
    }
  }, [clusterStocks, selectedCode, availableSet]);

  useEffect(() => {
    if (!selectedCode) return;
    const cached = traceCacheRef.current.get(selectedCode);
    if (cached) {
      setTraceBundle(cached);
      setTraceError(null);
      setTraceLoading(false);
      return;
    }
    if (!availableSet.has(selectedCode)) {
      setTraceBundle(null);
      setTraceError(`代號 ${selectedCode} 未包含於本次靜態匯出的逐日決策快照中。`);
      setTraceLoading(false);
      return;
    }
    let cancelled = false;
    setTraceLoading(true);
    setTraceError(null);
    fetch(`./data/traces/${encodeURIComponent(selectedCode)}.json`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`無法載入 ${selectedCode} 決策軌跡`);
        return (await res.json()) as ExportedStockTraceBundle;
      })
      .then((bundle) => {
        if (!cancelled) {
          traceCacheRef.current.set(selectedCode, bundle);
          setTraceBundle(bundle);
          const rows = bundle[splitWindow]?.rows ?? [];
          const diffIdx = rows.findIndex((r) => r.clusterAction !== r.gammaAction);
          setSelectedDayIdx(diffIdx >= 0 ? diffIdx : 0);
          setTraceLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setTraceError(err instanceof Error ? err.message : '載入失敗');
          setTraceLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCode, availableSet, splitWindow]);

  const traceData = traceBundle ? traceBundle[splitWindow] : null;
  const selectedDay: StockDayTraceRow | null = traceData?.rows[selectedDayIdx] ?? null;
  const maxHeatAbs = useMemo(() => {
    if (!clusterSnap || !gammaSnap) return 0.5;
    return Math.max(
      0.15,
      ...[...clusterSnap.actionWeights.flat(), ...gammaSnap.actionWeights.flat()].map(Math.abs)
    );
  }, [clusterSnap, gammaSnap]);

  if (!clusterSnap || !gammaSnap) return null;

  return (
    <div className="space-y-6">
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div>
            <p className="text-xs font-medium text-sky-400">05. 模型決策依據與可解釋性</p>
            <h2 className="text-lg font-semibold text-slate-50 mt-0.5">
              8 維狀態特徵權重熱力圖、分群獨立訓練模型 vs. 未分群之對照模型差異與個股逐日推演
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              統一架構：{activeArch.fullName}
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
            <button
              type="button"
              onClick={() => setMatrixMode('side_by_side')}
              className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${
                matrixMode === 'side_by_side' ? 'bg-sky-500 text-slate-950' : 'text-slate-400'
              }`}
            >
              並列權重矩陣
            </button>
            <button
              type="button"
              onClick={() => setMatrixMode('delta')}
              className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${
                matrixMode === 'delta' ? 'bg-amber-500 text-slate-950' : 'text-slate-400'
              }`}
            >
              差異矩陣 (分群 − 未分群對照)
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {experiment.clusters.map((c) => (
              <button
                key={c.clusterId}
                type="button"
                onClick={() => onSelectClusterId(c.clusterId)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border inline-flex items-center gap-1.5 cursor-pointer ${
                  activeCluster?.clusterId === c.clusterId
                    ? 'bg-[#161F30] text-slate-50 border-sky-500'
                    : 'bg-[#090D16] text-slate-400 border-slate-800'
                }`}
              >
                <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: c.color }} />
                {c.modelName} ({c.memberCount} 檔)
              </button>
            ))}
          </div>
          <div className="text-xs font-mono-tabular text-slate-300">
            多頭 {clusterSnap.avgActionFreqPct.long}% · 觀望 {clusterSnap.avgActionFreqPct.cash}% · 防禦 {clusterSnap.avgActionFreqPct.defensive}%
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-8 border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-800/80 flex justify-between items-center">
            <h3 className="text-sm font-semibold text-slate-100">
              {matrixMode === 'side_by_side'
                ? `${clusterSnap.modelName} 動作權重矩陣 vs. 未分群之對照模型`
                : `決策權重差異矩陣：${clusterSnap.modelName} − 未分群之對照模型`}
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                  <th className="py-2.5 px-4">8 維標準化狀態特徵</th>
                  {matrixMode === 'side_by_side' ? (
                    <>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 減碼</th>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 觀望</th>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 多頭</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 border-l border-slate-800">未分群: 減碼</th>
                      <th className="py-2.5 px-2 text-right text-amber-400">未分群: 觀望</th>
                      <th className="py-2.5 px-3 text-right text-amber-400">未分群: 多頭</th>
                    </>
                  ) : (
                    <>
                      <th className="py-2.5 px-3 text-right">Δ 減碼 (-1)</th>
                      <th className="py-2.5 px-3 text-right">Δ 觀望 (0)</th>
                      <th className="py-2.5 px-4 text-right">Δ 多頭 (+1)</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
                {RL_STATE_FEATURES.map((feat) => {
                  const j = feat.index;
                  const cVals = [clusterSnap.actionWeights[0][j] ?? 0, clusterSnap.actionWeights[1][j] ?? 0, clusterSnap.actionWeights[2][j] ?? 0];
                  const gVals = [gammaSnap.actionWeights[0][j] ?? 0, gammaSnap.actionWeights[1][j] ?? 0, gammaSnap.actionWeights[2][j] ?? 0];
                  return (
                    <tr key={feat.key}>
                      <td className="py-2 px-4 font-sans">
                        <div className="text-slate-100 font-medium">{feat.label}</div>
                        <div className="text-[10px] text-slate-400">{feat.description}</div>
                      </td>
                      {matrixMode === 'side_by_side' ? (
                        <>
                          {cVals.map((val, idx) => (
                            <td key={`c-${idx}`} className="py-2 px-2 text-right text-slate-100" style={{ backgroundColor: heatBg(val, maxHeatAbs) }}>
                              {val >= 0 ? '+' : ''}
                              {val.toFixed(3)}
                            </td>
                          ))}
                          {gVals.map((val, idx) => (
                            <td key={`g-${idx}`} className={`py-2 px-2 text-right text-slate-200 ${idx === 0 ? 'border-l border-slate-800' : ''}`} style={{ backgroundColor: heatBg(val, maxHeatAbs) }}>
                              {val >= 0 ? '+' : ''}
                              {val.toFixed(3)}
                            </td>
                          ))}
                        </>
                      ) : (
                        cVals.map((cv, idx) => {
                          const diff = cv - gVals[idx];
                          return (
                            <td key={`d-${idx}`} className="py-2 px-3 text-right text-slate-100 font-semibold" style={{ backgroundColor: heatBg(diff, maxHeatAbs) }}>
                              {diff >= 0 ? '+' : ''}
                              {diff.toFixed(3)}
                            </td>
                          );
                        })
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          <div className="border-b border-slate-800/80 pb-3">
            <h3 className="text-sm font-semibold text-slate-100">次日報酬率預測權重（LMS）</h3>
          </div>
          <div className="space-y-3">
            {RL_STATE_FEATURES.slice(1).map((feat) => {
              const cW = clusterSnap.lmsReturnWeights[feat.index] ?? 0;
              const gW = gammaSnap.lmsReturnWeights[feat.index] ?? 0;
              const scale = Math.max(0.25, ...clusterSnap.lmsReturnWeights.slice(1).map(Math.abs), ...gammaSnap.lmsReturnWeights.slice(1).map(Math.abs));
              return (
                <div key={feat.key} className="space-y-1 text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-300">{feat.shortLabel}</span>
                    <span className="font-mono-tabular">
                      <span className="text-sky-400">{cW >= 0 ? '+' : ''}{cW.toFixed(3)}</span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-amber-400">{gW >= 0 ? '+' : ''}{gW.toFixed(3)}</span>
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1 h-2 bg-[#090D16] rounded overflow-hidden p-0.5">
                    <div className="flex justify-end">
                      <div className={`h-full rounded-xs ${cW < 0 ? 'bg-rose-400' : 'bg-sky-400'}`} style={{ width: `${Math.min(100, (Math.abs(cW) / scale) * 100)}%` }} />
                    </div>
                    <div className="flex justify-start">
                      <div className={`h-full rounded-xs ${gW < 0 ? 'bg-amber-600' : 'bg-amber-400'}`} style={{ width: `${Math.min(100, (Math.abs(gW) / scale) * 100)}%` }} />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-100">個股樣本外逐日決策追蹤表</h3>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              {traceData
                ? `${traceData.code} ${traceData.name} · 區間 ${traceData.splitDateRange} · ${traceData.modelName} ${traceData.clusterCumRetPct >= 0 ? '+' : ''}${traceData.clusterCumRetPct.toFixed(2)}% vs. 未分群之對照模型 ${traceData.gammaCumRetPct >= 0 ? '+' : ''}${traceData.gammaCumRetPct.toFixed(2)}%`
                : '選擇群內個股展開逐日決策紀錄'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative w-36">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={stockFilter}
                onChange={(e) => setStockFilter(e.target.value)}
                placeholder="篩選股號..."
                className="w-full pl-7 pr-2 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100"
              />
            </div>
            <select
              value={selectedCode}
              onChange={(e) => setSelectedCode(e.target.value)}
              className="px-2.5 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100 font-mono-tabular"
            >
              {clusterStocks.slice(0, 120).map((s) => (
                <option key={s.code} value={s.code}>
                  {s.code} {s.name} ({s.outperformanceTestPct >= 0 ? '+' : ''}
                  {s.outperformanceTestPct.toFixed(1)}%)
                </option>
              ))}
            </select>
            <div className="flex items-center gap-1 p-0.5 bg-[#090D16] border border-slate-800 rounded">
              <button type="button" onClick={() => setSplitWindow('TEST')} className={`px-2.5 py-1 text-xs rounded cursor-pointer ${splitWindow === 'TEST' ? 'bg-sky-500 text-slate-950 font-medium' : 'text-slate-400'}`}>
                測試集
              </button>
              <button type="button" onClick={() => setSplitWindow('RESERVE')} className={`px-2.5 py-1 text-xs rounded cursor-pointer ${splitWindow === 'RESERVE' ? 'bg-violet-500 text-slate-950 font-medium' : 'text-slate-400'}`}>
                保留集
              </button>
            </div>
          </div>
        </div>

        {traceLoading ? (
          <div className="p-8 text-center text-xs text-slate-400">正在讀取逐日決策快照...</div>
        ) : traceError ? (
          <div className="p-8 text-center text-xs text-slate-400">{traceError}</div>
        ) : traceData && traceData.rows.length > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-12">
            <div className="lg:col-span-8 overflow-y-auto max-h-[420px] border-b lg:border-b-0 lg:border-r border-slate-800/80">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-[#0D131F] border-b border-slate-800 text-[11px] text-slate-400">
                  <tr>
                    <th className="py-2.5 px-3">交易日</th>
                    <th className="py-2.5 px-2 text-right">收盤 / 次日%</th>
                    <th className="py-2.5 px-2 text-center">{traceData.modelName}</th>
                    <th className="py-2.5 px-2 text-center">未分群對照</th>
                    <th className="py-2.5 px-2 text-right">當日淨損益</th>
                    <th className="py-2.5 px-3 text-right">淨值 (分群/未分群)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                  {traceData.rows.map((row, idx) => {
                    const cb = actionBadgeText(row.clusterAction);
                    const gb = actionBadgeText(row.gammaAction);
                    return (
                      <tr key={row.date} onClick={() => setSelectedDayIdx(idx)} className={`cursor-pointer ${selectedDayIdx === idx ? 'bg-[#161F30]' : 'hover:bg-[#161F30]/50'}`}>
                        <td className="py-2 px-3 text-slate-300">{row.date}</td>
                        <td className="py-2 px-2 text-right">
                          <span className="text-slate-100">{row.close.toFixed(2)}</span>
                          <span className={`ml-1.5 ${row.nextRet1dPct >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                            {row.nextRet1dPct >= 0 ? '+' : ''}{row.nextRet1dPct.toFixed(2)}%
                          </span>
                        </td>
                        <td className={`py-2 px-2 text-center font-sans ${cb.cls}`}>{cb.text}</td>
                        <td className={`py-2 px-2 text-center font-sans ${gb.cls}`}>{gb.text}</td>
                        <td className={`py-2 px-2 text-right ${row.clusterDailyRetPct >= 0 ? 'text-sky-400' : 'text-rose-400'}`}>
                          {row.clusterDailyRetPct >= 0 ? '+' : ''}{row.clusterDailyRetPct.toFixed(2)}%
                        </td>
                        <td className="py-2 px-3 text-right">
                          <span className="text-sky-400 font-semibold">{row.clusterEquity.toFixed(1)}</span>
                          <span className="text-slate-500 mx-1">/</span>
                          <span className="text-amber-400">{row.gammaEquity.toFixed(1)}</span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="lg:col-span-4 p-5 bg-[#0D131F] space-y-4">
              {selectedDay && (
                <>
                  <div className="border-b border-slate-800 pb-3 space-y-1">
                    <div className="text-[11px] font-mono-tabular text-sky-400">單日決策解剖 · {selectedDay.date}</div>
                    <div className="text-sm font-semibold text-slate-100">{selectedDay.decisionSummary}</div>
                  </div>
                  <div className="space-y-1.5 text-[11px] font-mono-tabular">
                    {ACTION_LABELS.map((lbl, idx) => (
                      <div key={lbl} className="flex items-center justify-between px-2.5 py-1.5 bg-[#111827] border border-slate-800 rounded">
                        <span className="font-sans text-slate-300">{lbl}</span>
                        <span>
                          <span className="text-sky-400 font-semibold">{selectedDay.clusterScores[idx].toFixed(3)}</span>
                          <span className="text-slate-500 mx-1.5">/</span>
                          <span className="text-amber-400">未分群對照 {selectedDay.gammaScores[idx].toFixed(3)}</span>
                        </span>
                      </div>
                    ))}
                  </div>
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-slate-200">當日特徵貢獻 (w × φ)</div>
                    {RL_STATE_FEATURES.map((feat) => {
                      const contrib = selectedDay.clusterFeatureContrib[feat.index] ?? 0;
                      const maxAbsC = Math.max(0.1, ...selectedDay.clusterFeatureContrib.map(Math.abs));
                      return (
                        <div key={feat.key} className="space-y-0.5 text-[11px]">
                          <div className="flex justify-between">
                            <span className="text-slate-300">{feat.shortLabel}</span>
                            <span className={`font-mono-tabular font-semibold ${contrib >= 0 ? 'text-sky-400' : 'text-rose-400'}`}>
                              {contrib >= 0 ? '+' : ''}{contrib.toFixed(3)}
                            </span>
                          </div>
                          <div className="h-1.5 bg-[#090D16] rounded overflow-hidden">
                            <div className={`h-full rounded ${contrib >= 0 ? 'bg-sky-500' : 'bg-rose-500'}`} style={{ width: `${Math.min(100, (Math.abs(contrib) / maxAbsC) * 100)}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          </div>
        ) : null}
      </section>
    </div>
  );
};

/* ============================================================================
 * 07. Read-Only Cross-Factor Matrix
 * ========================================================================== */
const ARCH_ORDER: RLArchitectureId[] = [
  'TD_Q_LEARNING',
  'DOUBLE_Q_LEARNING',
  'SARSA_ON_POLICY',
  'ACTOR_CRITIC_PPO',
];

export const ReadOnlyCrossFactorMatrix: React.FC<{
  matrix: CrossFactorMatrixResult | null;
  experiment?: RealExperimentResult | null;
  onSelectClusterAndNavigate?: (clusterId: number, tab: 'nlp-citations') => void;
}> = ({ matrix, experiment }) => {
  const [metric, setMetric] = useState<'sharpe' | 'alpha_sharpe' | 'test_return' | 'reserve_return' | 'dir_acc' | 'rmse'>('alpha_sharpe');

  const cellMap = useMemo(() => {
    const map = new Map<string, CrossFactorMatrixResult['cells'][number]>();
    for (const c of matrix?.cells ?? []) {
      map.set(`${c.clusterId}_${c.rlArchitecture}`, c);
    }
    return map;
  }, [matrix]);

  const fallbackTwoWayAnova = useMemo(() => {
    if (matrix?.anova || !experiment?.stockResults?.length) return null;
    return buildSingleArchAnovaFromStockResults({
      stockResults: experiment.stockResults,
      clustersMeta: experiment.clusters.map((c) => ({
        clusterId: c.clusterId,
        modelName: c.modelName,
        clusterLabel: c.label,
        color: c.color,
      })),
    });
  }, [matrix, experiment]);

  const activeAnovaReport = matrix?.anova ?? fallbackTwoWayAnova;
  const isThreeWayAnova = Boolean(matrix?.anova);

  if (!matrix) {
    return (
      <div className="space-y-6">
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-10 text-center text-xs text-slate-400">
          本次靜態快照尚未包含 4 架構交叉因子矩陣結果。
        </div>
        {activeAnovaReport && (
          <AnovaAnalysisPanel report={activeAnovaReport} isThreeWay={false} />
        )}
      </div>
    );
  }

  const k = matrix.clusteringConfig.k;

  const getCellMetricValue = (cell: CrossFactorMatrixResult['cells'][number]) => {
    switch (metric) {
      case 'sharpe':
        return { display: cell.clusterTestSharpe.toFixed(2), sub: `未分群對照 ${cell.gammaTestSharpe.toFixed(2)}`, positiveIsGood: cell.clusterTestSharpe >= 0 };
      case 'alpha_sharpe':
        return { display: `${cell.sharpeAlpha >= 0 ? '+' : ''}${cell.sharpeAlpha.toFixed(2)}`, sub: `${cell.clusterTestSharpe.toFixed(2)} vs ${cell.gammaTestSharpe.toFixed(2)}`, positiveIsGood: cell.sharpeAlpha >= 0 };
      case 'test_return':
        return { display: `${cell.clusterTestReturnPct >= 0 ? '+' : ''}${cell.clusterTestReturnPct.toFixed(1)}%`, sub: `Δ ${cell.returnAlphaPct >= 0 ? '+' : ''}${cell.returnAlphaPct.toFixed(1)}%`, positiveIsGood: cell.clusterTestReturnPct >= 0 };
      case 'reserve_return':
        return { display: `${cell.clusterReserveReturnPct >= 0 ? '+' : ''}${cell.clusterReserveReturnPct.toFixed(1)}%`, sub: `Δ ${cell.reserveAlphaPct >= 0 ? '+' : ''}${cell.reserveAlphaPct.toFixed(1)}%`, positiveIsGood: cell.clusterReserveReturnPct >= 0 };
      case 'dir_acc':
        return { display: `${cell.clusterTestDirAcc.toFixed(1)}%`, sub: `未分群對照 ${cell.gammaTestDirAcc.toFixed(1)}%`, positiveIsGood: cell.clusterTestDirAcc >= cell.gammaTestDirAcc };
      case 'rmse':
        return { display: `${cell.clusterTestRmse.toFixed(3)}%`, sub: `未分群對照 ${cell.gammaTestRmse.toFixed(3)}%`, positiveIsGood: cell.clusterTestRmse <= cell.gammaTestRmse };
    }
  };

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
          <div className="text-[11px] text-slate-400">交叉矩陣總體平均超額夏普</div>
          <div className={`text-2xl font-semibold font-mono-tabular ${matrix.interactionStats.avgClusteringAlpha >= 0 ? 'text-sky-400' : 'text-rose-400'}`}>
            {matrix.interactionStats.avgClusteringAlpha >= 0 ? '+' : ''}{matrix.interactionStats.avgClusteringAlpha.toFixed(2)}
          </div>
          <div className="text-[11px] text-slate-400 font-mono-tabular">跨 {ARCH_ORDER.length} 架構 × {k} 群均值</div>
        </div>
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
          <div className="text-[11px] text-slate-400">分群因子主效應極差</div>
          <div className="text-2xl font-semibold font-mono-tabular text-slate-100">{matrix.interactionStats.clusterMainEffectRange.toFixed(2)}</div>
        </div>
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
          <div className="text-[11px] text-slate-400">架構因子主效應極差</div>
          <div className="text-2xl font-semibold font-mono-tabular text-amber-400">{matrix.interactionStats.archMainEffectRange.toFixed(2)}</div>
        </div>
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
          <div className="text-[11px] text-slate-400">最佳組合與雙因子交互增益</div>
          <div className="text-lg font-semibold text-emerald-400">
            {matrix.interactionStats.bestPairClusterName} × {matrix.interactionStats.bestPairArchName}
          </div>
          <div className="text-[11px] text-slate-400 font-mono-tabular">
            測試夏普 {matrix.interactionStats.bestPairSharpe.toFixed(2)}
          </div>
        </div>
      </section>

      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-100">K={k} 群組 × 4 種統一 RL 架構交互熱力矩陣</h3>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              訓練 {matrix.splitBoundaries.trainStart}~{matrix.splitBoundaries.trainEnd} · 測試 {matrix.splitBoundaries.testStart}~{matrix.splitBoundaries.testEnd} · 每架構 {matrix.passesPerArch} 輪
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            {(
              [
                { id: 'alpha_sharpe', label: '分群超額效益 ΔSharpe' },
                { id: 'sharpe', label: '測試集夏普' },
                { id: 'test_return', label: '測試集報酬' },
                { id: 'reserve_return', label: '保留集報酬' },
                { id: 'dir_acc', label: '方向準確率' },
                { id: 'rmse', label: 'RMSE 誤差' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setMetric(opt.id)}
                className={`px-2.5 py-1 text-[11px] rounded cursor-pointer ${
                  metric === opt.id ? 'bg-sky-500 text-slate-950 font-medium' : 'text-slate-400'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 bg-[#0D131F] text-xs text-slate-300">
                <th className="py-3 px-4">分群獨立訓練模型</th>
                {ARCH_ORDER.map((archId) => (
                  <th key={archId} className="py-3 px-3 text-right whitespace-nowrap">
                    {RL_ARCHITECTURES[archId].shortName}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
              {matrix.bestFitByCluster.map((fitRow) => (
                <tr key={fitRow.clusterId} className="hover:bg-[#161F30]/40">
                  <td className="py-3 px-4 font-sans">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-xs shrink-0" style={{ backgroundColor: fitRow.color }} />
                      <div>
                        <div className="text-slate-100 font-medium">{fitRow.modelName} · {fitRow.clusterLabel}</div>
                        <div className="text-[11px] text-slate-400">{fitRow.memberCount} 檔 · 最適：{fitRow.bestArchName}</div>
                      </div>
                    </div>
                  </td>
                  {ARCH_ORDER.map((archId) => {
                    const cell = cellMap.get(`${fitRow.clusterId}_${archId}`);
                    if (!cell) return <td key={archId} className="py-3 px-3 text-right text-slate-500">--</td>;
                    const info = getCellMetricValue(cell);
                    return (
                      <td
                        key={archId}
                        className={`py-2.5 px-3 text-right border-l border-slate-800/50 ${
                          fitRow.bestArchId === archId ? 'ring-1 ring-inset ring-sky-500/60' : ''
                        }`}
                        style={{ backgroundColor: info.positiveIsGood ? 'rgba(56, 189, 248, 0.14)' : 'rgba(244, 63, 94, 0.12)' }}
                      >
                        <div className={`text-sm font-semibold ${info.positiveIsGood ? 'text-sky-300' : 'text-rose-300'}`}>{info.display}</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">{info.sub}</div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800/80">
          <h3 className="text-sm font-semibold text-slate-100">各群組最適強化學習架構配對結論</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                <th className="py-2.5 px-4">群組</th>
                <th className="py-2.5 px-3">最適 RL 架構</th>
                <th className="py-2.5 px-4 text-right">最高夏普 (分群 / 未分群)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
              {matrix.bestFitByCluster.map((b) => (
                <tr key={b.clusterId} className="hover:bg-[#161F30]/60">
                  <td className="py-2.5 px-4 font-sans text-slate-100">{b.modelName} · {b.clusterLabel}</td>
                  <td className="py-2.5 px-3 font-sans text-sky-400 font-medium inline-flex items-center gap-1.5">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    {b.bestArchName}
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <span className="text-sky-400 font-semibold">{b.bestTestSharpe.toFixed(2)}</span>
                    <span className="text-slate-500 mx-1">/</span>
                    <span className="text-amber-400">{b.gammaBestSharpe.toFixed(2)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {activeAnovaReport && (
        <AnovaAnalysisPanel
          report={activeAnovaReport}
          isThreeWay={isThreeWayAnova}
          hasLegacyMatrixWithoutAnova={Boolean(matrix && !matrix.anova)}
        />
      )}
    </div>
  );
};

/* ============================================================================
 * 09. Read-Only NLP Monographs & Citations
 * ========================================================================== */
function buildReadOnlyMonograph(c: ClusterTrainResult, exp: RealExperimentResult) {
  const arch = RL_ARCHITECTURES[exp.config.rlArchitecture];
  const algoMeta = CLUSTERING_ALGORITHMS[exp.config.clustering.algorithm];
  const members = exp.stockResults.filter((s) => s.clusterId === c.clusterId);
  const sectorCounts = new Map<string, number>();
  for (const m of members) sectorCounts.set(m.sector, (sectorCounts.get(m.sector) ?? 0) + 1);
  const sectors = Array.from(sectorCounts.entries()).sort((a, b) => b[1] - a[1]).slice(0, 4).map((x) => x[0]);
  const clusterQual = exp.clusteringDiagnostics?.perClusterQuality.find((q) => q.clusterId === c.clusterId);
  const boundaryCount = clusterQual?.boundaryStockCount ?? 0;
  const h1Test = evaluateH1Verdict(c.testMetrics, c.gammaOnClusterTest);
  const h1Reserve = evaluateH1Verdict(c.reserveMetrics, c.gammaOnClusterReserve);

  const modelPolicy =
    exp.policySnapshots?.clusterModels.find((m) => m.clusterId === c.clusterId) ?? null;
  const gammaPolicy = exp.policySnapshots?.gammaModel ?? null;

  const topPolicyDrivers = RL_STATE_FEATURES.map((feat, idx) => {
    const longWeight = modelPolicy ? modelPolicy.actionWeights[2][idx] : 0;
    const gammaLongWeight = gammaPolicy ? gammaPolicy.actionWeights[2][idx] : 0;
    return {
      key: feat.key,
      label: feat.label,
      longWeight,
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
    coreTakeaway = `分群獨立訓練模型與未分群之對照模型各有勝負（ΔSharpe ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}、ΔReturn ${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(2)}%）。`;
  }

  const chapterOne = `本群組於訓練集（${exp.splitBoundaries.trainStart} ~ ${exp.splitBoundaries.trainEnd}）透過「${algoMeta.label}」萃取，納入 ${c.memberCount} 檔個股，主要產業為${sectors.length ? sectors.join('、') : '跨產業混合'}。年化波動度 ${c.centroid.annualVolPct.toFixed(1)}%、動能 ${c.centroid.momentum60dPct >= 0 ? '+' : ''}${c.centroid.momentum60dPct.toFixed(1)}%、最大回撤 ${c.centroid.maxDrawdownPct.toFixed(1)}%。`;
  const chapterTwo = `在「${arch.fullName}」控制架構下，${c.modelName} 測試集夏普為 ${c.testMetrics.sharpeRatio.toFixed(2)}（未分群之對照模型 ${c.gammaOnClusterTest.sharpeRatio.toFixed(2)}，差值 ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}），累積報酬差值 ${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(2)}%。`;

  return {
    h1Test,
    h1Reserve,
    coreTakeaway,
    topPolicyDrivers,
    chapterOne,
    chapterTwo,
    sectors,
    silhouetteScore: clusterQual?.avgSilhouette ?? null,
    boundaryCount,
    riskNote:
      c.centroid.annualVolPct > 35
        ? `高波動群組警訊：年化波動達 ${c.centroid.annualVolPct.toFixed(1)}%，流動性衝擊時換手摩擦風險較高。`
        : `結構偏移警訊：中低波動群組需留意產業輪動與利率環境變化對樣本外轉移機率的影響。`,
  };
}

export const ReadOnlyNLPCitations: React.FC<{
  experiment: RealExperimentResult;
  nlpSummaries: Record<string, NLPSummaryResponse>;
  crossMatrix?: CrossFactorMatrixResult | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
}> = ({ experiment, nlpSummaries, crossMatrix, selectedClusterId, onSelectClusterId }) => {
  const [citationFormat, setCitationFormat] = useState<'apa' | 'ieee'>('apa');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandAll, setExpandAll] = useState(false);

  const selectedCluster =
    experiment.clusters.find((c) => c.clusterId === selectedClusterId) ?? experiment.clusters[0];
  const clustersToRender = expandAll
    ? experiment.clusters
    : selectedCluster
      ? [selectedCluster]
      : [];

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-8">
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-6 space-y-4">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div>
            <h2 className="text-base font-semibold text-slate-100">09. 群組深度歸納與研究專論（唯讀快照）</h2>
            <p className="text-xs text-slate-400 mt-0.5">彙整各群組量化統計特徵、策略驅動權重、預先生成之實證摘要與學術引文</p>
          </div>
          <button
            type="button"
            onClick={() => setExpandAll((v) => !v)}
            className="px-3.5 py-2 text-xs font-medium bg-[#090D16] text-slate-300 border border-slate-700 rounded-md hover:border-slate-500 inline-flex items-center gap-1.5 self-start cursor-pointer"
          >
            <Layers className="w-3.5 h-3.5" />
            {expandAll ? '切換單一群組視圖' : `展開全部群組 1～${experiment.clusters.length} 專論`}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {experiment.clusters.map((c) => (
            <button
              key={c.clusterId}
              type="button"
              onClick={() => {
                onSelectClusterId(c.clusterId);
                setExpandAll(false);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md border inline-flex items-center gap-1.5 cursor-pointer ${
                !expandAll && selectedCluster?.clusterId === c.clusterId
                  ? 'bg-[#161F30] text-slate-50 border-sky-500'
                  : 'bg-[#090D16] text-slate-400 border-slate-800'
              }`}
            >
              <span className="w-2 h-2 rounded-xs shrink-0" style={{ backgroundColor: c.color }} />
              {c.modelName} ({c.memberCount} 檔)
            </button>
          ))}
        </div>
      </section>

      <div className="space-y-6">
        {clustersToRender.map((cluster) => {
          const synth = buildReadOnlyMonograph(cluster, experiment);
          const preGen = nlpSummaries[String(cluster.clusterId)];
          const bestArch = crossMatrix?.bestFitByCluster.find(
            (b) => b.clusterId === cluster.clusterId
          );
          return (
            <article key={cluster.clusterId} className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-800/80 bg-[#0D131F] flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-xs text-slate-400 font-mono-tabular">
                    <span className="w-2.5 h-2.5 rounded-xs shrink-0" style={{ backgroundColor: cluster.color }} />
                    <span className="font-semibold text-slate-100 font-sans">{cluster.modelName}</span>
                    <span>·</span>
                    <span>{cluster.memberCount} 檔</span>
                    {synth.silhouetteScore !== null && (
                      <span className="text-sky-400">· Silhouette {synth.silhouetteScore.toFixed(3)}</span>
                    )}
                    {bestArch && (
                      <span className="text-emerald-400">· 最適架構 {bestArch.bestArchName}</span>
                    )}
                  </div>
                  <h3 className="text-lg font-semibold text-slate-50">{cluster.label}</h3>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono-tabular">
                  <span
                    className={`px-2.5 py-1 rounded border ${
                      synth.h1Test.status === 'supported'
                        ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/40'
                        : synth.h1Test.status === 'rejected'
                          ? 'bg-rose-500/10 text-rose-300 border-rose-500/40'
                          : 'bg-amber-500/10 text-amber-300 border-amber-500/40'
                    }`}
                  >
                    測試 {synth.h1Test.shortLabel}
                  </span>
                  <span
                    className={`px-2.5 py-1 rounded border ${
                      synth.h1Reserve.status === 'supported'
                        ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/40'
                        : synth.h1Reserve.status === 'rejected'
                          ? 'bg-rose-500/10 text-rose-300 border-rose-500/40'
                          : 'bg-amber-500/10 text-amber-300 border-amber-500/40'
                    }`}
                  >
                    保留 {synth.h1Reserve.shortLabel}
                  </span>
                </div>
              </div>

              <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-7 space-y-5">
                  <div className="p-3 bg-[#0D131F] border border-slate-800 rounded text-xs text-sky-300 leading-relaxed">
                    <strong className="text-slate-100 mr-1.5">核心實證結論：</strong>
                    {synth.coreTakeaway}
                  </div>
                  <div className="space-y-1.5">
                    <h4 className="text-xs font-semibold text-sky-400">I. 群組股價行為與邊界稽核</h4>
                    <p className="text-sm text-slate-300 leading-relaxed">{synth.chapterOne}</p>
                  </div>
                  <div className="space-y-1.5 pt-3 border-t border-slate-800/70">
                    <h4 className="text-xs font-semibold text-sky-400">II. 統一架構策略表現</h4>
                    <p className="text-sm text-slate-300 leading-relaxed">{synth.chapterTwo}</p>
                  </div>
                  {preGen && (
                    <div className="space-y-2 pt-3 border-t border-slate-800/70">
                      <h4 className="text-xs font-semibold text-emerald-400">III. 匯出前預生成之實證專論摘要</h4>
                      <p className="text-sm text-slate-200 leading-relaxed">{preGen.executiveSummary}</p>
                      <ul className="space-y-1 text-xs text-slate-300 list-disc list-inside">
                        {preGen.regimeDrivers.map((d, i) => (
                          <li key={i}>{d}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <div className="pt-3 border-t border-slate-800/80 text-xs text-slate-400">
                    <span className="text-amber-400 font-medium mr-1.5">風險備註：</span>
                    {preGen ? preGen.riskNote : synth.riskNote}
                  </div>
                </div>
                <div className="lg:col-span-5 space-y-4">
                  <div className="bg-[#0D131F] border border-slate-800 rounded-md p-5 space-y-3 text-xs">
                    <div className="font-medium text-slate-200 pb-2 border-b border-slate-800/70">群組實證帳本</div>
                    <dl className="divide-y divide-slate-800/70">
                      <div className="py-2 flex justify-between gap-4">
                        <dt className="text-slate-400">主要產業</dt>
                        <dd className="text-slate-200 text-right">{synth.sectors.join('、') || '--'}</dd>
                      </div>
                      <div className="py-2 flex justify-between gap-4">
                        <dt className="text-slate-400">群內代表個股</dt>
                        <dd className="text-slate-200 font-mono-tabular text-right">
                          {cluster.representativeStocks.map((s) => `${s.code} ${s.name}`).join(' · ')}
                        </dd>
                      </div>
                      <div className="py-2 flex justify-between gap-4">
                        <dt className="text-slate-400">測試夏普 (分群 vs 未分群)</dt>
                        <dd className="font-mono-tabular">
                          <span className="text-sky-400 font-semibold">{cluster.testMetrics.sharpeRatio.toFixed(2)}</span>
                          <span className="text-slate-500 mx-1">/</span>
                          <span className="text-amber-400">{cluster.gammaOnClusterTest.sharpeRatio.toFixed(2)}</span>
                        </dd>
                      </div>
                      <div className="py-2 flex justify-between gap-4">
                        <dt className="text-slate-400">保留集夏普 (分群 vs 未分群)</dt>
                        <dd className="font-mono-tabular">
                          <span className="text-violet-400 font-semibold">{cluster.reserveMetrics.sharpeRatio.toFixed(2)}</span>
                          <span className="text-slate-500 mx-1">/</span>
                          <span className="text-amber-400">{cluster.gammaOnClusterReserve.sharpeRatio.toFixed(2)}</span>
                        </dd>
                      </div>
                    </dl>
                  </div>

                  <div className="bg-[#0D131F] border border-slate-800 rounded-md p-4 space-y-2 text-xs">
                    <div className="font-medium text-slate-200">關鍵多頭策略驅動特徵</div>
                    <div className="divide-y divide-slate-800/60 font-mono-tabular text-[11px]">
                      {synth.topPolicyDrivers.map((drv) => (
                        <div key={drv.key} className="py-1.5 flex items-center justify-between gap-2">
                          <span className="font-sans text-slate-300 truncate">{drv.label}</span>
                          <span className="whitespace-nowrap">
                            <span className="text-sky-400">{drv.longWeight >= 0 ? '+' : ''}{drv.longWeight.toFixed(3)}</span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400">{drv.gammaLongWeight >= 0 ? '+' : ''}{drv.gammaLongWeight.toFixed(3)}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-4 h-4 text-sky-400 shrink-0" />
            <h2 className="text-base font-semibold text-slate-100">學術理論與公開資料來源參考文獻</h2>
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
            <button type="button" onClick={() => setCitationFormat('apa')} className={`px-3 py-1 text-xs font-medium rounded cursor-pointer ${citationFormat === 'apa' ? 'bg-sky-500 text-slate-950' : 'text-slate-400'}`}>
              APA 7th
            </button>
            <button type="button" onClick={() => setCitationFormat('ieee')} className={`px-3 py-1 text-xs font-medium rounded cursor-pointer ${citationFormat === 'ieee' ? 'bg-sky-500 text-slate-950' : 'text-slate-400'}`}>
              IEEE
            </button>
          </div>
        </div>
        <div className="divide-y divide-slate-800/70">
          {ACADEMIC_CITATIONS.map((cit) => {
            const text = citationFormat === 'apa' ? cit.apa : cit.ieee;
            const isCopied = copiedId === cit.id;
            return (
              <div key={cit.id} className="px-6 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div className="space-y-1 max-w-4xl">
                  <div className="text-[11px] text-slate-400">{cit.category} · {cit.year}</div>
                  <p className="text-xs text-slate-200 leading-relaxed font-mono-tabular">{text}</p>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(cit.id, text)}
                  className="px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-300 hover:text-white inline-flex items-center gap-1.5 shrink-0 self-start cursor-pointer"
                >
                  {isCopied ? <><Check className="w-3.5 h-3.5 text-emerald-400" /> 已複製</> : <><Copy className="w-3.5 h-3.5" /> 複製引文</>}
                </button>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};

/* ============================================================================
 * 01. Read-Only Raw / Processed Data Inspector
 * ========================================================================== */
const PAGE_SIZE = 25;

export const ReadOnlyDataPipeline: React.FC<{
  universe: MarketUniverseResponse;
  experiment: RealExperimentResult;
  syncStatus: DataSyncStatus;
  availableSeriesCodes: string[];
}> = ({ universe, experiment, syncStatus, availableSeriesCodes }) => {
  const [scope, setScope] = useState<'timeseries_5y' | 'snapshot_1d'>('timeseries_5y');
  const [activeCode, setActiveCode] = useState(availableSeriesCodes.includes('2330') ? '2330' : (availableSeriesCodes[0] ?? '2330'));
  const [seriesDetail, setSeriesDetail] = useState<StockTimeSeriesDetail | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [splitFilter, setSplitFilter] = useState<'ALL' | SplitSegment>('ALL');
  const [seriesPage, setSeriesPage] = useState(1);
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);

  const seriesCacheRef = useRef<Map<string, StockTimeSeriesDetail>>(new Map());
  const availableSet = useMemo(() => new Set(availableSeriesCodes), [availableSeriesCodes]);

  useEffect(() => {
    if (scope !== 'timeseries_5y' || !activeCode) return;
    const cached = seriesCacheRef.current.get(activeCode);
    if (cached) {
      setSeriesDetail(cached);
      setSeriesError(null);
      return;
    }
    if (!availableSet.has(activeCode)) {
      setSeriesDetail(null);
      setSeriesError(`代號 ${activeCode} 未包含於本次靜態匯出的五年期序列中。`);
      return;
    }
    let cancelled = false;
    setSeriesLoading(true);
    setSeriesError(null);
    fetch(`./data/series/${encodeURIComponent(activeCode)}.json`)
      .then(async (res) => {
        if (!res.ok) throw new Error('無法載入靜態五年期序列');
        return (await res.json()) as StockTimeSeriesDetail;
      })
      .then((d) => {
        if (!cancelled) {
          seriesCacheRef.current.set(activeCode, d);
          setSeriesDetail(d);
          setSeriesPage(1);
          setSeriesLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSeriesError(err instanceof Error ? err.message : '載入失敗');
          setSeriesLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [scope, activeCode, availableSet]);

  const filteredSeriesRows = useMemo(() => {
    if (!seriesDetail) return [];
    const merged = seriesDetail.processedRows.map((p, idx) => ({ raw: seriesDetail.rawBars[idx], processed: p })).reverse();
    return splitFilter === 'ALL' ? merged : merged.filter((r) => r.processed.split === splitFilter);
  }, [seriesDetail, splitFilter]);

  const seriesTotalPages = Math.max(1, Math.ceil(filteredSeriesRows.length / PAGE_SIZE));
  const seriesPageRows = useMemo(
    () => filteredSeriesRows.slice((seriesPage - 1) * PAGE_SIZE, seriesPage * PAGE_SIZE),
    [filteredSeriesRows, seriesPage]
  );

  const filteredStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return universe.stocks.filter((s) => !q || s.code.toLowerCase().includes(q) || s.name.toLowerCase().includes(q));
  }, [universe.stocks, searchQuery]);

  const snapTotalPages = Math.max(1, Math.ceil(filteredStocks.length / PAGE_SIZE));
  const snapPageRows = useMemo(
    () => filteredStocks.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE),
    [filteredStocks, page]
  );

  const download5YCsv = () => {
    if (!seriesDetail) return;
    const headers = ['date', 'split', 'open', 'high', 'low', 'close', 'volume', 'ret1dPct', 'ret5dPct', 'ret20dPct', 'vol20dPct', 'ma20GapPct', 'rsi14', 'volumeRatio'];
    const rows = seriesDetail.processedRows.map((p, idx) => {
      const b = seriesDetail.rawBars[idx];
      return [p.date, p.split, b.open, b.high, b.low, b.close, b.volume, p.ret1dPct, p.ret5dPct, p.ret20dPct, p.vol20dPct, p.ma20GapPct, p.rsi14, p.volumeRatio].map(escapeCsvCell).join(',');
    });
    const blob = new Blob(['\uFEFF' + [headers.join(','), ...rows].join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${seriesDetail.code}-5Y-dataset.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">01. 原始資料（Raw）與處理後因果特徵（Processed）</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            已匯出 {availableSeriesCodes.length} 檔五年期序列與 {universe.meta.totalCount.toLocaleString()} 檔市場快照（純靜態檢視）
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
          <button type="button" onClick={() => setScope('timeseries_5y')} className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${scope === 'timeseries_5y' ? 'bg-sky-500 text-slate-950' : 'text-slate-400'}`}>
            五年期日線序列
          </button>
          <button type="button" onClick={() => setScope('snapshot_1d')} className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer ${scope === 'snapshot_1d' ? 'bg-sky-500 text-slate-950' : 'text-slate-400'}`}>
            全市場快照
          </button>
        </div>
      </section>

      {scope === 'timeseries_5y' ? (
        <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={activeCode}
                onChange={(e) => setActiveCode(e.target.value)}
                className="px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-200 font-mono-tabular"
              >
                {syncStatus.cachedCodes
                  .filter((c) => availableSet.has(c.code))
                  .map((c) => (
                    <option key={c.code} value={c.code}>
                      {c.code} {c.name} ({c.barCount} 日 · {c.market})
                    </option>
                  ))}
              </select>
              <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                {(['ALL', 'TRAIN', 'TEST', 'RESERVE'] as const).map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => {
                      setSplitFilter(sp);
                      setSeriesPage(1);
                    }}
                    className={`px-2 py-1 text-[11px] rounded cursor-pointer ${splitFilter === sp ? 'bg-slate-700 text-slate-50' : 'text-slate-400'}`}
                  >
                    {sp === 'ALL' ? '全部' : sp}
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={!seriesDetail}
                onClick={download5YCsv}
                className="px-3 py-1.5 text-xs bg-sky-500 text-slate-950 font-medium rounded-md hover:bg-sky-400 disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> 匯出 CSV
              </button>
            </div>
            <div className="flex items-center gap-2 text-xs text-slate-400 font-mono-tabular">
              <span>第 {seriesPage} / {seriesTotalPages} 頁</span>
              <button type="button" disabled={seriesPage <= 1} onClick={() => setSeriesPage((p) => Math.max(1, p - 1))} className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer">
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button type="button" disabled={seriesPage >= seriesTotalPages} onClick={() => setSeriesPage((p) => Math.min(seriesTotalPages, p + 1))} className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer">
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {seriesLoading ? (
            <div className="py-12 text-center text-xs text-slate-400">讀取序列中...</div>
          ) : seriesError ? (
            <div className="py-12 text-center text-xs text-slate-400">{seriesError}</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] font-medium">
                    <th className="py-2.5 px-3 text-slate-300">交易日</th>
                    <th className="py-2.5 px-2 text-slate-300">區間</th>
                    <th className="py-2.5 px-2 text-right text-amber-400">[Raw] Close</th>
                    <th className="py-2.5 px-2 text-right text-amber-400">[Raw] Volume</th>
                    <th className="py-2.5 px-2 text-right text-sky-400">1D報酬%</th>
                    <th className="py-2.5 px-2 text-right text-sky-400">20D波動</th>
                    <th className="py-2.5 px-3 text-right text-sky-400">RSI14 / 量比</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                  {seriesPageRows.map(({ raw, processed }) => (
                    <tr key={processed.date} className="hover:bg-[#161F30]/75">
                      <td className="py-2 px-3 text-slate-200">{raw.date}</td>
                      <td className={`py-2 px-2 font-semibold ${processed.split === 'TRAIN' ? 'text-sky-400' : processed.split === 'TEST' ? 'text-amber-400' : 'text-violet-400'}`}>
                        {processed.split}
                      </td>
                      <td className="py-2 px-2 text-right text-slate-100">{raw.close.toFixed(2)}</td>
                      <td className="py-2 px-2 text-right text-slate-400">{raw.volume.toLocaleString()}</td>
                      <td className={`py-2 px-2 text-right ${processed.ret1dPct >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                        {processed.ret1dPct >= 0 ? '+' : ''}{processed.ret1dPct.toFixed(2)}%
                      </td>
                      <td className="py-2 px-2 text-right text-slate-200">{processed.vol20dPct.toFixed(1)}%</td>
                      <td className="py-2 px-3 text-right text-slate-300">{processed.rsi14.toFixed(1)} / {processed.volumeRatio.toFixed(2)}x</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      ) : (
        <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setPage(1);
              }}
              placeholder="篩選代號/名稱..."
              className="w-48 px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-100"
            />
            <div className="flex items-center gap-2 text-xs text-slate-400 font-mono-tabular">
              <span>共 {filteredStocks.length.toLocaleString()} 檔 · 第 {page} / {snapTotalPages} 頁</span>
              <button type="button" disabled={page <= 1} onClick={() => setPage((p) => Math.max(1, p - 1))} className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer">
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button type="button" disabled={page >= snapTotalPages} onClick={() => setPage((p) => Math.min(snapTotalPages, p + 1))} className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer">
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                  <th className="py-2.5 px-4">個股</th>
                  <th className="py-2.5 px-3">市場 / 產業</th>
                  <th className="py-2.5 px-3 text-right">收盤價</th>
                  <th className="py-2.5 px-3 text-right">漲跌幅</th>
                  <th className="py-2.5 px-4 text-right">歸屬群組</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs">
                {snapPageRows.map((s) => (
                  <tr key={`${s.market}-${s.code}`} className="hover:bg-[#161F30]/75">
                    <td className="py-2 px-4 font-mono-tabular">
                      <span className="text-slate-100 font-semibold mr-1.5">{s.code}</span>
                      <span className="font-sans text-slate-300">{s.name}</span>
                    </td>
                    <td className="py-2 px-3 text-slate-300">{s.market} · {s.sector}</td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-200">{s.price.toFixed(2)}</td>
                    <td className={`py-2 px-3 text-right font-mono-tabular ${s.changePct >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                      {s.changePct >= 0 ? '+' : ''}{s.changePct.toFixed(2)}%
                    </td>
                    <td className="py-2 px-4 text-right text-slate-300">{CLUSTER_PROFILES[s.clusterId]?.shortLabel}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
