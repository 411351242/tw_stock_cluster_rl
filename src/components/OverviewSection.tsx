import React from 'react';
import { ArrowUpRight, ArrowDownRight, ChevronRight, RefreshCw } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  DataSyncStatus,
  MarketUniverseResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
  evaluateH1Verdict,
} from '../shared/quantModel';

interface OverviewSectionProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  syncStatus: DataSyncStatus | null;
  loading: boolean;
  trainingBusy: boolean;
  onSelectClusterAndNavigate: (
    clusterId: number,
    targetTab:
      | 'clustering-diag'
      | 'clustering'
      | 'rl-lab'
      | 'attribution'
      | 'cross-matrix'
      | 'backtest'
      | 'nlp-citations'
  ) => void;
}

export const OverviewSection: React.FC<OverviewSectionProps> = ({
  universe,
  experiment,
  syncStatus,
  loading,
  trainingBusy,
  onSelectClusterAndNavigate,
}) => {
  const testC = experiment?.overallClusterRLTest;
  const testG = experiment?.overallGammaTest;
  const resC = experiment?.overallClusterRLReserve;
  const resG = experiment?.overallGammaReserve;

  const activeArch = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;
  const activeAlgo = experiment
    ? CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm]
    : CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;
  const kCount = experiment?.config.clustering.k ?? experiment?.clusters.length ?? 6;

  const h1Test = testC && testG ? evaluateH1Verdict(testC, testG) : null;
  const h1Reserve = resC && resG ? evaluateH1Verdict(resC, resG) : null;

  const winTestCount = (experiment?.clusters ?? []).filter(
    (c) => c.testMetrics.sharpeRatio > c.gammaOnClusterTest.sharpeRatio
  ).length;
  const winReserveCount = (experiment?.clusters ?? []).filter(
    (c) => c.reserveMetrics.sharpeRatio > c.gammaOnClusterReserve.sharpeRatio
  ).length;

  const sharpeDelta = h1Test?.sharpeDelta ?? 0;
  const dirAccDelta = h1Test?.accDelta ?? 0;
  const resRetDelta = h1Reserve?.returnDelta ?? 0;

  return (
    <div className="space-y-6">
      {/* Research Hero & 3-Factor Specification */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-5 border-b border-slate-800/80">
          <div className="max-w-3xl space-y-2.5">
            <p className="text-xs font-medium tracking-wider text-sky-400">
              08. 三因子實證研究總覽與總結 · 因子 A ({activeAlgo.label} · K={kCount}) × 因子 B (分群獨立訓練 vs. 未分群對照) × 因子 C ({activeArch.shortName})
            </p>
            <h1 className="text-xl lg:text-2xl font-semibold text-slate-50 leading-snug">
              H₁ 假說檢定：相同 RL 架構下，依股價行為分群訓練群組 1～{kCount} 模型能否勝過未分群之對照模型？
            </h1>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400 font-mono-tabular">
              <span>因子 A 分群：{activeAlgo.label} (Silhouette {experiment?.clusteringDiagnostics.avgSilhouette.toFixed(3) ?? '--'})</span>
              <span aria-hidden="true">·</span>
              <span>因子 B 對照：分群獨立訓練模型（群組 1～{kCount} 模型）vs. 未分群之對照模型</span>
              <span aria-hidden="true">·</span>
              <span>因子 C 架構：{activeArch.shortName} ({activeArch.citationRef})</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'clustering-diag')}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              調整因子 A 分群
            </button>
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'attribution')}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              策略歸因與逐日追蹤
            </button>
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'cross-matrix')}
              className="px-3.5 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              因子 C 四架構矩陣
            </button>
          </div>
        </div>

        {/* H1 Hypothesis Testing Verdict Strip */}
        <div className="py-4 border-b border-slate-800/80 grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">測試集實證判決 (TEST · {experiment?.splitBoundaries.testDays ?? 0} 日)</div>
              <div
                className={`text-sm font-semibold ${
                  h1Test?.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Test?.status === 'rejected'
                    ? 'text-rose-400'
                    : 'text-amber-400'
                }`}
              >
                {h1Test ? h1Test.label : '計算中...'}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-sky-400 font-semibold">{winTestCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {sharpeDelta >= 0 ? '+' : ''}{sharpeDelta.toFixed(2)} · ΔReturn{' '}
                {h1Test ? `${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(1)}%` : '--'}
              </div>
            </div>
          </div>

          <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-0.5">
              <div className="text-[11px] text-slate-400">近期保留集實證判決 (RESERVE · {experiment?.splitBoundaries.reserveDays ?? 0} 日)</div>
              <div
                className={`text-sm font-semibold ${
                  h1Reserve?.status === 'supported'
                    ? 'text-emerald-400'
                    : h1Reserve?.status === 'rejected'
                    ? 'text-rose-400'
                    : 'text-amber-400'
                }`}
              >
                {h1Reserve ? h1Reserve.label : '計算中...'}
              </div>
            </div>
            <div className="text-right font-mono-tabular text-xs space-y-0.5">
              <div className="text-slate-200">
                夏普勝出 <span className="text-violet-400 font-semibold">{winReserveCount}/{kCount} 群</span>
              </div>
              <div className="text-slate-400 text-[11px]">
                ΔSharpe {h1Reserve ? `${h1Reserve.sharpeDelta >= 0 ? '+' : ''}${h1Reserve.sharpeDelta.toFixed(2)}` : '--'} · ΔReturn{' '}
                {resRetDelta >= 0 ? '+' : ''}{resRetDelta.toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        {/* 4-Column Real Experiment KPI Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-6 pt-5">
          <div className="space-y-1.5">
            <p className="text-xs text-slate-400">五年期實盤訓練母體（已排除新股）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {trainingBusy || (!experiment && loading)
                  ? '...'
                  : (experiment?.eligibleStockCount ?? 0).toLocaleString()}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                檔合格 / 快取 {syncStatus?.cachedCount ?? experiment?.totalCachedStocks ?? 0} 檔
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              上市櫃 {universe?.meta.totalCount ?? syncStatus?.totalUniverse ?? 0} 檔 · 已排除 {experiment?.excludedStockCount ?? 0} 檔
            </p>
          </div>

          <div className="space-y-1.5 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">測試集夏普比率（分群模型 vs. 未分群對照）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-sky-400 font-mono-tabular">
                {testC ? testC.sharpeRatio.toFixed(2) : '--'}
              </span>
              <span
                className={`text-xs font-mono-tabular inline-flex items-center ${
                  sharpeDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {sharpeDelta >= 0 ? (
                  <ArrowUpRight className="w-3.5 h-3.5 mr-0.5" />
                ) : (
                  <ArrowDownRight className="w-3.5 h-3.5 mr-0.5" />
                )}
                {sharpeDelta >= 0 ? '+' : ''}
                {sharpeDelta.toFixed(2)}
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              未分群對照夏普：{testG ? testG.sharpeRatio.toFixed(2) : '--'}
            </p>
          </div>

          <div className="space-y-1.5 xl:border-l xl:border-slate-800/80 xl:pl-6">
            <p className="text-xs text-slate-400">測試集方向準確率（分群模型 vs. 未分群對照）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {testC ? `${testC.directionalAccuracy.toFixed(1)}%` : '--'}
              </span>
              <span
                className={`text-xs font-mono-tabular ${
                  dirAccDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {dirAccDelta >= 0 ? '+' : ''}
                {dirAccDelta.toFixed(2)} pp
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              未分群對照準確率：{testG ? `${testG.directionalAccuracy.toFixed(1)}%` : '--'} · RMSE 差{' '}
              {h1Test ? `${h1Test.rmseReduction >= 0 ? '-' : '+'}${Math.abs(h1Test.rmseReduction).toFixed(3)}%` : '--'}
            </p>
          </div>

          <div className="space-y-1.5 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">近期保留集累積報酬（分群模型 vs. 未分群對照）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-amber-400 font-mono-tabular">
                {resC ? `${resC.cumulativeReturnPct >= 0 ? '+' : ''}${resC.cumulativeReturnPct.toFixed(1)}%` : '--'}
              </span>
              <span
                className={`text-xs font-mono-tabular ${
                  resRetDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                Δ {resRetDelta >= 0 ? '+' : ''}
                {resRetDelta.toFixed(1)}%
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              未分群對照保留報酬：{resG ? `${resG.cumulativeReturnPct >= 0 ? '+' : ''}${resG.cumulativeReturnPct.toFixed(1)}%` : '--'}
            </p>
          </div>
        </div>
      </section>

      {/* Per-Cluster H1 Verdict Table */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              各群組 H₁ 檢定明細：分群獨立訓練模型（群組 1～{kCount} 模型）vs. 未分群之對照模型
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              {experiment
                ? `因子 A：${activeAlgo.label} (K=${kCount}) · 因子 C：${activeArch.shortName} · 斜線前為分群獨立訓練模型，後為未分群之對照模型`
                : '正在載入真實五年期序列實驗結果...'}
            </p>
          </div>
          {trainingBusy && (
            <span className="inline-flex items-center gap-1.5 text-xs text-sky-400 whitespace-nowrap shrink-0">
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              訓練計算中...
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800/90 bg-[#0D131F] text-[11px] font-medium text-slate-400">
                <th className="py-3 px-4 whitespace-nowrap">群組模型（{activeAlgo.label}）</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">個股數</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">波動 / 動能</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">測試夏普 (分群 / 未分群)</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">測試報酬 (分群 / 未分群)</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">保留夏普 (分群 / 未分群)</th>
                <th className="py-3 px-3 text-center whitespace-nowrap">測試集 H₁ 判決</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">檢視</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-xs">
              {(experiment?.clusters ?? []).map((c) => {
                const v = evaluateH1Verdict(c.testMetrics, c.gammaOnClusterTest);
                return (
                  <tr key={c.clusterId} className="hover:bg-[#161F30]/80 transition-colors">
                    <td className="py-3 px-4">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="w-2.5 h-2.5 rounded-sm shrink-0"
                          style={{ backgroundColor: c.color }}
                          aria-hidden="true"
                        />
                        <div>
                          <div className="font-medium text-slate-100">
                            {c.modelName} · {c.label}
                          </div>
                          <div className="text-[11px] text-slate-400 mt-0.5 font-mono-tabular">
                            {c.representativeStocks.slice(0, 4).map((r) => `${r.code} ${r.name}`).join(' · ')}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular text-slate-200 whitespace-nowrap">
                      {c.memberCount}
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                      {c.centroid.annualVolPct.toFixed(1)}% / {c.centroid.momentum60dPct >= 0 ? '+' : ''}
                      {c.centroid.momentum60dPct.toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular whitespace-nowrap">
                      <span className={v.sharpeDelta >= 0 ? 'text-sky-400 font-semibold' : 'text-slate-200'}>
                        {c.testMetrics.sharpeRatio.toFixed(2)}
                      </span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-amber-400/90">
                        {c.gammaOnClusterTest.sharpeRatio.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular whitespace-nowrap">
                      <span
                        className={
                          c.testMetrics.cumulativeReturnPct >= 0
                            ? 'text-rose-400 font-medium'
                            : 'text-emerald-400 font-medium'
                        }
                      >
                        {c.testMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                        {c.testMetrics.cumulativeReturnPct.toFixed(1)}%
                      </span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-slate-400">
                        {c.gammaOnClusterTest.cumulativeReturnPct >= 0 ? '+' : ''}
                        {c.gammaOnClusterTest.cumulativeReturnPct.toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular whitespace-nowrap">
                      <span className="text-violet-400 font-semibold">
                        {c.reserveMetrics.sharpeRatio.toFixed(2)}
                      </span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-amber-400/90">
                        {c.gammaOnClusterReserve.sharpeRatio.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-center font-mono-tabular whitespace-nowrap">
                      <span
                        className={
                          v.status === 'supported'
                            ? 'text-emerald-400 font-medium'
                            : v.status === 'rejected'
                            ? 'text-rose-400 font-medium'
                            : 'text-amber-400 font-medium'
                        }
                      >
                        {v.shortLabel} ({v.sharpeDelta >= 0 ? '+' : ''}
                        {v.sharpeDelta.toFixed(2)})
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => onSelectClusterAndNavigate(c.clusterId, 'backtest')}
                        className="inline-flex items-center gap-1 text-xs text-sky-400 hover:text-sky-300 transition-colors cursor-pointer"
                      >
                        回測對比
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Compact Visual Zero-Leakage Chronological Timeline Bar */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">
            零資料洩漏三段時間軸與樣本過濾門檻（&ge; {experiment?.config.minTradingDays ?? 750} 交易日）
          </h2>
          <span className="text-xs text-slate-400 font-mono-tabular">
            合格納入 {experiment?.eligibleStockCount ?? 0} 檔 · 已排除新股 {experiment?.excludedStockCount ?? 0} 檔
          </span>
        </div>

        {experiment ? (
          <>
            <div className="w-full h-2.5 rounded overflow-hidden flex border border-slate-800 bg-[#090D16]">
              <div className="bg-sky-500 h-full" style={{ width: `${experiment.config.trainPct}%` }} />
              <div className="bg-amber-500 h-full" style={{ width: `${experiment.config.testPct}%` }} />
              <div className="bg-violet-500 h-full" style={{ width: `${experiment.config.reservePct}%` }} />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs font-mono-tabular">
              <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                <div>
                  <div className="text-sky-400 font-sans font-medium">TRAIN ({experiment.config.trainPct}%) · 分群與訓練</div>
                  <div className="text-slate-400 mt-0.5">
                    {experiment.splitBoundaries.trainStart} → {experiment.splitBoundaries.trainEnd}
                  </div>
                </div>
                <span className="text-slate-200">{experiment.splitBoundaries.trainDays} 日</span>
              </div>

              <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                <div>
                  <div className="text-amber-400 font-sans font-medium">TEST ({experiment.config.testPct}%) · 凍結權重驗證</div>
                  <div className="text-slate-400 mt-0.5">
                    {experiment.splitBoundaries.testStart} → {experiment.splitBoundaries.testEnd}
                  </div>
                </div>
                <span className="text-slate-200">{experiment.splitBoundaries.testDays} 日</span>
              </div>

              <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                <div>
                  <div className="text-violet-400 font-sans font-medium">RESERVE ({experiment.config.reservePct}%) · 近期轉折複驗</div>
                  <div className="text-slate-400 mt-0.5">
                    {experiment.splitBoundaries.reserveStart} → {experiment.splitBoundaries.reserveEnd}
                  </div>
                </div>
                <span className="text-slate-200">{experiment.splitBoundaries.reserveDays} 日</span>
              </div>
            </div>
          </>
        ) : (
          <div className="text-xs text-slate-400">正在計算時間軸邊界...</div>
        )}
      </section>
    </div>
  );
};
