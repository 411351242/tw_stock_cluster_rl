import React, { useMemo, useState } from 'react';
import { Grid, Play, RefreshCw, AlertCircle, CheckCircle2 } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  CrossFactorJobStatus,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RealExperimentResult,
} from '../shared/quantModel';
import { buildSingleArchAnovaFromStockResults } from '../shared/anovaStats';
import { AnovaAnalysisPanel } from './AnovaAnalysisPanel';

interface CrossFactorMatrixSectionProps {
  experiment: RealExperimentResult | null;
  clusteringConfig: ClusteringConfig;
  crossJob: CrossFactorJobStatus | null;
  onStartCrossMatrix: (passesPerArch: number) => Promise<void>;
  onSelectClusterAndNavigate: (clusterId: number, tab: 'nlp-citations') => void;
}

type MatrixMetric =
  | 'sharpe'
  | 'alpha_sharpe'
  | 'test_return'
  | 'reserve_return'
  | 'dir_acc'
  | 'rmse';

const ARCH_ORDER: RLArchitectureId[] = [
  'TD_Q_LEARNING',
  'DOUBLE_Q_LEARNING',
  'SARSA_ON_POLICY',
  'ACTOR_CRITIC_PPO',
];

export const CrossFactorMatrixSection: React.FC<CrossFactorMatrixSectionProps> = ({
  experiment,
  clusteringConfig,
  crossJob,
  onStartCrossMatrix,
  onSelectClusterAndNavigate,
}) => {
  const [passesPerArch, setPassesPerArch] = useState<number>(6);
  const [metric, setMetric] = useState<MatrixMetric>('alpha_sharpe');

  const matrix = crossJob?.result ?? null;
  const isRunning = Boolean(crossJob?.running);
  const pctDone = crossJob
    ? Math.round((crossJob.completedCount / Math.max(1, crossJob.totalCount)) * 100)
    : 0;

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
  const hasLegacyMatrixWithoutAnova = Boolean(matrix && !matrix.anova);

  const cellMap = useMemo(() => {
    const map = new Map<string, (typeof matrix extends null ? never : NonNullable<typeof matrix>['cells'][number])>();
    for (const c of matrix?.cells ?? []) {
      map.set(`${c.clusterId}_${c.rlArchitecture}`, c);
    }
    return map;
  }, [matrix]);

  const clusterIds = useMemo(() => {
    if (!matrix) return [];
    return matrix.bestFitByCluster.map((b) => b.clusterId);
  }, [matrix]);

  const getCellMetricValue = (
    cell: NonNullable<typeof matrix>['cells'][number]
  ): { val: number; display: string; sub: string; positiveIsGood: boolean } => {
    switch (metric) {
      case 'sharpe':
        return {
          val: cell.clusterTestSharpe,
          display: cell.clusterTestSharpe.toFixed(2),
          sub: `未分群對照 ${cell.gammaTestSharpe.toFixed(2)}`,
          positiveIsGood: cell.clusterTestSharpe >= 0,
        };
      case 'alpha_sharpe':
        return {
          val: cell.sharpeAlpha,
          display: `${cell.sharpeAlpha >= 0 ? '+' : ''}${cell.sharpeAlpha.toFixed(2)}`,
          sub: `${cell.clusterTestSharpe.toFixed(2)} vs ${cell.gammaTestSharpe.toFixed(2)}`,
          positiveIsGood: cell.sharpeAlpha >= 0,
        };
      case 'test_return':
        return {
          val: cell.clusterTestReturnPct,
          display: `${cell.clusterTestReturnPct >= 0 ? '+' : ''}${cell.clusterTestReturnPct.toFixed(1)}%`,
          sub: `Δ ${cell.returnAlphaPct >= 0 ? '+' : ''}${cell.returnAlphaPct.toFixed(1)}%`,
          positiveIsGood: cell.clusterTestReturnPct >= 0,
        };
      case 'reserve_return':
        return {
          val: cell.clusterReserveReturnPct,
          display: `${cell.clusterReserveReturnPct >= 0 ? '+' : ''}${cell.clusterReserveReturnPct.toFixed(1)}%`,
          sub: `Δ ${cell.reserveAlphaPct >= 0 ? '+' : ''}${cell.reserveAlphaPct.toFixed(1)}%`,
          positiveIsGood: cell.clusterReserveReturnPct >= 0,
        };
      case 'dir_acc':
        return {
          val: cell.clusterTestDirAcc,
          display: `${cell.clusterTestDirAcc.toFixed(1)}%`,
          sub: `未分群對照 ${cell.gammaTestDirAcc.toFixed(1)}%`,
          positiveIsGood: cell.clusterTestDirAcc >= cell.gammaTestDirAcc,
        };
      case 'rmse':
        return {
          val: -cell.clusterTestRmse,
          display: `${cell.clusterTestRmse.toFixed(3)}%`,
          sub: `未分群對照 ${cell.gammaTestRmse.toFixed(3)}%`,
          positiveIsGood: cell.clusterTestRmse <= cell.gammaTestRmse,
        };
    }
  };

  return (
    <div className="space-y-6">
      {/* Control Banner */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <p className="text-xs font-medium text-sky-400">
              07. 三因子實證交叉檢定與 ANOVA：鎖定因子 A × 對照因子 B (H₁) × 交叉因子 C (4 RL 架構)
            </p>
            <h2 className="text-lg font-semibold text-slate-50">
              4 種強化學習架構 × K 群組實證矩陣（評估不同群組之架構適配與 H₁ 分群超額效益 Δ）
            </h2>
            <p className="text-xs text-slate-400 font-mono-tabular">
              因子 A（鎖定）：{CLUSTERING_ALGORITHMS[clusteringConfig.algorithm].label} · K={clusteringConfig.k} · 動能 {clusteringConfig.momentumWindowDays}D ｜ 同步實測因子 C 四架構並計算 H₁ = 分群獨立訓練模型 − 未分群之對照模型
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <div className="flex items-center gap-2 bg-[#090D16] border border-slate-800 rounded-md px-3 py-1.5 text-xs">
              <span className="text-slate-400">每架構迭代</span>
              <select
                value={passesPerArch}
                disabled={isRunning}
                onChange={(e) => setPassesPerArch(Number(e.target.value))}
                className="bg-transparent text-sky-400 font-mono-tabular font-semibold focus:outline-none cursor-pointer"
              >
                <option value={4}>4 輪 (快速基準)</option>
                <option value={6}>6 輪 (標準平衡)</option>
                <option value={8}>8 輪 (深度收斂)</option>
              </select>
            </div>

            <button
              type="button"
              disabled={isRunning}
              onClick={() => onStartCrossMatrix(passesPerArch)}
              className="px-4 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 transition-colors inline-flex items-center gap-2 whitespace-nowrap cursor-pointer"
            >
              {isRunning ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  交叉實驗計算中 ({crossJob?.completedCount ?? 0}/{crossJob?.totalCount ?? 4})
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  一鍵執行「4 架構 × {clusteringConfig.k} 群」交叉矩陣
                </>
              )}
            </button>
          </div>
        </div>

        {/* Live Progress Bar when Cross-Factor Job is Running */}
        {isRunning && crossJob && (
          <div className="p-3.5 bg-[#0D131F] border border-slate-800 rounded-md space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-sky-400 font-medium">
                正在依序訓練統一架構：
                {crossJob.currentArch ? RL_ARCHITECTURES[crossJob.currentArch].fullName : '初始化中'}
              </span>
              <span className="font-mono-tabular text-slate-300">
                已完成 {crossJob.completedCount} / {crossJob.totalCount} 套架構（{pctDone}%）
              </span>
            </div>
            <div className="w-full h-2 bg-[#090D16] rounded-full overflow-hidden border border-slate-800">
              <div
                className="h-full bg-sky-500 transition-all duration-300"
                style={{ width: `${Math.max(8, pctDone)}%` }}
              />
            </div>
          </div>
        )}

        {crossJob?.error && (
          <div className="p-3 bg-rose-950/40 border border-rose-900/70 rounded text-xs text-rose-300 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{crossJob.error}</span>
          </div>
        )}
      </section>

      {!matrix ? (
        <div className="space-y-6">
          <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-10 text-center space-y-3">
            <Grid className="w-8 h-8 text-sky-400 mx-auto" />
            <h3 className="text-base font-semibold text-slate-100">
              尚未執行 4 種 RL 架構交叉因子實驗
            </h3>
            <p className="text-xs text-slate-400 max-w-xl mx-auto font-mono-tabular">
              鎖定 {experiment?.eligibleStockCount ?? '全體合格'} 檔樣本與因子 A 分群（K={clusteringConfig.k}），依序實測 TD(0)、Double Q、Expected SARSA 與 Actor-Critic PPO 之 H₁ 超額表現。
            </p>
          </section>

          {activeAnovaReport && (
            <AnovaAnalysisPanel
              report={activeAnovaReport}
              isThreeWay={false}
              hasLegacyMatrixWithoutAnova={false}
            />
          )}
        </div>
      ) : (
        <>
          {/* Two-Way ANOVA / Interaction KPI Strip */}
          <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">全矩陣平均分群超額效益 ΔSharpe</div>
              <div
                className={`text-2xl font-semibold font-mono-tabular ${
                  matrix.interactionStats.avgClusteringAlpha >= 0 ? 'text-sky-400' : 'text-rose-400'
                }`}
              >
                {matrix.interactionStats.avgClusteringAlpha >= 0 ? '+' : ''}
                {matrix.interactionStats.avgClusteringAlpha.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                跨 4 架構 × {matrix.clusteringConfig.k} 群均值 · 耗時 {(matrix.totalDurationMs / 1000).toFixed(1)} 秒
              </div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">群組間夏普極差 (Cluster Spread)</div>
              <div className="text-2xl font-semibold font-mono-tabular text-slate-100">
                {matrix.interactionStats.clusterMainEffectRange.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-400">
                不同行為群組間的夏普變異幅度
              </div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">架構因子極差 (Arch Spread)</div>
              <div className="text-2xl font-semibold font-mono-tabular text-amber-400">
                {matrix.interactionStats.archMainEffectRange.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-400">
                4 種統一 RL 架構間整體夏普差距
              </div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">最佳群組 × 架構配對與交互增益</div>
              <div className="text-lg font-semibold text-emerald-400">
                {matrix.interactionStats.bestPairClusterName} × {matrix.interactionStats.bestPairArchName}
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                測試夏普 {matrix.interactionStats.bestPairSharpe.toFixed(2)} · 交互增益 +
                {matrix.interactionStats.maxInteractionGain.toFixed(2)}
              </div>
            </div>
          </section>

          {/* 2D Heatmap Matrix Table */}
          <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-slate-100">
                  因子 B（H₁ 對比）× 因子 C（4 種 RL 架構）熱力矩陣
                </h3>
                <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
                  因子 A（鎖定）：{CLUSTERING_ALGORITHMS[matrix.clusteringConfig.algorithm].label} (K={matrix.clusteringConfig.k}) · 訓練 {matrix.splitBoundaries.trainStart}~{matrix.splitBoundaries.trainEnd} · 測試 {matrix.splitBoundaries.testStart}~{matrix.splitBoundaries.testEnd} · 每架構 {matrix.passesPerArch} 輪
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
                    className={`px-2.5 py-1 text-[11px] rounded cursor-pointer whitespace-nowrap ${
                      metric === opt.id
                        ? 'bg-sky-500 text-slate-950 font-medium'
                        : 'text-slate-400 hover:text-slate-200'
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
                        <div>{RL_ARCHITECTURES[archId].shortName}</div>
                        <div className="text-[10px] text-slate-500 font-normal">
                          {RL_ARCHITECTURES[archId].paradigm.split(' ')[0]}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
                  {clusterIds.map((cid) => {
                    const fitRow = matrix.bestFitByCluster.find((b) => b.clusterId === cid);
                    return (
                      <tr key={cid} className="hover:bg-[#161F30]/40">
                        <td className="py-3 px-4 font-sans">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-xs shrink-0"
                              style={{ backgroundColor: fitRow?.color ?? '#38BDF8' }}
                            />
                            <div>
                              <div className="text-slate-100 font-medium">
                                {fitRow?.modelName} · {fitRow?.clusterLabel}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                {fitRow?.memberCount ?? 0} 檔 · 最適：{fitRow?.bestArchName}
                              </div>
                            </div>
                          </div>
                        </td>
                        {ARCH_ORDER.map((archId) => {
                          const cell = cellMap.get(`${cid}_${archId}`);
                          if (!cell) {
                            return (
                              <td key={archId} className="py-3 px-3 text-right text-slate-500">
                                --
                              </td>
                            );
                          }
                          const info = getCellMetricValue(cell);
                          const isBestArch = fitRow?.bestArchId === archId;
                          const tint = info.positiveIsGood
                            ? 'rgba(56, 189, 248, 0.14)'
                            : 'rgba(244, 63, 94, 0.12)';
                          return (
                            <td
                              key={archId}
                              className={`py-2.5 px-3 text-right border-l border-slate-800/50 ${
                                isBestArch ? 'ring-1 ring-inset ring-sky-500/60' : ''
                              }`}
                              style={{ backgroundColor: tint }}
                            >
                              <div
                                className={`text-sm font-semibold ${
                                  info.positiveIsGood ? 'text-sky-300' : 'text-rose-300'
                                }`}
                              >
                                {info.display}
                              </div>
                              <div className="text-[10px] text-slate-400 mt-0.5">{info.sub}</div>
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}

                  {/* Overall Weighted Row */}
                  <tr className="bg-[#0D131F] border-t-2 border-slate-700 font-semibold">
                    <td className="py-3 px-4 font-sans text-slate-100">
                      全市場加權總體對比（群組 1～{clusteringConfig.k} 模型 vs. 未分群之對照模型）
                    </td>
                    {ARCH_ORDER.map((archId) => {
                      const sum = matrix.archSummaries.find((s) => s.rlArchitecture === archId);
                      if (!sum) return <td key={archId} />;
                      const alphaS = sum.overallClusterTestSharpe - sum.overallGammaTestSharpe;
                      return (
                        <td key={archId} className="py-3 px-3 text-right border-l border-slate-800">
                          <div className="text-sky-400">
                            {sum.overallClusterTestSharpe.toFixed(2)} vs{' '}
                            <span className="text-amber-400">
                              {sum.overallGammaTestSharpe.toFixed(2)}
                            </span>
                          </div>
                          <div className="text-[10px] text-slate-400 mt-0.5">
                            ΔSharpe {alphaS >= 0 ? '+' : ''}
                            {alphaS.toFixed(2)} · 勝群 {sum.clusterWinCount}/{clusteringConfig.k}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          {/* Best Architecture Per Cluster & Arch Summaries */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-800/80">
                <h3 className="text-sm font-semibold text-slate-100">
                  各群組最適強化學習架構配對結論（Regime × Architecture Fit）
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                      <th className="py-2.5 px-4">群組</th>
                      <th className="py-2.5 px-3">最適 RL 架構</th>
                      <th className="py-2.5 px-3 text-right">最高夏普 (分群 / 未分群)</th>
                      <th className="py-2.5 px-3 text-right">跨架構極差</th>
                      <th className="py-2.5 px-4 text-right">專論</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 text-xs font-mono-tabular">
                    {matrix.bestFitByCluster.map((b) => (
                      <tr key={b.clusterId} className="hover:bg-[#161F30]/60">
                        <td className="py-2.5 px-4 font-sans text-slate-100">
                          {b.modelName} · {b.clusterLabel}
                        </td>
                        <td className="py-2.5 px-3 font-sans text-sky-400 font-medium inline-flex items-center gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          {b.bestArchName}
                        </td>
                        <td className="py-2.5 px-3 text-right">
                          <span className="text-sky-400 font-semibold">{b.bestTestSharpe.toFixed(2)}</span>
                          <span className="text-slate-500 mx-1">/</span>
                          <span className="text-amber-400">{b.gammaBestSharpe.toFixed(2)}</span>
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-300">
                          {b.sharpeSpreadAcrossArchs.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-4 text-right font-sans">
                          <button
                            type="button"
                            onClick={() => onSelectClusterAndNavigate(b.clusterId, 'nlp-citations')}
                            className="text-sky-400 hover:text-sky-300 cursor-pointer"
                          >
                            閱讀歸納 →
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lg:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
              <div className="border-b border-slate-800/80 pb-3">
                <h3 className="text-sm font-semibold text-slate-100">
                  4 種架構總體實證對照摘要
                </h3>
              </div>
              <div className="space-y-3">
                {matrix.archSummaries.map((s) => (
                  <div
                    key={s.rlArchitecture}
                    className="p-3 bg-[#0D131F] border border-slate-800 rounded-md space-y-1.5 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-100">{s.shortName}</span>
                      <span className="font-mono-tabular text-sky-400">
                        勝出 {s.clusterWinCount}/{clusteringConfig.k} 群
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-[11px] font-mono-tabular text-slate-300">
                      <div>
                        <span className="text-slate-500 block">測試夏普 (分群/未分群)</span>
                        {s.overallClusterTestSharpe.toFixed(2)} / {s.overallGammaTestSharpe.toFixed(2)}
                      </div>
                      <div>
                        <span className="text-slate-500 block">保留報酬 (分群/未分群)</span>
                        {s.overallClusterReserveReturnPct.toFixed(1)}% /{' '}
                        {s.overallGammaReserveReturnPct.toFixed(1)}%
                      </div>
                      <div>
                        <span className="text-slate-500 block">測試準確率</span>
                        {s.overallClusterDirAcc.toFixed(1)}%
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* Type-III Factorial ANOVA & Per-Cluster H1 Significance Panel */}
          <AnovaAnalysisPanel
            report={activeAnovaReport}
            isThreeWay={isThreeWayAnova}
            hasLegacyMatrixWithoutAnova={hasLegacyMatrixWithoutAnova}
            onRerunCrossMatrix={() => onStartCrossMatrix(passesPerArch)}
            rerunBusy={isRunning}
          />
        </>
      )}
    </div>
  );
};
