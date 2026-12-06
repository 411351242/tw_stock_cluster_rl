import React from 'react';
import { ArrowUpRight, ArrowDownRight, ChevronRight, RefreshCw } from 'lucide-react';
import {
  DataSyncStatus,
  MarketUniverseResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
} from '../shared/quantModel';

interface OverviewSectionProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  syncStatus: DataSyncStatus | null;
  loading: boolean;
  trainingBusy: boolean;
  onSelectClusterAndNavigate: (
    clusterId: number,
    targetTab: 'clustering-diag' | 'clustering' | 'rl-lab' | 'attribution' | 'cross-matrix' | 'backtest' | 'nlp-citations'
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
  const kCount = experiment?.config.clustering.k ?? experiment?.clusters.length ?? 6;

  const sharpeDelta = testC && testG ? testC.sharpeRatio - testG.sharpeRatio : 0;
  const dirAccDelta = testC && testG ? testC.directionalAccuracy - testG.directionalAccuracy : 0;
  const resRetDelta = resC && resG ? resC.cumulativeReturnPct - resG.cumulativeReturnPct : 0;

  return (
    <div className="space-y-8">
      {/* Research Hero Thesis Banner */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-6 lg:p-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-6 border-b border-slate-800/80">
          <div className="max-w-3xl space-y-3">
            <p className="text-xs font-medium tracking-wider text-sky-400">
              01. 量化實證研究報告 · K={kCount} 可調分群（Silhouette {experiment?.clusteringDiagnostics.avgSilhouette.toFixed(3) ?? '--'}）· 統一架構 {activeArch.shortName}
            </p>
            <h1 className="text-2xl lg:text-3xl font-semibold text-slate-50 leading-snug">
              在完全相同的強化學習架構下，依股價行為分群訓練 1～{kCount} 號模型能否超越全域 Gamma？
            </h1>
            <p className="text-sm lg:text-[15px] text-slate-300 leading-relaxed">
              系統從 TWSE 與 TPEx 取得全體上市櫃公司清單並排除掛牌日數不足之新企業，嚴格切分為「訓練集（{experiment?.config.trainPct ?? 60}%）／測試集（{experiment?.config.testPct ?? 25}%）／近期保留驗證集（{experiment?.config.reservePct ?? 15}%）」。分群參數與特徵權重可於訓練集自訂並檢驗 Elbow／Silhouette，Models 1～{kCount} 與 Gamma <strong className="text-slate-100">採用完全相同之 {activeArch.fullName}</strong>，並開放逐日決策歸因與四架構交叉因子檢定。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'clustering-diag')}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              設定分群參數與診斷
            </button>
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'attribution')}
              className="px-3.5 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              模型決策權重與逐日追蹤
            </button>
            <button
              type="button"
              onClick={() => onSelectClusterAndNavigate(0, 'cross-matrix')}
              className="px-3.5 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              4 架構交叉因子矩陣
            </button>
          </div>
        </div>

        {/* 4-Column Real Experiment KPI Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-6 pt-6">
          <div className="space-y-1.5">
            <p className="text-xs text-slate-400">五年期實盤訓練母體（已排除新股）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-slate-50 font-mono-tabular">
                {trainingBusy || (!experiment && loading)
                  ? '...'
                  : (experiment?.eligibleStockCount ?? 0).toLocaleString()}
              </span>
              <span className="text-xs text-slate-400 font-mono-tabular">
                檔合格 / 已快取 {syncStatus?.cachedCount ?? experiment?.totalCachedStocks ?? 0} 檔
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              上市櫃總清單 {universe?.meta.totalCount ?? syncStatus?.totalUniverse ?? 0} 檔 · 已排除新股 {experiment?.excludedStockCount ?? 0} 檔
            </p>
          </div>

          <div className="space-y-1.5 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">測試集夏普比率（1~6號 vs Gamma）</p>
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
              對照組 Gamma 測試集夏普：{testG ? testG.sharpeRatio.toFixed(2) : '--'}
            </p>
          </div>

          <div className="space-y-1.5 xl:border-l xl:border-slate-800/80 xl:pl-6">
            <p className="text-xs text-slate-400">測試集方向準確率對比</p>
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
              Gamma 準確率：{testG ? `${testG.directionalAccuracy.toFixed(1)}%` : '--'} · 期間 {experiment?.splitBoundaries.testDays ?? 0} 日
            </p>
          </div>

          <div className="space-y-1.5 sm:border-l sm:border-slate-800/80 sm:pl-6">
            <p className="text-xs text-slate-400">近期保留集累積報酬（1~6號 vs Gamma）</p>
            <div className="flex items-baseline gap-2.5">
              <span className="text-2xl font-semibold text-amber-400 font-mono-tabular">
                {resC ? `${resC.cumulativeReturnPct >= 0 ? '+' : ''}${resC.cumulativeReturnPct.toFixed(1)}%` : '--'}
              </span>
              <span
                className={`text-xs font-mono-tabular ${
                  resRetDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                超額 {resRetDelta >= 0 ? '+' : ''}
                {resRetDelta.toFixed(1)}%
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              Gamma 近期保留報酬：{resG ? `${resG.cumulativeReturnPct >= 0 ? '+' : ''}${resG.cumulativeReturnPct.toFixed(1)}%` : '--'}
            </p>
          </div>
        </div>
      </section>

      {/* Real Model 1-6 vs Gamma Matrix */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              真實訓練結果：1～{kCount} 號分群模型 vs. 全市場對照組 Gamma 模型
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              {experiment
                ? `訓練區間 ${experiment.splitBoundaries.trainStart}~${experiment.splitBoundaries.trainEnd} · 測試區間 ${experiment.splitBoundaries.testStart}~${experiment.splitBoundaries.testEnd} · 近期保留 ${experiment.splitBoundaries.reserveStart}~${experiment.splitBoundaries.reserveEnd}`
                : '正在載入真實五年期序列實驗結果...'}
            </p>
          </div>
          {trainingBusy && (
            <span className="inline-flex items-center gap-1.5 text-xs text-sky-400 whitespace-nowrap shrink-0">
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              真實訓練計算中...
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800/90 bg-[#0D131F] text-[11px] font-medium text-slate-400">
                <th className="py-3 px-4 whitespace-nowrap">模型與聚落（訓練集 K-Means）</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">成分股數</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">訓練集波動 / 動能</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">測試集夏普 (vs Gamma)</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">測試集報酬 (vs Gamma)</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">保留集夏普 (vs Gamma)</th>
                <th className="py-3 px-3 text-right whitespace-nowrap">測試準確率</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">檢視</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-xs">
              {(experiment?.clusters ?? []).map((c) => {
                const winTest = c.testMetrics.sharpeRatio >= c.gammaOnClusterTest.sharpeRatio;
                return (
                  <tr
                    key={c.clusterId}
                    className="hover:bg-[#161F30]/80 transition-colors"
                  >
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
                          <div className="text-[11px] text-slate-400 mt-0.5">
                            代表標的：{c.representativeStocks.slice(0, 4).map((r) => `${r.code} ${r.name}`).join('、')}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular text-slate-200 whitespace-nowrap">
                      {c.memberCount} 檔
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                      {c.centroid.annualVolPct.toFixed(1)}% / {c.centroid.momentum60dPct >= 0 ? '+' : ''}
                      {c.centroid.momentum60dPct.toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular whitespace-nowrap">
                      <span className={winTest ? 'text-sky-400 font-semibold' : 'text-slate-200'}>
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
                      <span className="text-sky-400 font-semibold">
                        {c.reserveMetrics.sharpeRatio.toFixed(2)}
                      </span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-amber-400/90">
                        {c.gammaOnClusterReserve.sharpeRatio.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right font-mono-tabular text-slate-200 whitespace-nowrap">
                      {c.testMetrics.directionalAccuracy.toFixed(1)}%
                      <span className="text-slate-500 ml-1">
                        ({c.gammaOnClusterTest.directionalAccuracy.toFixed(1)}%)
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => onSelectClusterAndNavigate(c.clusterId, 'backtest')}
                        className="inline-flex items-center gap-1 text-xs text-sky-400 hover:text-sky-300 transition-colors cursor-pointer"
                      >
                        對比曲線
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="px-6 py-2.5 border-t border-slate-800/80 bg-[#0D131F] text-[11px] text-slate-400 flex flex-wrap items-center justify-between gap-2">
          <span>統一演算法控制變因：1～{kCount} 號與 Gamma 皆採用 {activeArch.fullName}，權重凍結後於樣本外逐日回測。</span>
          <span>前值為 1～{kCount} 號分群模型，斜線後／括號內為對照組 Gamma 模型。</span>
        </div>
      </section>

      {/* Chronological Split Architecture & Leakage Prevention Explanation */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-100">
            實驗設計與嚴格零資料洩漏（Zero-Leakage）流程說明
          </h2>
          <div className="space-y-3 text-sm text-slate-300 leading-relaxed">
            <p>
              為確保分群結果與強化學習策略在未來盤勢的真實有效性，本平台將五年期日線嚴格依交易日曆劃分為三個不重疊時段：<strong className="text-slate-100">訓練集（約 2.5~3 年）</strong>用於計算標準化參數、執行自訂聚落分群（K={kCount}）並逐檔路徑更新 1～{kCount} 號與 Gamma 權重；<strong className="text-slate-100">測試集（約 1 年）</strong>用於樣本外評估；<strong className="text-slate-100">保留驗證集（最近 6 個月）</strong>則完全留存至最後驗證近期市場結構轉折。
            </p>
            <p>
              此外，任何交易歷史日數少於門檻（預設 750 交易日）之剛成立或新掛牌企業均在實驗前自動排除，避免短天期雜訊扭曲聚落中心或產生不對等時序比較。
            </p>
          </div>
        </div>

        <div className="lg:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-6 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <h2 className="text-base font-semibold text-slate-100">
              目前三段式時間軸切分狀態
            </h2>
            {experiment ? (
              <div className="space-y-2.5 text-xs font-mono-tabular">
                <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                  <div>
                    <div className="text-sky-400 font-sans font-medium">訓練集 (TRAIN · {experiment.config.trainPct}%)</div>
                    <div className="text-slate-400 mt-0.5">
                      {experiment.splitBoundaries.trainStart} → {experiment.splitBoundaries.trainEnd}
                    </div>
                  </div>
                  <span className="text-slate-200">{experiment.splitBoundaries.trainDays} 交易日</span>
                </div>
                <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                  <div>
                    <div className="text-amber-400 font-sans font-medium">測試集 (TEST · {experiment.config.testPct}%)</div>
                    <div className="text-slate-400 mt-0.5">
                      {experiment.splitBoundaries.testStart} → {experiment.splitBoundaries.testEnd}
                    </div>
                  </div>
                  <span className="text-slate-200">{experiment.splitBoundaries.testDays} 交易日</span>
                </div>
                <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between">
                  <div>
                    <div className="text-violet-400 font-sans font-medium">近期保留集 (RESERVE · {experiment.config.reservePct}%)</div>
                    <div className="text-slate-400 mt-0.5">
                      {experiment.splitBoundaries.reserveStart} → {experiment.splitBoundaries.reserveEnd}
                    </div>
                  </div>
                  <span className="text-slate-200">{experiment.splitBoundaries.reserveDays} 交易日</span>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400">正在計算時間軸邊界...</div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
