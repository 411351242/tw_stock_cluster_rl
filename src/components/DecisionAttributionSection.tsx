import React, { useEffect, useMemo, useState } from 'react';
import { RefreshCw, AlertCircle, Search } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ModelPolicySnapshot,
  RL_ARCHITECTURES,
  RL_STATE_FEATURES,
  RealExperimentResult,
  StockDayTraceRow,
  StockDecisionTraceResponse,
} from '../shared/quantModel';

interface DecisionAttributionSectionProps {
  experiment: RealExperimentResult | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
}

const ACTION_LABELS = ['防禦減碼 (-1)', '現金觀望 (0)', '多頭持倉 (+1)'];

function heatBg(val: number, maxAbs: number): string {
  const norm = Math.min(1, Math.abs(val) / Math.max(0.05, maxAbs));
  if (val >= 0) {
    return `rgba(56, 189, 248, ${(0.08 + norm * 0.42).toFixed(2)})`;
  }
  return `rgba(244, 63, 94, ${(0.08 + norm * 0.42).toFixed(2)})`;
}

function actionBadgeText(act: -1 | 0 | 1): { text: string; cls: string } {
  if (act === 1) return { text: '多頭 +1', cls: 'text-sky-400 font-semibold' };
  if (act === -1) return { text: '防禦 -1', cls: 'text-rose-400 font-semibold' };
  return { text: '觀望 0', cls: 'text-slate-400' };
}

export const DecisionAttributionSection: React.FC<DecisionAttributionSectionProps> = ({
  experiment,
  selectedClusterId,
  onSelectClusterId,
}) => {
  const [matrixMode, setMatrixMode] = useState<'side_by_side' | 'delta'>('side_by_side');
  const [splitWindow, setSplitWindow] = useState<'TEST' | 'RESERVE'>('TEST');
  const [stockFilter, setStockFilter] = useState('');
  const [selectedCode, setSelectedCode] = useState<string>('');
  const [traceData, setTraceData] = useState<StockDecisionTraceResponse | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);
  const [selectedDayIdx, setSelectedDayIdx] = useState<number>(0);

  const activeCluster =
    experiment?.clusters.find((c) => c.clusterId === selectedClusterId) ?? experiment?.clusters[0];
  const clusterSnap: ModelPolicySnapshot | undefined =
    experiment?.policySnapshots?.clusterModels.find((m) => m.clusterId === activeCluster?.clusterId) ??
    experiment?.policySnapshots?.clusterModels[0];
  const gammaSnap: ModelPolicySnapshot | undefined = experiment?.policySnapshots?.gammaModel;
  const activeArch = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;
  const activeAlgo = experiment
    ? CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm]
    : CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;

  const clusterStocks = useMemo(() => {
    const rows = (experiment?.stockResults ?? []).filter(
      (s) => s.clusterId === (activeCluster?.clusterId ?? 0)
    );
    const q = stockFilter.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter(
      (s) => s.code.toLowerCase().includes(q) || s.name.toLowerCase().includes(q)
    );
  }, [experiment?.stockResults, activeCluster?.clusterId, stockFilter]);

  useEffect(() => {
    if (!clusterStocks.length) return;
    if (!selectedCode || !clusterStocks.some((s) => s.code === selectedCode)) {
      setSelectedCode(clusterStocks[0].code);
    }
  }, [clusterStocks, selectedCode]);

  useEffect(() => {
    if (!selectedCode) return;
    let cancelled = false;
    setTraceLoading(true);
    setTraceError(null);

    fetch(`/api/rl/trace/${encodeURIComponent(selectedCode)}?split=${splitWindow}`)
      .then(async (res) => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '無法取得逐日決策追蹤');
        return data as StockDecisionTraceResponse;
      })
      .then((data) => {
        if (!cancelled) {
          setTraceData(data);
          // Default highlight the day with highest absolute return or non-zero action
          const activeIdx = data.rows.findIndex((r) => r.clusterAction !== r.gammaAction);
          setSelectedDayIdx(activeIdx >= 0 ? activeIdx : 0);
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
  }, [selectedCode, splitWindow, experiment?.runId]);

  const maxHeatAbs = useMemo(() => {
    if (!clusterSnap || !gammaSnap) return 0.5;
    const allVals = [
      ...clusterSnap.actionWeights.flat(),
      ...gammaSnap.actionWeights.flat(),
    ].map((v) => Math.abs(v));
    return Math.max(0.15, ...allVals);
  }, [clusterSnap, gammaSnap]);

  const selectedDay: StockDayTraceRow | null = traceData?.rows[selectedDayIdx] ?? null;

  if (!experiment || !clusterSnap || !gammaSnap) {
    return (
      <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-8 text-center text-xs text-slate-400">
        正在載入強化學習凍結權重與狀態歸因資料...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Cluster Switcher */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div>
            <p className="text-xs font-medium text-sky-400">
              05. 因子 B 策略歸因與逐日追蹤（分群獨立訓練模型 vs. 未分群之對照模型）
            </p>
            <h2 className="text-lg font-semibold text-slate-50 mt-0.5">
              8 維狀態權重熱力圖與個股逐日決策推演
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              因子 A：{activeAlgo.label} (K={experiment.config.clustering.k}) · 因子 C：{activeArch.shortName} · 訓練集凍結權重
            </p>
          </div>

          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
            <button
              type="button"
              onClick={() => setMatrixMode('side_by_side')}
              className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer whitespace-nowrap ${
                matrixMode === 'side_by_side'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              並列權重矩陣
            </button>
            <button
              type="button"
              onClick={() => setMatrixMode('delta')}
              className={`px-3 py-1.5 text-xs font-medium rounded cursor-pointer whitespace-nowrap ${
                matrixMode === 'delta'
                  ? 'bg-amber-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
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
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                  activeCluster?.clusterId === c.clusterId
                    ? 'bg-[#161F30] text-slate-50 border-sky-500'
                    : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                }`}
              >
                <span
                  className="w-2 h-2 rounded-xs shrink-0"
                  style={{ backgroundColor: c.color }}
                />
                {c.modelName} ({c.memberCount} 檔)
              </button>
            ))}
          </div>

          <div className="text-xs font-mono-tabular text-slate-300">
            測試期動作分佈（{clusterSnap.modelName}）：
            <span className="text-sky-400 ml-1.5">多頭 {clusterSnap.avgActionFreqPct.long}%</span>
            <span className="text-slate-500 mx-1.5">·</span>
            <span className="text-slate-300">觀望 {clusterSnap.avgActionFreqPct.cash}%</span>
            <span className="text-slate-500 mx-1.5">·</span>
            <span className="text-rose-400">防禦 {clusterSnap.avgActionFreqPct.defensive}%</span>
          </div>
        </div>
      </section>

      {/* Weight Heatmap Matrix & LMS Return Predictor */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-8 border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-100">
              {matrixMode === 'side_by_side'
                ? `${clusterSnap.modelName} 動作權重矩陣（對比右側未分群之對照模型）`
                : `決策權重差異矩陣：${clusterSnap.modelName} − 未分群之對照模型（揭示分群專精訊號）`}
            </h3>
            <span className="text-[11px] text-slate-400">
              藍底正值＝促進該動作 · 紅底負值＝抑制該動作
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                  <th className="py-2.5 px-4">8 維標準化狀態特徵</th>
                  {matrixMode === 'side_by_side' ? (
                    <>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 減碼(-1)</th>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 觀望(0)</th>
                      <th className="py-2.5 px-2 text-right text-sky-400">分群: 多頭(+1)</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 border-l border-slate-800">
                        未分群: 減碼
                      </th>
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
                  const c0 = clusterSnap.actionWeights[0][j] ?? 0;
                  const c1 = clusterSnap.actionWeights[1][j] ?? 0;
                  const c2 = clusterSnap.actionWeights[2][j] ?? 0;
                  const g0 = gammaSnap.actionWeights[0][j] ?? 0;
                  const g1 = gammaSnap.actionWeights[1][j] ?? 0;
                  const g2 = gammaSnap.actionWeights[2][j] ?? 0;

                  return (
                    <tr key={feat.key} className="hover:bg-[#161F30]/40">
                      <td className="py-2 px-4 font-sans">
                        <div className="text-slate-100 font-medium">{feat.label}</div>
                        <div className="text-[10px] text-slate-400">{feat.description}</div>
                      </td>

                      {matrixMode === 'side_by_side' ? (
                        <>
                          {[c0, c1, c2].map((val, idx) => (
                            <td
                              key={`c-${idx}`}
                              className="py-2 px-2 text-right text-slate-100"
                              style={{ backgroundColor: heatBg(val, maxHeatAbs) }}
                            >
                              {val >= 0 ? '+' : ''}
                              {val.toFixed(3)}
                            </td>
                          ))}
                          {[g0, g1, g2].map((val, idx) => (
                            <td
                              key={`g-${idx}`}
                              className={`py-2 px-2 text-right text-slate-200 ${
                                idx === 0 ? 'border-l border-slate-800' : ''
                              }`}
                              style={{ backgroundColor: heatBg(val, maxHeatAbs) }}
                            >
                              {val >= 0 ? '+' : ''}
                              {val.toFixed(3)}
                            </td>
                          ))}
                        </>
                      ) : (
                        [c0 - g0, c1 - g1, c2 - g2].map((diff, idx) => (
                          <td
                            key={`d-${idx}`}
                            className="py-2 px-3 text-right text-slate-100 font-semibold"
                            style={{ backgroundColor: heatBg(diff, maxHeatAbs) }}
                          >
                            {diff >= 0 ? '+' : ''}
                            {diff.toFixed(3)}
                          </td>
                        ))
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: LMS Next-Day Return Weights Comparison */}
        <div className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="border-b border-slate-800/80 pb-3">
              <h3 className="text-sm font-semibold text-slate-100">
                次日報酬率預測權重（LMS Linear Value）
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                比較 {clusterSnap.modelName}（藍）與未分群之對照模型（琥珀）對明日漲跌幅的因子靈敏度
              </p>
            </div>

            <div className="space-y-3">
              {RL_STATE_FEATURES.slice(1).map((feat) => {
                const cW = clusterSnap.lmsReturnWeights[feat.index] ?? 0;
                const gW = gammaSnap.lmsReturnWeights[feat.index] ?? 0;
                const scale = Math.max(
                  0.25,
                  ...clusterSnap.lmsReturnWeights.slice(1).map(Math.abs),
                  ...gammaSnap.lmsReturnWeights.slice(1).map(Math.abs)
                );
                return (
                  <div key={feat.key} className="space-y-1 text-xs">
                    <div className="flex justify-between">
                      <span className="text-slate-300">{feat.shortLabel}</span>
                      <span className="font-mono-tabular">
                        <span className="text-sky-400">
                          {cW >= 0 ? '+' : ''}
                          {cW.toFixed(3)}
                        </span>
                        <span className="text-slate-500 mx-1">/</span>
                        <span className="text-amber-400">
                          {gW >= 0 ? '+' : ''}
                          {gW.toFixed(3)}
                        </span>
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1 h-2 bg-[#090D16] rounded overflow-hidden p-0.5">
                      <div className="flex justify-end">
                        <div
                          className={`h-full rounded-xs ${cW < 0 ? 'bg-rose-400' : 'bg-sky-400'}`}
                          style={{
                            width: `${Math.min(100, (Math.abs(cW) / scale) * 100)}%`,
                          }}
                        />
                      </div>
                      <div className="flex justify-start">
                        <div
                          className={`h-full rounded-xs ${gW < 0 ? 'bg-amber-600' : 'bg-amber-400'}`}
                          style={{
                            width: `${Math.min(100, (Math.abs(gW) / scale) * 100)}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="p-3 bg-[#0D131F] border border-slate-800 rounded text-[11px] text-slate-400">
            異質混合導致未分群之對照模型因子權重相互抵銷；分群獨立訓練模型保留同質群組的主導非對稱權重。
          </div>
        </div>
      </section>

      {/* Bottom: Individual Stock Day-by-Day Decision Trace & Feature Waterfall */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              個股樣本外逐日決策追蹤表（Daily State → Q/Policy Scores → Action → PnL）
            </h3>
            <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
              {traceData
                ? `${traceData.code} ${traceData.name}（${traceData.modelName}） · 區間 ${traceData.splitDateRange} · ${traceData.modelName} 累積 ${
                    traceData.clusterCumRetPct >= 0 ? '+' : ''
                  }${traceData.clusterCumRetPct.toFixed(2)}% vs. 未分群對照 ${
                    traceData.gammaCumRetPct >= 0 ? '+' : ''
                  }${traceData.gammaCumRetPct.toFixed(2)}%`
                : '選擇群內個股即可展開逐日決策紀錄...'}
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
                className="w-full pl-7 pr-2 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
              />
            </div>

            <select
              value={selectedCode}
              onChange={(e) => setSelectedCode(e.target.value)}
              className="px-2.5 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100 font-mono-tabular focus:outline-none focus:border-sky-500"
            >
              {clusterStocks.slice(0, 120).map((s) => (
                <option key={s.code} value={s.code}>
                  {s.code} {s.name} (超額 {s.outperformanceTestPct >= 0 ? '+' : ''}
                  {s.outperformanceTestPct.toFixed(1)}%)
                </option>
              ))}
            </select>

            <div className="flex items-center gap-1 p-0.5 bg-[#090D16] border border-slate-800 rounded">
              <button
                type="button"
                onClick={() => setSplitWindow('TEST')}
                className={`px-2.5 py-1 text-xs rounded cursor-pointer ${
                  splitWindow === 'TEST'
                    ? 'bg-sky-500 text-slate-950 font-medium'
                    : 'text-slate-400'
                }`}
              >
                測試集
              </button>
              <button
                type="button"
                onClick={() => setSplitWindow('RESERVE')}
                className={`px-2.5 py-1 text-xs rounded cursor-pointer ${
                  splitWindow === 'RESERVE'
                    ? 'bg-violet-500 text-slate-950 font-medium'
                    : 'text-slate-400'
                }`}
              >
                近期保留集
              </button>
            </div>
          </div>
        </div>

        {traceError && (
          <div className="p-4 text-xs text-rose-300 flex items-center gap-2 bg-rose-950/30">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{traceError}</span>
          </div>
        )}

        {traceLoading ? (
          <div className="p-8 text-center text-xs text-slate-400 inline-flex items-center justify-center w-full gap-2">
            <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
            正在逐日推演凍結權重策略軌跡...
          </div>
        ) : traceData && traceData.rows.length > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-12">
            {/* Daily Trace Table */}
            <div className="lg:col-span-8 overflow-y-auto max-h-[420px] border-b lg:border-b-0 lg:border-r border-slate-800/80">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-[#0D131F] border-b border-slate-800 text-[11px] text-slate-400">
                  <tr>
                    <th className="py-2.5 px-3">交易日</th>
                    <th className="py-2.5 px-2 text-right">收盤 / 次日%</th>
                    <th className="py-2.5 px-2 text-right">RSI14 / 月乖離</th>
                    <th className="py-2.5 px-2 text-center">{traceData.modelName}動作</th>
                    <th className="py-2.5 px-2 text-center">未分群對照動作</th>
                    <th className="py-2.5 px-2 text-right">當日淨損益</th>
                    <th className="py-2.5 px-3 text-right">累積淨值 (分群/未分群)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                  {traceData.rows.map((row, idx) => {
                    const cBadge = actionBadgeText(row.clusterAction);
                    const gBadge = actionBadgeText(row.gammaAction);
                    const isSel = selectedDayIdx === idx;
                    return (
                      <tr
                        key={row.date}
                        onClick={() => setSelectedDayIdx(idx)}
                        className={`cursor-pointer transition-colors ${
                          isSel ? 'bg-[#161F30]' : 'hover:bg-[#161F30]/50'
                        }`}
                      >
                        <td className="py-2 px-3 text-slate-300 whitespace-nowrap">{row.date}</td>
                        <td className="py-2 px-2 text-right whitespace-nowrap">
                          <span className="text-slate-100">{row.close.toFixed(2)}</span>
                          <span
                            className={`ml-1.5 ${
                              row.nextRet1dPct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                            }`}
                          >
                            {row.nextRet1dPct >= 0 ? '+' : ''}
                            {row.nextRet1dPct.toFixed(2)}%
                          </span>
                        </td>
                        <td className="py-2 px-2 text-right text-slate-300 whitespace-nowrap">
                          {row.rsi14.toFixed(0)} / {row.ma20GapPct >= 0 ? '+' : ''}
                          {row.ma20GapPct.toFixed(1)}%
                        </td>
                        <td className={`py-2 px-2 text-center font-sans whitespace-nowrap ${cBadge.cls}`}>
                          {cBadge.text}
                        </td>
                        <td className={`py-2 px-2 text-center font-sans whitespace-nowrap ${gBadge.cls}`}>
                          {gBadge.text}
                        </td>
                        <td
                          className={`py-2 px-2 text-right whitespace-nowrap ${
                            row.clusterDailyRetPct >= 0 ? 'text-sky-400' : 'text-rose-400'
                          }`}
                        >
                          {row.clusterDailyRetPct >= 0 ? '+' : ''}
                          {row.clusterDailyRetPct.toFixed(2)}%
                        </td>
                        <td className="py-2 px-3 text-right whitespace-nowrap">
                          <span className="text-sky-400 font-semibold">
                            {row.clusterEquity.toFixed(1)}
                          </span>
                          <span className="text-slate-500 mx-1">/</span>
                          <span className="text-amber-400">{row.gammaEquity.toFixed(1)}</span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Right: Single-Day Decision Decomposition Waterfall */}
            <div className="lg:col-span-4 p-5 bg-[#0D131F] space-y-4">
              {selectedDay ? (
                <>
                  <div className="border-b border-slate-800 pb-3 space-y-1">
                    <div className="text-[11px] font-mono-tabular text-sky-400">
                      單日決策解剖 · {selectedDay.date}
                    </div>
                    <div className="text-sm font-semibold text-slate-100">
                      {selectedDay.decisionSummary}
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono-tabular">
                      換手成本 {selectedDay.clusterTurnoverBps} bps · 次日實際漲跌{' '}
                      {selectedDay.nextRet1dPct >= 0 ? '+' : ''}
                      {selectedDay.nextRet1dPct.toFixed(2)}%
                    </div>
                  </div>

                  {/* Action Scores Comparison */}
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-slate-200">
                      三動作評分對比（{activeArch.id === 'ACTOR_CRITIC_PPO' ? 'Softmax 策略機率' : '預測 Q 值'}）
                    </div>
                    <div className="space-y-1.5 text-[11px] font-mono-tabular">
                      {ACTION_LABELS.map((lbl, idx) => (
                        <div
                          key={lbl}
                          className="flex items-center justify-between px-2.5 py-1.5 bg-[#111827] border border-slate-800 rounded"
                        >
                          <span className="font-sans text-slate-300">{lbl}</span>
                          <div>
                            <span className="text-sky-400 font-semibold">
                              {selectedDay.clusterScores[idx].toFixed(3)}
                            </span>
                            <span className="text-slate-500 mx-1.5">/</span>
                            <span className="text-amber-400">
                              未分群對照 {selectedDay.gammaScores[idx].toFixed(3)}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* 8-Feature Contribution Breakdown (w * phi) */}
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-slate-200">
                      當日特徵貢獻拆解 (權重 w × 標準化狀態 φ)
                    </div>
                    <div className="space-y-2">
                      {RL_STATE_FEATURES.map((feat) => {
                        const contrib = selectedDay.clusterFeatureContrib[feat.index] ?? 0;
                        const phiVal = selectedDay.standardizedState[feat.index] ?? 0;
                        const maxAbsC = Math.max(
                          0.1,
                          ...selectedDay.clusterFeatureContrib.map(Math.abs)
                        );
                        return (
                          <div key={feat.key} className="space-y-0.5 text-[11px]">
                            <div className="flex justify-between">
                              <span className="text-slate-300">
                                {feat.shortLabel}{' '}
                                <span className="text-slate-500 font-mono-tabular">
                                  (φ={phiVal >= 0 ? '+' : ''}
                                  {phiVal.toFixed(2)})
                                </span>
                              </span>
                              <span
                                className={`font-mono-tabular font-semibold ${
                                  contrib >= 0 ? 'text-sky-400' : 'text-rose-400'
                                }`}
                              >
                                {contrib >= 0 ? '+' : ''}
                                {contrib.toFixed(3)}
                              </span>
                            </div>
                            <div className="h-1.5 bg-[#090D16] rounded overflow-hidden">
                              <div
                                className={`h-full rounded ${
                                  contrib >= 0 ? 'bg-sky-500' : 'bg-rose-500'
                                }`}
                                style={{
                                  width: `${Math.min(100, (Math.abs(contrib) / maxAbsC) * 100)}%`,
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </>
              ) : (
                <div className="text-xs text-slate-400">點選左側任一交易日檢視當日決策拆解。</div>
              )}
            </div>
          </div>
        ) : (
          <div className="p-8 text-center text-xs text-slate-400">查無該區間的逐日追蹤資料。</div>
        )}
      </section>
    </div>
  );
};
