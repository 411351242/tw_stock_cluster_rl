import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  RL_ARCHITECTURES,
  RealExperimentResult,
  evaluateH1Verdict,
} from '../shared/quantModel';

interface BacktestComparisonProps {
  experiment: RealExperimentResult | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
}

type EvalWindow = 'TEST' | 'RESERVE';

export const BacktestComparison: React.FC<BacktestComparisonProps> = ({
  experiment,
  selectedClusterId,
  onSelectClusterId,
}) => {
  const [evalWindow, setEvalWindow] = useState<EvalWindow>('TEST');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [stockSearch, setStockSearch] = useState('');

  const activeCluster =
    experiment?.clusters.find((c) => c.clusterId === selectedClusterId) ??
    experiment?.clusters[0];
  const activeArch = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;
  const activeAlgo = experiment
    ? CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm]
    : CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;

  const seriesData = useMemo(() => {
    if (!activeCluster) return null;
    const dates = evalWindow === 'TEST' ? activeCluster.testDates : activeCluster.reserveDates;
    const cEq =
      evalWindow === 'TEST' ? activeCluster.testEquityCurve : activeCluster.reserveEquityCurve;
    const gEq =
      evalWindow === 'TEST'
        ? activeCluster.gammaTestEquityCurve
        : activeCluster.gammaReserveEquityCurve;
    const cMetrics =
      evalWindow === 'TEST' ? activeCluster.testMetrics : activeCluster.reserveMetrics;
    const gMetrics =
      evalWindow === 'TEST'
        ? activeCluster.gammaOnClusterTest
        : activeCluster.gammaOnClusterReserve;

    return { dates, cEq, gEq, cMetrics, gMetrics };
  }, [activeCluster, evalWindow]);

  const equitySvg = useMemo(() => {
    if (!seriesData || seriesData.cEq.length === 0) return null;
    const W = 820;
    const H = 270;
    const pad = { l: 56, r: 20, t: 20, b: 30 };
    const { cEq, gEq, dates } = seriesData;
    const allVals = [100, ...cEq, ...gEq];
    const minV = Math.min(...allVals) * 0.98;
    const maxV = Math.max(...allVals) * 1.02;
    const span = Math.max(1, maxV - minV);

    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, cEq.length - 1)) * (W - pad.l - pad.r);
    const yAt = (val: number) =>
      H - pad.b - ((val - minV) / span) * (H - pad.t - pad.b);

    const cPath = cEq
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');
    const gPath = gEq
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = minV + span * t;
      return { val, y: yAt(val) };
    });

    return {
      W,
      H,
      pad,
      cPath,
      gPath,
      yTicks,
      xAt,
      yAt,
      baseY: yAt(100),
      startDate: dates[0] ?? '',
      endDate: dates[dates.length - 1] ?? '',
    };
  }, [seriesData]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!equitySvg || !seriesData || seriesData.cEq.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * equitySvg.W;
    const ratio = (relX - equitySvg.pad.l) / (equitySvg.W - equitySvg.pad.l - equitySvg.pad.r);
    const idx = Math.round(Math.max(0, Math.min(seriesData.cEq.length - 1, ratio * (seriesData.cEq.length - 1))));
    setHoverIdx(idx);
  };

  const filteredStockResults = useMemo(() => {
    const rows = experiment?.stockResults ?? [];
    const q = stockSearch.trim().toLowerCase();
    return rows.filter((r) => {
      if (r.clusterId !== selectedClusterId) return false;
      if (q && !r.code.toLowerCase().includes(q) && !r.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [experiment, selectedClusterId, stockSearch]);

  if (!experiment || !activeCluster || !seriesData) {
    return (
      <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-8 text-center text-xs text-slate-400">
        正在計算真實訓練集與測試集對照結果...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Window & Cluster Header */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 flex flex-col xl:flex-row xl:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            06. 因子 B 樣本外凍結驗證（群組 1～{experiment.config.clustering.k} 模型 vs. 未分群之對照模型）
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
            因子 A：{activeAlgo.label} (K={experiment.config.clustering.k}) · 因子 C：{activeArch.shortName} ·{' '}
            {evalWindow === 'TEST'
              ? `TEST：${experiment.splitBoundaries.testStart}~${experiment.splitBoundaries.testEnd} (${experiment.splitBoundaries.testDays}日)`
              : `RESERVE：${experiment.splitBoundaries.reserveStart}~${experiment.splitBoundaries.reserveEnd} (${experiment.splitBoundaries.reserveDays}日)`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            <button
              type="button"
              onClick={() => {
                setEvalWindow('TEST');
                setHoverIdx(null);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                evalWindow === 'TEST'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              測試集 ({experiment.splitBoundaries.testStart} ~ {experiment.splitBoundaries.testEnd})
            </button>
            <button
              type="button"
              onClick={() => {
                setEvalWindow('RESERVE');
                setHoverIdx(null);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                evalWindow === 'RESERVE'
                  ? 'bg-violet-500 text-slate-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              保留集 ({experiment.splitBoundaries.reserveStart} ~ {experiment.splitBoundaries.reserveEnd})
            </button>
          </div>
        </div>
      </section>

      {/* Cluster Switcher & Frozen Equity Curve */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
          <div className="flex flex-wrap items-center gap-1.5">
            {experiment.clusters.map((c) => (
              <button
                key={c.clusterId}
                type="button"
                onClick={() => {
                  onSelectClusterId(c.clusterId);
                  setHoverIdx(null);
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                  selectedClusterId === c.clusterId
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

          <div className="flex flex-wrap items-center gap-5 text-xs font-mono-tabular">
            <div>
              <span className="text-slate-400 mr-1.5">{activeCluster.modelName} 累積報酬:</span>
              <span className="text-sky-400 font-semibold">
                {seriesData.cMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                {seriesData.cMetrics.cumulativeReturnPct.toFixed(2)}%
              </span>
            </div>
            <div>
              <span className="text-slate-400 mr-1.5">未分群之對照模型:</span>
              <span className="text-amber-400">
                {seriesData.gMetrics.cumulativeReturnPct >= 0 ? '+' : ''}
                {seriesData.gMetrics.cumulativeReturnPct.toFixed(2)}%
              </span>
            </div>
          </div>
        </div>

        {/* Active Cluster H1 Hypothesis Verdict Strip */}
        {(() => {
          const h1 = evaluateH1Verdict(seriesData.cMetrics, seriesData.gMetrics);
          return (
            <div className="bg-[#0D131F] border border-slate-800 rounded-md px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono-tabular">
              <div className="flex items-center gap-3">
                <span className="font-sans text-slate-400">
                  {activeCluster.modelName}（{evalWindow === 'TEST' ? '測試集' : '保留集'}）H₁ 檢定：
                </span>
                <span
                  className={`font-sans font-semibold ${
                    h1.status === 'supported'
                      ? 'text-emerald-400'
                      : h1.status === 'rejected'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                  }`}
                >
                  {h1.label}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-300">
                <span>
                  ΔSharpe{' '}
                  <strong className={h1.sharpeDelta >= 0 ? 'text-sky-400' : 'text-rose-400'}>
                    {h1.sharpeDelta >= 0 ? '+' : ''}
                    {h1.sharpeDelta.toFixed(2)}
                  </strong>
                </span>
                <span>
                  ΔReturn{' '}
                  <strong className={h1.returnDelta >= 0 ? 'text-sky-400' : 'text-rose-400'}>
                    {h1.returnDelta >= 0 ? '+' : ''}
                    {h1.returnDelta.toFixed(2)}%
                  </strong>
                </span>
                <span>
                  ΔAcc{' '}
                  <strong className={h1.accDelta >= 0 ? 'text-sky-400' : 'text-rose-400'}>
                    {h1.accDelta >= 0 ? '+' : ''}
                    {h1.accDelta.toFixed(1)} pp
                  </strong>
                </span>
                <span>
                  ΔRMSE{' '}
                  <strong className={h1.rmseReduction >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    {h1.rmseReduction >= 0 ? '-' : '+'}
                    {Math.abs(h1.rmseReduction).toFixed(3)}%
                  </strong>
                </span>
              </div>
            </div>
          );
        })()}

        {/* Equity Curve SVG */}
        {equitySvg && (
          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
            <svg
              viewBox={`0 0 ${equitySvg.W} ${equitySvg.H}`}
              onMouseMove={handleMouseMove}
              onMouseLeave={() => setHoverIdx(null)}
              className="w-full h-[260px] cursor-crosshair"
            >
              {equitySvg.yTicks.map((t, i) => (
                <g key={i}>
                  <line
                    x1={equitySvg.pad.l}
                    y1={t.y}
                    x2={equitySvg.W - equitySvg.pad.r}
                    y2={t.y}
                    stroke="rgba(148,163,184,0.1)"
                  />
                  <text
                    x={equitySvg.pad.l - 8}
                    y={t.y + 3}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="10"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {t.val.toFixed(1)}
                  </text>
                </g>
              ))}
              <line
                x1={equitySvg.pad.l}
                y1={equitySvg.baseY}
                x2={equitySvg.W - equitySvg.pad.r}
                y2={equitySvg.baseY}
                stroke="rgba(148,163,184,0.3)"
                strokeDasharray="3 3"
              />
              <path d={equitySvg.gPath} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
              <path d={equitySvg.cPath} fill="none" stroke="#38BDF8" strokeWidth="2.5" />

              {hoverIdx !== null && seriesData.cEq[hoverIdx] != null && (
                <g>
                  <line
                    x1={equitySvg.xAt(hoverIdx)}
                    y1={equitySvg.pad.t}
                    x2={equitySvg.xAt(hoverIdx)}
                    y2={equitySvg.H - equitySvg.pad.b}
                    stroke="rgba(56, 189, 248, 0.45)"
                  />
                  <circle
                    cx={equitySvg.xAt(hoverIdx)}
                    cy={equitySvg.yAt(seriesData.cEq[hoverIdx])}
                    r="4"
                    fill="#38BDF8"
                  />
                  <circle
                    cx={equitySvg.xAt(hoverIdx)}
                    cy={equitySvg.yAt(seriesData.gEq[hoverIdx])}
                    r="3.5"
                    fill="#F59E0B"
                  />
                </g>
              )}

              <text
                x={equitySvg.pad.l}
                y={equitySvg.H - 8}
                fill="#64748B"
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                {equitySvg.startDate}
              </text>
              <text
                x={equitySvg.W - equitySvg.pad.r}
                y={equitySvg.H - 8}
                textAnchor="end"
                fill="#64748B"
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                {equitySvg.endDate}
              </text>
            </svg>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-800/70 text-[11px]">
              <div className="flex items-center gap-5">
                <span className="inline-flex items-center gap-1.5 text-sky-400">
                  <span className="w-3 h-0.5 bg-sky-400 inline-block" /> {activeCluster.modelName}（凍結權重等權重投組，基期=100）
                </span>
                <span className="inline-flex items-center gap-1.5 text-amber-400">
                  <span className="w-3 h-0.5 bg-amber-400 inline-block" /> 未分群之對照模型（同群組個股對照）
                </span>
              </div>
              {hoverIdx !== null && seriesData.dates[hoverIdx] && (
                <div className="font-mono-tabular text-slate-200">
                  {seriesData.dates[hoverIdx]} · {activeCluster.modelName}: {seriesData.cEq[hoverIdx].toFixed(2)} · 未分群對照: {seriesData.gEq[hoverIdx].toFixed(2)}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Metric Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            {
              label: '年化報酬率',
              cVal: `${seriesData.cMetrics.annualReturnPct.toFixed(1)}%`,
              gVal: `${seriesData.gMetrics.annualReturnPct.toFixed(1)}%`,
            },
            {
              label: '夏普比率',
              cVal: seriesData.cMetrics.sharpeRatio.toFixed(2),
              gVal: seriesData.gMetrics.sharpeRatio.toFixed(2),
            },
            {
              label: '最大回撤 (MDD)',
              cVal: `${seriesData.cMetrics.maxDrawdownPct.toFixed(1)}%`,
              gVal: `${seriesData.gMetrics.maxDrawdownPct.toFixed(1)}%`,
            },
            {
              label: '次日報酬 RMSE (%)',
              cVal: `${seriesData.cMetrics.rmsePct.toFixed(3)}%`,
              gVal: `${seriesData.gMetrics.rmsePct.toFixed(3)}%`,
            },
            {
              label: '方向準確率',
              cVal: `${seriesData.cMetrics.directionalAccuracy.toFixed(1)}%`,
              gVal: `${seriesData.gMetrics.directionalAccuracy.toFixed(1)}%`,
            },
            {
              label: '交易勝率',
              cVal: `${seriesData.cMetrics.winRatePct.toFixed(1)}%`,
              gVal: `${seriesData.gMetrics.winRatePct.toFixed(1)}%`,
            },
          ].map((m) => (
            <div key={m.label} className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-1">
              <div className="text-[11px] text-slate-400">{m.label}</div>
              <div className="text-base font-semibold font-mono-tabular text-sky-400">{m.cVal}</div>
              <div className="text-[11px] font-mono-tabular text-amber-400/90">未分群對照：{m.gVal}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Cross-Cluster Comparison Bars */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              群組 1～{experiment.config.clustering.k} 模型 vs. 未分群之對照模型：夏普比率實測對比（{evalWindow === 'TEST' ? '測試集' : '保留集'}）
            </h3>
          </div>
          <div className="space-y-3">
            {experiment.clusters.map((c) => {
              const cm = evalWindow === 'TEST' ? c.testMetrics : c.reserveMetrics;
              const gm = evalWindow === 'TEST' ? c.gammaOnClusterTest : c.gammaOnClusterReserve;
              const maxS = Math.max(2.0, ...experiment.clusters.map((x) => Math.max(Math.abs(x.testMetrics.sharpeRatio), Math.abs(x.reserveMetrics.sharpeRatio))));
              return (
                <div key={c.clusterId} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-200">{c.modelName} · {c.label}</span>
                    <span className="font-mono-tabular">
                      <span className="text-sky-400 font-semibold">{cm.sharpeRatio.toFixed(2)}</span>
                      <span className="text-slate-500 mx-1">/</span>
                      <span className="text-amber-400">{gm.sharpeRatio.toFixed(2)}</span>
                    </span>
                  </div>
                  <div className="space-y-1">
                    <div className="h-2 bg-[#090D16] rounded overflow-hidden">
                      <div
                        className="h-full bg-sky-500 rounded"
                        style={{ width: `${Math.max(4, Math.min(100, (Math.max(0, cm.sharpeRatio) / maxS) * 100))}%` }}
                      />
                    </div>
                    <div className="h-1.5 bg-[#090D16] rounded overflow-hidden">
                      <div
                        className="h-full bg-amber-500/80 rounded"
                        style={{ width: `${Math.max(4, Math.min(100, (Math.max(0, gm.sharpeRatio) / maxS) * 100))}%` }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Per-Stock Out-of-Sample Verification Table */}
        <div className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-slate-800/80 flex items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-slate-100">
              {activeCluster.modelName} 群內個股樣本外驗證明細
            </h3>
            <div className="relative w-44">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={stockSearch}
                onChange={(e) => setStockSearch(e.target.value)}
                placeholder="搜尋代號/股名..."
                className="w-full pl-7 pr-2.5 py-1 text-xs bg-[#090D16] border border-slate-700 rounded text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
              />
            </div>
          </div>
          <div className="overflow-y-auto max-h-[280px]">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#0D131F] border-b border-slate-800 text-[11px] text-slate-400">
                <tr>
                  <th className="py-2 px-3">代號 / 名稱</th>
                  <th className="py-2 px-2 text-right">{activeCluster.modelName} 報酬</th>
                  <th className="py-2 px-2 text-right">未分群對照報酬</th>
                  <th className="py-2 px-3 text-right">超額效益 Δ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                {filteredStockResults.map((row) => {
                  const cRet = evalWindow === 'TEST' ? row.testClusterReturnPct : row.reserveClusterReturnPct;
                  const gRet = evalWindow === 'TEST' ? row.testGammaReturnPct : row.reserveGammaReturnPct;
                  const diff = Number((cRet - gRet).toFixed(2));
                  return (
                    <tr key={row.code} className="hover:bg-[#161F30]/70">
                      <td className="py-2 px-3 whitespace-nowrap">
                        <span className="text-slate-100 font-semibold mr-1.5">{row.code}</span>
                        <span className="font-sans text-slate-300">{row.name}</span>
                      </td>
                      <td className={`py-2 px-2 text-right ${cRet >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                        {cRet >= 0 ? '+' : ''}{cRet.toFixed(1)}%
                      </td>
                      <td className={`py-2 px-2 text-right ${gRet >= 0 ? 'text-slate-300' : 'text-slate-400'}`}>
                        {gRet >= 0 ? '+' : ''}{gRet.toFixed(1)}%
                      </td>
                      <td className={`py-2 px-3 text-right font-semibold ${diff >= 0 ? 'text-sky-400' : 'text-amber-400'}`}>
                        {diff >= 0 ? '+' : ''}{diff.toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
