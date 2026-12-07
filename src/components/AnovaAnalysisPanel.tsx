import React, { useMemo, useState } from 'react';
import { BarChart2, RefreshCw } from 'lucide-react';
import {
  AlphaSignificanceFlags,
  AlphaThreshold,
  AnovaMetricKey,
  AnovaMetricTable,
  MultiMetricAnovaReport,
  formatPValue,
} from '../shared/anovaStats';

interface AnovaAnalysisPanelProps {
  report: MultiMetricAnovaReport | null;
  isThreeWay: boolean;
  hasLegacyMatrixWithoutAnova?: boolean;
  onRerunCrossMatrix?: () => void;
  rerunBusy?: boolean;
}

const METRIC_TABS: Array<{ id: AnovaMetricKey; label: string }> = [
  { id: 'sharpe', label: '個股測試夏普' },
  { id: 'returnPct', label: '個股累積報酬 (%)' },
  { id: 'dirAcc', label: '方向準確率 (%)' },
  { id: 'rmsePct', label: '預測 RMSE (%)' },
];

const ALPHA_OPTIONS: Array<{ value: AlphaThreshold; label: string }> = [
  { value: 0.01, label: 'α = 0.01' },
  { value: 0.05, label: 'α = 0.05' },
  { value: 0.1, label: 'α = 0.10' },
];

function isSigAtAlpha(sig: AlphaSignificanceFlags | null, alpha: AlphaThreshold): boolean {
  if (!sig) return false;
  if (alpha === 0.01) return sig.at001;
  if (alpha === 0.05) return sig.at005;
  return sig.at010;
}

function renderAlphaCell(passed: boolean, active: boolean) {
  return (
    <span
      className={`font-mono-tabular ${
        passed
          ? active
            ? 'text-emerald-400 font-semibold'
            : 'text-emerald-400/80'
          : active
            ? 'text-slate-400'
            : 'text-slate-600'
      }`}
    >
      {passed ? '顯著 ✓' : '—'}
    </span>
  );
}

function formatMetricVal(metric: AnovaMetricKey, val: number, signed = false): string {
  const prefix = signed && val >= 0 ? '+' : '';
  if (metric === 'sharpe') return `${prefix}${val.toFixed(3)}`;
  if (metric === 'rmsePct') return `${prefix}${val.toFixed(3)}%`;
  if (metric === 'dirAcc') return `${prefix}${val.toFixed(2)}%`;
  return `${prefix}${val.toFixed(2)}%`;
}

export const AnovaAnalysisPanel: React.FC<AnovaAnalysisPanelProps> = ({
  report,
  isThreeWay,
  hasLegacyMatrixWithoutAnova = false,
  onRerunCrossMatrix,
  rerunBusy = false,
}) => {
  const [selectedMetric, setSelectedMetric] = useState<AnovaMetricKey>('returnPct');
  const [selectedAlpha, setSelectedAlpha] = useState<AlphaThreshold>(0.05);

  // Auto-prefer Sharpe once populated (observations > 0); fallback to returnPct on legacy single-arch cache
  const resolvedMetric: AnovaMetricKey = useMemo(() => {
    if (!report) return selectedMetric;
    const chosen = report.metrics[selectedMetric];
    if (chosen && chosen.totalObservations > 0) return selectedMetric;
    if (report.metrics.returnPct.totalObservations > 0) return 'returnPct';
    return selectedMetric;
  }, [report, selectedMetric]);

  const table: AnovaMetricTable | null = report ? report.metrics[resolvedMetric] : null;

  const summaryStats = useMemo(() => {
    if (!table) return null;
    const modelRows = table.rows.filter((r) => r.termId !== 'error' && r.termId !== 'total');
    const sigEffectCount = modelRows.filter((r) => isSigAtAlpha(r.sig, selectedAlpha)).length;
    const factorBRow = modelRows.find((r) => r.termId === 'factorB') ?? null;

    // For RMSE, lower is better so cluster wins when meanDiff < 0; for others meanDiff > 0
    const clusterSigWinCount = table.clusterPairedTests.filter((c) => {
      const favorable = table.higherIsBetter ? c.meanDiff > 0 : c.meanDiff < 0;
      return favorable && isSigAtAlpha(c.sigHolm, selectedAlpha);
    }).length;

    return {
      totalEffects: modelRows.length,
      sigEffectCount,
      factorBRow,
      clusterSigWinCount,
    };
  }, [table, selectedAlpha]);

  if (!report || !table || table.totalObservations === 0) {
    return (
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-6 text-center space-y-2">
        <BarChart2 className="w-6 h-6 text-slate-500 mx-auto" />
        <div className="text-sm font-medium text-slate-200">
          尚未具備個股層級 ANOVA 統計資料
        </div>
        <p className="text-xs text-slate-400">
          執行訓練或「4 架構 × K 群」交叉實驗後，系統將自動以各合格個股為觀測單元計算 Type-III 變異數分析。
        </p>
      </section>
    );
  }

  const metricEmptyNotice =
    resolvedMetric !== selectedMetric
      ? `（目前舊版單架構快取尚無「${METRIC_TABS.find((m) => m.id === selectedMetric)?.label}」個股明細，已自動切換為累積報酬；重新訓練或執行交叉矩陣即可解鎖全指標。）`
      : '';

  const overallFavorable = table.higherIsBetter
    ? table.overallPairedDiff > 0
    : table.overallPairedDiff < 0;
  const overallSig = isSigAtAlpha(table.overallPairedSig, selectedAlpha);

  return (
    <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
      {/* Header & Controls */}
      <div className="px-6 py-4 border-b border-slate-800/80 bg-[#0D131F] flex flex-col xl:flex-row xl:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-xs text-sky-400 font-medium">
            <span>
              {isThreeWay
                ? 'Type-III 三因子變異數分析（因子 B 有無分群策略 × 因子 C RL架構 × 群組分層）'
                : 'Type-III 雙因子變異數分析（現行架構：因子 B 有無分群策略 × 群組分層）'}
            </span>
          </div>
          <h3 className="text-base font-semibold text-slate-100">
            個股層級統計顯著性檢定（ANOVA & 群組別 H₁ 配對檢定）
          </h3>
          <p className="text-[11px] text-slate-400 font-mono-tabular">
            觀測總數 N={table.totalObservations.toLocaleString()} 筆（{table.uniqueStocks} 檔個股 ×{' '}
            {table.archCount} 架構 × 2 策略）· 有效群組 {table.activeClusterCount} 群 · 門檻 α = 0.01 / 0.05 / 0.10
            {metricEmptyNotice ? ` ${metricEmptyNotice}` : ''}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          {/* Dependent Variable Metric Selector */}
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            {METRIC_TABS.map((opt) => {
              const available = report.metrics[opt.id].totalObservations > 0;
              return (
                <button
                  key={opt.id}
                  type="button"
                  disabled={!available}
                  onClick={() => setSelectedMetric(opt.id)}
                  className={`px-2.5 py-1 text-[11px] rounded whitespace-nowrap shrink-0 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                    resolvedMetric === opt.id
                      ? 'bg-sky-500 text-slate-950 font-medium'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          {/* Alpha Level Selector */}
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md font-mono-tabular">
            {ALPHA_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setSelectedAlpha(opt.value)}
                className={`px-2.5 py-1 text-[11px] rounded whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  selectedAlpha === opt.value
                    ? 'bg-emerald-500 text-slate-950 font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Legacy Cache Notice if 4xK Matrix Exists Without ANOVA Payload */}
      {hasLegacyMatrixWithoutAnova && (
        <div className="px-6 py-3 bg-amber-950/25 border-b border-amber-900/60 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
          <span className="text-amber-200">
            偵測到先前快取的 4×K 矩陣尚未包含完整三因子個股統計量，目前暫以「現行單架構雙因子 ANOVA」呈現；重跑交叉矩陣即可升級為 4 架構完整三因子 ANOVA。
          </span>
          {onRerunCrossMatrix && (
            <button
              type="button"
              disabled={rerunBusy}
              onClick={onRerunCrossMatrix}
              className="px-3 py-1.5 text-xs font-medium bg-amber-500 text-slate-950 rounded hover:bg-amber-400 disabled:opacity-60 inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${rerunBusy ? 'animate-spin' : ''}`} />
              重新計算完整三因子 ANOVA
            </button>
          )}
        </div>
      )}

      {/* 4-Column Statistical Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 border-b border-slate-800/80 divide-y sm:divide-y-0 sm:divide-x divide-slate-800/80 bg-[#0B101B]">
        <div className="p-4 space-y-1">
          <div className="text-[11px] text-slate-400">全市場配對 H₁ 平均差 (分群獨立訓練 − 未分群對照)</div>
          <div
            className={`text-xl font-semibold font-mono-tabular ${
              overallFavorable ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {formatMetricVal(resolvedMetric, table.overallPairedDiff, true)}
          </div>
          <div className="text-[11px] text-slate-400 font-mono-tabular">
            配對 t={table.overallPairedT.toFixed(2)} · p={formatPValue(table.overallPairedP)} · d_z=
            {table.overallCohensDz.toFixed(3)} ·{' '}
            <span className={overallSig ? 'text-emerald-400 font-semibold' : 'text-slate-400'}>
              {overallSig ? `達顯著 (α=${selectedAlpha.toFixed(2)})` : `未達顯著`}
            </span>
          </div>
        </div>

        <div className="p-4 space-y-1">
          <div className="text-[11px] text-slate-400">因子 B 主效應 (Type-III F 檢定)</div>
          <div className="text-xl font-semibold font-mono-tabular text-sky-400">
            {summaryStats?.factorBRow?.fValue !== null && summaryStats?.factorBRow?.fValue !== undefined
              ? `F = ${summaryStats.factorBRow.fValue.toFixed(3)}`
              : '--'}
          </div>
          <div className="text-[11px] text-slate-400 font-mono-tabular">
            p={formatPValue(summaryStats?.factorBRow?.pValue ?? null)} · η²_p=
            {summaryStats?.factorBRow?.partialEtaSq?.toFixed(4) ?? '--'} ·{' '}
            {summaryStats?.factorBRow?.sig?.starLabel ?? 'ns'}
          </div>
        </div>

        <div className="p-4 space-y-1">
          <div className="text-[11px] text-slate-400">
            達顯著水準效應項數 (α = {selectedAlpha.toFixed(2)})
          </div>
          <div className="text-xl font-semibold font-mono-tabular text-slate-100">
            {summaryStats?.sigEffectCount ?? 0} / {summaryStats?.totalEffects ?? 0} 項
          </div>
          <div className="text-[11px] text-slate-400">
            含主效應與多因子交互作用檢定
          </div>
        </div>

        <div className="p-4 space-y-1">
          <div className="text-[11px] text-slate-400">
            Holm 校正後顯著支持 H₁ 群組數
          </div>
          <div className="text-xl font-semibold font-mono-tabular text-emerald-400">
            {summaryStats?.clusterSigWinCount ?? 0} / {table.activeClusterCount} 群
          </div>
          <div className="text-[11px] text-slate-400 font-mono-tabular">
            控制家族誤差 FWER (α={selectedAlpha.toFixed(2)})
          </div>
        </div>
      </div>

      {/* Table 1: Type-III Factorial ANOVA Table */}
      <div className="p-6 space-y-6">
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
              表 1｜Type-III 變異數分析摘要表（應變數：{table.metricLabel}）
            </h4>
            <span className="text-[11px] text-slate-400 font-mono-tabular">
              *** p &lt; 0.01 · ** p &lt; 0.05 · * p &lt; 0.10 · ns 未達顯著
            </span>
          </div>

          <div className="border border-slate-800/80 bg-[#090D16] rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                  <th className="py-2.5 px-4 font-medium">變異來源（Source of Variation）</th>
                  <th className="py-2.5 px-3 font-medium text-right">Type-III SS</th>
                  <th className="py-2.5 px-3 font-medium text-right">df</th>
                  <th className="py-2.5 px-3 font-medium text-right">MS</th>
                  <th className="py-2.5 px-3 font-medium text-right">F 值</th>
                  <th className="py-2.5 px-3 font-medium text-right">p 值</th>
                  <th className="py-2.5 px-3 font-medium text-right">偏 η²</th>
                  <th
                    className={`py-2.5 px-2.5 font-medium text-center ${
                      selectedAlpha === 0.01 ? 'text-emerald-400 bg-emerald-950/20' : ''
                    }`}
                  >
                    α=0.01
                  </th>
                  <th
                    className={`py-2.5 px-2.5 font-medium text-center ${
                      selectedAlpha === 0.05 ? 'text-emerald-400 bg-emerald-950/20' : ''
                    }`}
                  >
                    α=0.05
                  </th>
                  <th
                    className={`py-2.5 px-2.5 font-medium text-center ${
                      selectedAlpha === 0.1 ? 'text-emerald-400 bg-emerald-950/20' : ''
                    }`}
                  >
                    α=0.10
                  </th>
                  <th className="py-2.5 px-4 font-medium text-right">選定門檻結論</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                {table.rows.map((row) => {
                  const isSummaryRow = row.termId === 'error' || row.termId === 'total';
                  const passesSelected = isSigAtAlpha(row.sig, selectedAlpha);
                  return (
                    <tr
                      key={row.termId}
                      className={
                        isSummaryRow
                          ? 'bg-[#0D131F]/80 text-slate-400'
                          : passesSelected
                            ? 'bg-emerald-950/10 hover:bg-[#161F30]/50'
                            : 'hover:bg-[#161F30]/40'
                      }
                    >
                      <td className="py-2.5 px-4 font-sans">
                        <span className="text-[11px] text-slate-500 mr-2">[{row.factorTag}]</span>
                        <span className={isSummaryRow ? 'text-slate-300' : 'text-slate-100 font-medium'}>
                          {row.label}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">
                        {row.sumSquares.toLocaleString(undefined, {
                          minimumFractionDigits: 2,
                          maximumFractionDigits: 2,
                        })}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{row.df}</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        {row.meanSquare.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-sky-400 font-semibold">
                        {row.fValue !== null ? row.fValue.toFixed(3) : '--'}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right ${
                          passesSelected ? 'text-emerald-400 font-semibold' : 'text-slate-300'
                        }`}
                      >
                        {formatPValue(row.pValue)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        {row.partialEtaSq !== null ? row.partialEtaSq.toFixed(4) : '--'}
                      </td>
                      <td
                        className={`py-2.5 px-2.5 text-center ${
                          selectedAlpha === 0.01 ? 'bg-emerald-950/15' : ''
                        }`}
                      >
                        {row.sig ? renderAlphaCell(row.sig.at001, selectedAlpha === 0.01) : '--'}
                      </td>
                      <td
                        className={`py-2.5 px-2.5 text-center ${
                          selectedAlpha === 0.05 ? 'bg-emerald-950/15' : ''
                        }`}
                      >
                        {row.sig ? renderAlphaCell(row.sig.at005, selectedAlpha === 0.05) : '--'}
                      </td>
                      <td
                        className={`py-2.5 px-2.5 text-center ${
                          selectedAlpha === 0.1 ? 'bg-emerald-950/15' : ''
                        }`}
                      >
                        {row.sig ? renderAlphaCell(row.sig.at010, selectedAlpha === 0.1) : '--'}
                      </td>
                      <td className="py-2.5 px-4 text-right font-sans">
                        {row.sig ? (
                          <span
                            className={
                              passesSelected
                                ? 'text-emerald-400 font-medium'
                                : 'text-slate-500'
                            }
                          >
                            {passesSelected
                              ? `達顯著 (${row.sig.starLabel})`
                              : '未達顯著'}
                          </span>
                        ) : (
                          '--'
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Table 2: Per-Cluster Paired H1 & Holm-Bonferroni Post-Hoc Table */}
        <div className="space-y-2.5 pt-2 border-t border-slate-800/70">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-xs font-semibold tracking-wider text-sky-400 uppercase">
              表 2｜群組別 H₁ 個股配對檢定與 Holm-Bonferroni 多重校正
            </h4>
            <span className="text-[11px] text-slate-400">
              每檔個股跨架構取平均配對差 Δ = 分群獨立訓練模型 − 未分群之對照模型（{table.higherIsBetter ? 'Δ > 0 代表分群勝出' : 'Δ < 0 代表分群誤差更低'}）
            </span>
          </div>

          <div className="border border-slate-800/80 bg-[#090D16] rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] text-slate-400">
                  <th className="py-2.5 px-4 font-medium">分群獨立訓練模型</th>
                  <th className="py-2.5 px-3 font-medium text-right">股數 n</th>
                  <th className="py-2.5 px-3 font-medium text-right">分群模型均值</th>
                  <th className="py-2.5 px-3 font-medium text-right">未分群對照均值</th>
                  <th className="py-2.5 px-3 font-medium text-right">配對差 Δ</th>
                  <th className="py-2.5 px-3 font-medium text-right">SE</th>
                  <th className="py-2.5 px-3 font-medium text-right">配對 t</th>
                  <th className="py-2.5 px-3 font-medium text-right">原始 p</th>
                  <th className="py-2.5 px-3 font-medium text-right">Holm p_adj</th>
                  <th className="py-2.5 px-3 font-medium text-right">Cohen d_z</th>
                  <th className="py-2.5 px-4 font-medium text-right">
                    校正後結論 (α={selectedAlpha.toFixed(2)})
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono-tabular">
                {table.clusterPairedTests.map((row) => {
                  const favorable = table.higherIsBetter ? row.meanDiff > 0 : row.meanDiff < 0;
                  const passesHolm = isSigAtAlpha(row.sigHolm, selectedAlpha);
                  return (
                    <tr key={row.clusterId} className="hover:bg-[#161F30]/40">
                      <td className="py-2.5 px-4 font-sans">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-xs shrink-0"
                            style={{ backgroundColor: row.color }}
                          />
                          <span className="text-slate-100 font-medium">
                            {row.modelName} · {row.clusterLabel}
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">{row.n}</td>
                      <td className="py-2.5 px-3 text-right text-sky-400">
                        {formatMetricVal(resolvedMetric, row.clusterMean)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-amber-400">
                        {formatMetricVal(resolvedMetric, row.gammaMean)}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-semibold ${
                          favorable ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {formatMetricVal(resolvedMetric, row.meanDiff, true)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">
                        {row.stdError.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">
                        {row.tValue.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">
                        {formatPValue(row.pValue)}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-semibold ${
                          passesHolm ? 'text-emerald-400' : 'text-slate-300'
                        }`}
                      >
                        {formatPValue(row.pAdjustedHolm)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        {row.cohensDz >= 0 ? '+' : ''}
                        {row.cohensDz.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-sans">
                        {passesHolm ? (
                          <span className={favorable ? 'text-emerald-400 font-medium' : 'text-rose-400 font-medium'}>
                            {favorable ? `顯著支持 H₁ (${row.sigHolm.starLabel})` : `顯著負向 (${row.sigHolm.starLabel})`}
                          </span>
                        ) : (
                          <span className="text-slate-500">無顯著差異</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Concise Methodological Footnote */}
        <p className="text-[11px] text-slate-500 leading-relaxed">
          統計方法註記：因應各群組樣本數不均，表 1 採用效應編碼（Sum-to-Zero）Type-III 平方和求解無偏邊際 F 檢定；表 2 以各檔個股自身為配對對照組並採 Holm-Bonferroni 控制多重檢定家族誤差。考量同交易期間截面股票存在市場共同因子相關性，實證推論建議同時參照效果量（偏 η² 與 Cohen d_z）。
        </p>
      </div>
    </section>
  );
};
