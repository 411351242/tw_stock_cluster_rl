import React, { useEffect, useMemo, useState } from 'react';
import { RefreshCw, Search, Sliders, ArrowRight, RotateCcw, AlertCircle } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  CLUSTER_FEATURE_META,
  ClusteringAlgorithmId,
  ClusteringConfig,
  ClusteringDiagnostics,
  DEFAULT_CLUSTERING_CONFIG,
  DistanceMetricId,
  StandardizationId,
  StockBoundaryAuditRow,
  areClusteringConfigsEqual,
} from '../shared/quantModel';

interface ClusteringDiagnosticsSectionProps {
  clusteringConfig: ClusteringConfig;
  appliedExperimentConfig?: ClusteringConfig | null;
  diagnostics: ClusteringDiagnostics | null;
  diagnoseBusy: boolean;
  trainingBusy?: boolean;
  diagnoseError: string | null;
  onRunDiagnose: (cfg: ClusteringConfig) => Promise<void>;
  onApplyAndGoToRL: (cfg: ClusteringConfig) => void;
}

const ALGO_LIST: ClusteringAlgorithmId[] = [
  'KMEANS_QUANTILE',
  'KMEANS_PLUS_PLUS',
  'SPHERICAL_COSINE',
  'GMM_DIAGONAL',
];

const DISTANCE_OPTIONS: Array<{ id: DistanceMetricId; label: string }> = [
  { id: 'EUCLIDEAN', label: '歐氏距離 (L2)' },
  { id: 'MANHATTAN', label: '曼哈頓距離 (L1)' },
  { id: 'COSINE', label: '餘弦夾角距離' },
];

const STD_OPTIONS: Array<{ id: StandardizationId; label: string }> = [
  { id: 'ZSCORE', label: 'Z-Score 標準化' },
  { id: 'ROBUST_IQR', label: '穩健四分位 (IQR)' },
  { id: 'MINMAX', label: 'Min-Max [-1,1]' },
];

export const ClusteringDiagnosticsSection: React.FC<ClusteringDiagnosticsSectionProps> = ({
  clusteringConfig,
  appliedExperimentConfig,
  diagnostics,
  diagnoseBusy,
  trainingBusy = false,
  diagnoseError,
  onRunDiagnose,
  onApplyAndGoToRL,
}) => {
  const [draft, setDraft] = useState<ClusteringConfig>(clusteringConfig);
  const [boundaryClusterFilter, setBoundaryClusterFilter] = useState<number | 'all'>('all');
  const [boundarySort, setBoundarySort] = useState<'ambiguous' | 'core'>('ambiguous');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedBoundaryStock, setSelectedBoundaryStock] =
    useState<StockBoundaryAuditRow | null>(null);

  useEffect(() => {
    setDraft(clusteringConfig);
  }, [clusteringConfig]);

  useEffect(() => {
    if (!diagnostics?.boundaryAudit.length) return;
    if (
      !selectedBoundaryStock ||
      !diagnostics.boundaryAudit.some((r) => r.code === selectedBoundaryStock.code)
    ) {
      setSelectedBoundaryStock(diagnostics.boundaryAudit[0]);
    }
  }, [diagnostics, selectedBoundaryStock]);

  const activeAlgoMeta = CLUSTERING_ALGORITHMS[draft.algorithm];

  // Elbow + Silhouette Dual-Curve SVG
  const elbowSvg = useMemo(() => {
    const pts = diagnostics?.elbowCurve ?? [];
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
  }, [diagnostics?.elbowCurve]);

  // Iteration Convergence SVG
  const iterSvg = useMemo(() => {
    const trace = diagnostics?.iterationTrace ?? [];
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
  }, [diagnostics?.iterationTrace]);

  const filteredBoundaryRows = useMemo(() => {
    const all = diagnostics?.boundaryAudit ?? [];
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
  }, [diagnostics?.boundaryAudit, boundaryClusterFilter, boundarySort, searchQuery]);

  const isDirty = !areClusteringConfigsEqual(draft, diagnostics?.config ?? clusteringConfig);
  const needsRetrainSync =
    Boolean(appliedExperimentConfig) &&
    !areClusteringConfigsEqual(draft, appliedExperimentConfig);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs font-medium text-sky-400">
            02. 因子 A：分群方法設定與訓練集分離度診斷
          </p>
          <h2 className="text-lg font-semibold text-slate-50">
            自訂分群演算法、特徵權重與幾何品質驗證（Elbow / Silhouette / 邊界餘裕）
          </h2>
          <p className="text-xs text-slate-400 font-mono-tabular">
            訓練區間 {diagnostics?.trainDateRange ?? '--'} · {activeAlgoMeta.label} · K={draft.k} · {draft.distanceMetric} · {draft.standardization} · 動能 {draft.momentumWindowDays}D
            {needsRetrainSync && appliedExperimentConfig
              ? ` · 注意：目前 RL 訓練紀錄為 K=${appliedExperimentConfig.k}，點選右側套用將儲存並自動重訓`
              : ''}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => setDraft(DEFAULT_CLUSTERING_CONFIG)}
            className="px-3 py-2 text-xs bg-[#161F30] text-slate-300 border border-slate-700 rounded-md hover:text-white inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            重設預設參數
          </button>
          <button
            type="button"
            disabled={diagnoseBusy || trainingBusy}
            onClick={() => onApplyAndGoToRL(draft)}
            className="px-3.5 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
          >
            {trainingBusy ? (
              <>
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                正在自動重訓 K={draft.k} 模型...
              </>
            ) : (
              <>
                套用 K={draft.k} 並自動重訓模型
                <ArrowRight className="w-3.5 h-3.5" />
              </>
            )}
          </button>
        </div>
      </section>

      {diagnoseError && (
        <div className="p-3.5 bg-rose-950/40 border border-rose-900/70 rounded-md text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{diagnoseError}</span>
        </div>
      )}

      {/* Main Workspace: Controls (Left 4 cols) + Diagnostics Charts (Right 8 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Full Clustering Parameter Controls */}
        <section className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800/80">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Sliders className="w-4 h-4 text-sky-400" />
              分群演算法與超參數設定
            </div>
            {isDirty && (
              <span className="text-[11px] text-amber-400 font-medium">參數已變更，請執行診斷</span>
            )}
          </div>

          {/* K Clusters Slider */}
          <div className="space-y-2 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-200 font-medium">分群數量 K（對應群組 1～{draft.k} 模型）</span>
              <span className="font-mono-tabular text-sky-400 font-semibold">K = {draft.k}</span>
            </div>
            <input
              type="range"
              min={2}
              max={10}
              step={1}
              value={draft.k}
              onChange={(e) => setDraft({ ...draft, k: Number(e.target.value) })}
              className="w-full accent-sky-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono-tabular">
              <span>2 (極簡二分)</span>
              <span>6 (標準研究)</span>
              <span>10 (細粒度)</span>
            </div>
          </div>

          {/* Algorithm Selector */}
          <div className="space-y-2 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
            <div className="text-xs font-medium text-slate-200">分群演算法</div>
            <div className="grid grid-cols-1 gap-1.5">
              {ALGO_LIST.map((id) => {
                const meta = CLUSTERING_ALGORITHMS[id];
                const active = draft.algorithm === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setDraft({ ...draft, algorithm: id })}
                    className={`px-3 py-2 text-left rounded border text-xs transition-colors cursor-pointer ${
                      active
                        ? 'bg-sky-500/15 border-sky-500 text-slate-50 font-medium'
                        : 'bg-[#090D16] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <div>{meta.label}</div>
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-slate-400 leading-relaxed pt-1 border-t border-slate-800/70">
              {activeAlgoMeta.summary}
            </p>
          </div>

          {/* Distance Metric, Standardization, Lookback & Iterations */}
          <div className="space-y-3 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
            <div className="space-y-1.5">
              <div className="text-xs text-slate-300 font-medium">距離尺度 (Distance Metric)</div>
              <div className="grid grid-cols-3 gap-1">
                {DISTANCE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={draft.algorithm === 'SPHERICAL_COSINE'}
                    onClick={() => setDraft({ ...draft, distanceMetric: opt.id })}
                    className={`px-2 py-1.5 text-[11px] rounded border transition-colors cursor-pointer disabled:opacity-45 ${
                      (draft.algorithm === 'SPHERICAL_COSINE' ? 'COSINE' : draft.distanceMetric) ===
                      opt.id
                        ? 'bg-[#161F30] border-sky-500 text-sky-300 font-medium'
                        : 'bg-[#090D16] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {opt.label.split(' ')[0]}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-xs text-slate-300 font-medium">特徵標準化方式</div>
              <div className="grid grid-cols-3 gap-1">
                {STD_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setDraft({ ...draft, standardization: opt.id })}
                    className={`px-2 py-1.5 text-[11px] rounded border transition-colors cursor-pointer ${
                      draft.standardization === opt.id
                        ? 'bg-[#161F30] border-sky-500 text-sky-300 font-medium'
                        : 'bg-[#090D16] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {opt.label.split(' ')[0]}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-1">
              <div className="space-y-1">
                <div className="text-[11px] text-slate-300">動能計算視窗</div>
                <div className="flex gap-1">
                  {([20, 60, 120] as const).map((w) => (
                    <button
                      key={w}
                      type="button"
                      onClick={() => setDraft({ ...draft, momentumWindowDays: w })}
                      className={`flex-1 py-1 text-[11px] font-mono-tabular rounded border cursor-pointer ${
                        draft.momentumWindowDays === w
                          ? 'bg-sky-500 text-slate-950 border-sky-500 font-semibold'
                          : 'bg-[#090D16] text-slate-400 border-slate-800'
                      }`}
                    >
                      {w}D
                    </button>
                  ))}
                </div>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-300">最大迭代數</span>
                  <span className="font-mono-tabular text-sky-400">{draft.maxIterations}</span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={80}
                  step={5}
                  value={draft.maxIterations}
                  onChange={(e) => setDraft({ ...draft, maxIterations: Number(e.target.value) })}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* 6 Feature Selection & Weights */}
          <div className="space-y-2.5 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">訓練期行為特徵選擇與權重</span>
              <span className="text-[10px] text-slate-400 font-mono-tabular">0 = 排除特徵</span>
            </div>
            <div className="space-y-2.5">
              {CLUSTER_FEATURE_META.map((feat) => {
                const w = draft.featureWeights[feat.key];
                const enabled = w > 0;
                return (
                  <div key={feat.key} className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <label className="inline-flex items-center gap-1.5 text-slate-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={enabled}
                          onChange={(e) =>
                            setDraft({
                              ...draft,
                              featureWeights: {
                                ...draft.featureWeights,
                                [feat.key]: e.target.checked ? 1.0 : 0,
                              },
                            })
                          }
                          className="accent-sky-500 rounded"
                        />
                        <span>{feat.label}</span>
                      </label>
                      <span className="font-mono-tabular text-sky-400">
                        {w.toFixed(1)}×
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2}
                      step={0.1}
                      value={w}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          featureWeights: {
                            ...draft.featureWeights,
                            [feat.key]: Number(e.target.value),
                          },
                        })
                      }
                      className="w-full accent-sky-500 cursor-pointer"
                    />
                  </div>
                );
              })}
            </div>
          </div>

          <button
            type="button"
            disabled={diagnoseBusy}
            onClick={() => onRunDiagnose(draft)}
            className="w-full px-4 py-2.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 transition-colors inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            <RefreshCw className={`w-4 h-4 ${diagnoseBusy ? 'animate-spin' : ''}`} />
            {diagnoseBusy ? '正在執行分群與全市場診斷...' : '執行分群運算並更新診斷過程'}
          </button>
        </section>

        {/* Right: Separation Metrics + Elbow + Convergence + Quality Table */}
        <section className="xl:col-span-8 space-y-6">
          {/* 4-Metric Diagnostic KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">平均 Silhouette 輪廓係數</div>
              <div className="text-xl font-semibold font-mono-tabular text-sky-400">
                {diagnostics ? diagnostics.avgSilhouette.toFixed(3) : '--'}
              </div>
              <div className="text-[11px] text-slate-400">
                {diagnostics && diagnostics.avgSilhouette >= 0.35
                  ? '結構良好 · 群間區分清晰'
                  : '中等重疊 · 建議觀察邊界'}
              </div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">Davies-Bouldin 分離指數</div>
              <div className="text-xl font-semibold font-mono-tabular text-slate-100">
                {diagnostics ? diagnostics.daviesBouldin.toFixed(3) : '--'}
              </div>
              <div className="text-[11px] text-slate-400">數值越低代表群內越緊密且群距越遠</div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">群內總慣性 (WCSS)</div>
              <div className="text-xl font-semibold font-mono-tabular text-slate-100">
                {diagnostics ? diagnostics.finalInertia.toLocaleString() : '--'}
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                於第 {diagnostics?.convergedIterations ?? '--'} 輪迭代收斂
              </div>
            </div>

            <div className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-1">
              <div className="text-[11px] text-slate-400">PCA 雙軸解釋變異比</div>
              <div className="text-xl font-semibold font-mono-tabular text-emerald-400">
                {diagnostics
                  ? `${(
                      diagnostics.explainedPcaVariancePct[0] +
                      diagnostics.explainedPcaVariancePct[1]
                    ).toFixed(1)}%`
                  : '--'}
              </div>
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                {diagnostics
                  ? `PC1 ${diagnostics.explainedPcaVariancePct[0]}% + PC2 ${diagnostics.explainedPcaVariancePct[1]}%`
                  : '--'}
              </div>
            </div>
          </div>

          {/* Elbow & Silhouette Across K=2..10 + Iteration Convergence */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Elbow + Silhouette */}
            <div className="lg:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    群數選擇依據：Elbow 慣性曲線 vs. Silhouette 係數（K=2～10）
                  </h3>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    {elbowSvg?.bestSilPoint
                      ? `全市場輪廓係數最佳點落於 K=${elbowSvg.bestSilPoint.k}（Silhouette=${elbowSvg.bestSilPoint.avgSilhouette.toFixed(3)}），目前選定 K=${diagnostics?.config.k}`
                      : '計算 K=2..10 掃描曲線中...'}
                  </p>
                </div>
                <div className="flex items-center gap-3 text-[11px]">
                  <span className="inline-flex items-center gap-1 text-sky-400">
                    <span className="w-2.5 h-0.5 bg-sky-400 inline-block" /> WCSS 慣性
                  </span>
                  <span className="inline-flex items-center gap-1 text-emerald-400">
                    <span className="w-2.5 h-0.5 bg-emerald-400 inline-block" /> Silhouette
                  </span>
                </div>
              </div>

              {elbowSvg && (
                <svg viewBox={`0 0 ${elbowSvg.W} ${elbowSvg.H}`} className="w-full h-[215px]">
                  {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
                    const y = elbowSvg.H - elbowSvg.pad.b - t * (elbowSvg.H - elbowSvg.pad.t - elbowSvg.pad.b);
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
                    const isSelected = p.k === diagnostics?.config.k;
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
                        <circle
                          cx={cx}
                          cy={cyIn}
                          r={isSelected ? 4.5 : 3}
                          fill={isSelected ? '#F59E0B' : '#38BDF8'}
                        />
                        <circle
                          cx={cx}
                          cy={cySil}
                          r={isSelected ? 4.5 : 3}
                          fill={isSelected ? '#F59E0B' : '#34D399'}
                        />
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

            {/* Iteration Convergence Trace */}
            <div className="lg:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  演算法迭代收斂過程（Iteration Trace）
                </h3>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  追蹤每輪迭代的目標函數（WCSS）下降幅度與群心位移收斂至零點
                </p>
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
                  <path
                    d={iterSvg.shiftPath}
                    fill="none"
                    stroke="#F59E0B"
                    strokeWidth="1.8"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={iterSvg.pad.l - 6}
                    y={iterSvg.pad.t + 6}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {Math.round(iterSvg.maxIn)}
                  </text>
                  <text
                    x={iterSvg.pad.l - 6}
                    y={iterSvg.H - iterSvg.pad.b}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {Math.round(iterSvg.minIn)}
                  </text>
                  <text
                    x={iterSvg.pad.l}
                    y={iterSvg.H - 8}
                    fill="#94A3B8"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    Iter 1
                  </text>
                  <text
                    x={iterSvg.W - iterSvg.pad.r}
                    y={iterSvg.H - 8}
                    textAnchor="end"
                    fill="#94A3B8"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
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

          {/* Per-Cluster Quality Breakdown */}
          <div className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-800/80 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                各群組內聚度與分離品質明細（K = {diagnostics?.config.k ?? draft.k}）
              </h3>
              <span className="text-[11px] text-slate-400">
                高 Silhouette（&gt; 0.25）代表同群走勢一致性高
              </span>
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
                  {(diagnostics?.perClusterQuality ?? []).map((row) => (
                    <tr key={row.clusterId} className="hover:bg-[#161F30]/60">
                      <td className="py-2.5 px-4 font-sans">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-xs shrink-0"
                            style={{ backgroundColor: row.color }}
                          />
                          <span className="text-slate-100 font-medium">{row.modelName}</span>
                          <span className="text-slate-400">· {row.label}</span>
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200">{row.memberCount} 檔</td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        {row.withinVariance.toFixed(3)}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-semibold ${
                          row.avgSilhouette >= 0.25
                            ? 'text-emerald-400'
                            : row.avgSilhouette >= 0.1
                            ? 'text-sky-400'
                            : 'text-amber-400'
                        }`}
                      >
                        {row.avgSilhouette.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">
                        {row.minSilhouette.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-4 text-right text-amber-400">
                        {row.boundaryStockCount} 檔
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>

      {/* Full-Width Boundary Margin & Alternative Cluster Diagnostics */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              個股分群邊界診斷：指派群心距離 (d₁) vs. 次近替代群距離 (d₂)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              檢驗每檔個股為何被歸入目前群組、距離邊界有多近（餘裕 Δ = d₂ - d₁ 越小表示愈接近兩群交界）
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
              <option value="all">全部群組 (K={diagnostics?.config.k ?? draft.k})</option>
              {(diagnostics?.perClusterQuality ?? []).map((c) => (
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
                  boundarySort === 'ambiguous'
                    ? 'bg-amber-500 text-slate-950 font-medium'
                    : 'text-slate-400'
                }`}
              >
                最接近邊界優先
              </button>
              <button
                type="button"
                onClick={() => setBoundarySort('core')}
                className={`px-2.5 py-1 text-[11px] rounded cursor-pointer ${
                  boundarySort === 'core'
                    ? 'bg-sky-500 text-slate-950 font-medium'
                    : 'text-slate-400'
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
                  <th className="py-2.5 px-4 text-right">個股 Silhouette</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                {filteredBoundaryRows.slice(0, 120).map((row) => {
                  const isSelected = selectedBoundaryStock?.code === row.code;
                  return (
                    <tr
                      key={row.code}
                      onClick={() => setSelectedBoundaryStock(row)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-[#161F30]' : 'hover:bg-[#161F30]/60'
                      }`}
                    >
                      <td className="py-2 px-4 whitespace-nowrap">
                        <span className="text-slate-100 font-semibold mr-1.5">{row.code}</span>
                        <span className="font-sans text-slate-300">{row.name}</span>
                      </td>
                      <td className="py-2 px-3 font-sans text-sky-400 whitespace-nowrap">
                        {row.assignedModelName}
                      </td>
                      <td className="py-2 px-3 font-sans text-slate-400 whitespace-nowrap">
                        {row.nearestAltModelName}
                      </td>
                      <td className="py-2 px-3 text-right text-slate-300">
                        {row.distAssigned.toFixed(2)} / {row.distNearestAlt.toFixed(2)}
                      </td>
                      <td
                        className={`py-2 px-3 text-right font-semibold ${
                          row.margin < 0.25
                            ? 'text-amber-400'
                            : row.margin >= 0.8
                            ? 'text-emerald-400'
                            : 'text-slate-200'
                        }`}
                      >
                        +{row.margin.toFixed(3)}
                      </td>
                      <td
                        className={`py-2 px-4 text-right ${
                          row.silhouette < 0 ? 'text-rose-400' : 'text-slate-200'
                        }`}
                      >
                        {row.silhouette.toFixed(3)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Right Inspector: Selected Stock vs Assigned & Alt Centroid */}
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
                    指派 {selectedBoundaryStock.assignedModelName} (d₁={selectedBoundaryStock.distAssigned.toFixed(3)})
                    vs. 次近 {selectedBoundaryStock.nearestAltModelName} (d₂={selectedBoundaryStock.distNearestAlt.toFixed(3)})
                  </div>
                </div>

                <div className="space-y-2 text-xs">
                  <div className="text-slate-300 font-medium">訓練期 6 維行為特徵原始量測值</div>
                  <dl className="divide-y divide-slate-800/70">
                    {CLUSTER_FEATURE_META.map((feat) => {
                      const val = selectedBoundaryStock.features[feat.key];
                      const w = diagnostics?.config.featureWeights[feat.key] ?? 1;
                      return (
                        <div key={feat.key} className="py-1.5 flex items-center justify-between">
                          <dt className="text-slate-400">
                            {feat.label}{' '}
                            <span className="text-[10px] font-mono-tabular text-slate-500">
                              (權重 {w.toFixed(1)}×)
                            </span>
                          </dt>
                          <dd className="font-mono-tabular text-slate-100">
                            {feat.key === 'trendR2' ? val.toFixed(3) : val.toFixed(2)}
                            {feat.unit}
                          </dd>
                        </div>
                      );
                    })}
                  </dl>
                </div>

                <div className="p-3 bg-[#111827] border border-slate-800 rounded text-[11px] font-mono-tabular text-slate-300">
                  {selectedBoundaryStock.margin < 0.25
                    ? `邊界判定：過渡交界股（餘裕 Δ=+${selectedBoundaryStock.margin.toFixed(3)} < 0.25，近替代群 ${selectedBoundaryStock.nearestAltModelName}）`
                    : `邊界判定：核心穩定股（餘裕 Δ=+${selectedBoundaryStock.margin.toFixed(3)}，Silhouette ${selectedBoundaryStock.silhouette.toFixed(3)}）`}
                </div>
              </>
            ) : (
              <div className="text-xs text-slate-400">請點選左側任一檔個股檢視邊界距離分析。</div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
