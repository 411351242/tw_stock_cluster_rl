import React, { useEffect, useMemo, useState } from 'react';
import { Play, Pause, Database, RefreshCw, AlertCircle, ChevronDown, ChevronUp } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  DataSyncStatus,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RealExperimentResult,
  TrainConfig,
} from '../shared/quantModel';

interface RLTrainingLabProps {
  experiment: RealExperimentResult | null;
  clusteringConfig: ClusteringConfig;
  syncStatus: DataSyncStatus | null;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  trainingBusy: boolean;
  trainingError: string | null;
  onRunTraining: (config: TrainConfig) => Promise<void>;
  onStartFullSync: () => Promise<void>;
  onPauseFullSync: () => Promise<void>;
  onNavigateToClusteringDiag: () => void;
}

const ARCH_OPTIONS: RLArchitectureId[] = [
  'TD_Q_LEARNING',
  'DOUBLE_Q_LEARNING',
  'SARSA_ON_POLICY',
  'ACTOR_CRITIC_PPO',
];

export const RLTrainingLab: React.FC<RLTrainingLabProps> = ({
  experiment,
  clusteringConfig,
  syncStatus,
  selectedClusterId,
  onSelectClusterId,
  trainingBusy,
  trainingError,
  onRunTraining,
  onStartFullSync,
  onPauseFullSync,
  onNavigateToClusteringDiag,
}) => {
  const [rlArchitecture, setRlArchitecture] = useState<RLArchitectureId>(
    experiment?.config.rlArchitecture ?? 'TD_Q_LEARNING'
  );
  const [trainPct, setTrainPct] = useState<number>(experiment?.config.trainPct ?? 60);
  const [testPct, setTestPct] = useState<number>(experiment?.config.testPct ?? 25);
  const [minTradingDays, setMinTradingDays] = useState<number>(
    experiment?.config.minTradingDays ?? 750
  );
  const [learningRate, setLearningRate] = useState<number>(
    experiment?.config.learningRate ?? 0.008
  );
  const [gamma, setGamma] = useState<number>(experiment?.config.gamma ?? 0.92);
  const [passes, setPasses] = useState<number>(experiment?.config.passes ?? 8);
  const [txCostBps, setTxCostBps] = useState<number>(experiment?.config.txCostBps ?? 14);
  const [showExcludedList, setShowExcludedList] = useState(false);

  useEffect(() => {
    if (experiment?.config.rlArchitecture) {
      setRlArchitecture(experiment.config.rlArchitecture);
    }
  }, [experiment?.config.rlArchitecture]);

  const reservePct = Math.max(5, 100 - trainPct - testPct);

  const handleTrainPctChange = (val: number) => {
    const clamped = Math.min(75, Math.max(40, val));
    setTrainPct(clamped);
    if (clamped + testPct > 95) {
      setTestPct(95 - clamped);
    }
  };

  const handleTestPctChange = (val: number) => {
    const maxAllowed = 95 - trainPct;
    setTestPct(Math.min(maxAllowed, Math.max(10, val)));
  };

  const handleTriggerTrain = () => {
    onRunTraining({
      rlArchitecture,
      trainPct,
      testPct,
      reservePct,
      minTradingDays,
      learningRate,
      gamma,
      passes,
      txCostBps,
      clustering: clusteringConfig,
    });
  };

  // Live preview of exact start -> end dates matching backend master trading calendar cutoff math
  const splitPreview = useMemo(() => {
    const cal = experiment?.masterCalendarDates ?? [];
    const total = cal.length;
    if (total < 100) {
      return experiment?.splitBoundaries ?? null;
    }
    const clampIdx = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
    const trainCutoffIdx = clampIdx(Math.floor((total * trainPct) / 100), 60, total - 40);
    const testCutoffIdx = clampIdx(
      Math.floor((total * (trainPct + testPct)) / 100),
      trainCutoffIdx + 20,
      total - 15
    );
    return {
      trainStart: cal[0],
      trainEnd: cal[trainCutoffIdx - 1],
      testStart: cal[trainCutoffIdx],
      testEnd: cal[testCutoffIdx - 1],
      reserveStart: cal[testCutoffIdx],
      reserveEnd: cal[total - 1],
      trainDays: trainCutoffIdx,
      testDays: testCutoffIdx - trainCutoffIdx,
      reserveDays: total - testCutoffIdx,
    };
  }, [experiment?.masterCalendarDates, experiment?.splitBoundaries, trainPct, testPct]);

  const activeCluster =
    experiment?.clusters.find((c) => c.clusterId === selectedClusterId) ??
    experiment?.clusters[0];

  const selectedArchMeta = RL_ARCHITECTURES[rlArchitecture];
  const experimentArchMeta = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;

  const convergenceSvg = useMemo(() => {
    const traces = experiment?.passTraces ?? [];
    const W = 680;
    const H = 240;
    const pad = { l: 50, r: 20, t: 20, b: 28 };
    if (traces.length === 0) return null;

    const clusterVals = traces.map((t) => t.clusterAvgRewards[selectedClusterId] ?? 0);
    const gammaVals = traces.map((t) => t.gammaAvgReward);
    const allVals = [...clusterVals, ...gammaVals];
    const minY = Math.min(-0.1, Math.min(...allVals) - 0.05);
    const maxY = Math.max(0.15, Math.max(...allVals) + 0.05);
    const spanY = Math.max(0.05, maxY - minY);

    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, traces.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) =>
      H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);

    const cPath = clusterVals
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');
    const gPath = gammaVals
      .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`)
      .join(' ');

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = minY + spanY * t;
      return { val, y: yAt(val) };
    });

    return { W, H, pad, cPath, gPath, yTicks, xAt, yAt, zeroY: yAt(0), traces };
  }, [experiment, selectedClusterId]);

  const lossSvg = useMemo(() => {
    const traces = experiment?.passTraces ?? [];
    const W = 680;
    const H = 125;
    const pad = { l: 50, r: 20, t: 14, b: 22 };
    if (traces.length === 0) return null;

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

    return { W, H, pad, cLossPath, gLossPath, maxL, yAt };
  }, [experiment]);

  const syncPct =
    syncStatus && syncStatus.totalUniverse > 0
      ? Math.min(100, Math.round((syncStatus.cachedCount / syncStatus.totalUniverse) * 100))
      : 0;

  return (
    <div className="space-y-6">
      {/* Full-Market 5Y Yahoo Finance Cache Status Banner */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Database className="w-4 h-4 text-sky-400" />
              全市場五年期歷史日線快取庫（已沿用現有快取，不重抓資料）
            </div>
            <p className="text-xs text-slate-400 font-mono-tabular">
              已快取 {syncStatus?.cachedCount ?? 0} / {syncStatus?.totalUniverse ?? 0} 檔上市櫃公司（{syncPct}%） ·
              合格訓練樣本 {syncStatus?.eligibleCount ?? 0} 檔 · 交易日不足排除 {syncStatus?.excludedNewCount ?? 0} 檔
              {syncStatus?.running && syncStatus.currentBatchTicker
                ? ` · 正在批次下載：${syncStatus.currentBatchTicker}`
                : ''}
            </p>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {syncStatus?.running ? (
              <button
                type="button"
                onClick={onPauseFullSync}
                className="px-3.5 py-1.5 text-xs font-medium bg-amber-500 text-slate-950 rounded-md hover:bg-amber-400 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
              >
                <Pause className="w-3.5 h-3.5" />
                暫停全市場抓檔
              </button>
            ) : (
              <button
                type="button"
                onClick={onStartFullSync}
                className="px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5 text-sky-400" />
                背景抓齊其餘未快取公司（選用）
              </button>
            )}
          </div>
        </div>

        <div className="w-full h-1.5 bg-[#090D16] rounded-full overflow-hidden border border-slate-800">
          <div
            className="h-full bg-sky-500 transition-all duration-300"
            style={{ width: `${syncPct}%` }}
          />
        </div>
      </section>

      {trainingError && (
        <div className="p-3.5 bg-rose-950/40 border border-rose-900/70 rounded-md text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{trainingError}</span>
        </div>
      )}

      {/* Main Split: Unified Architecture & Timeline Configuration (Left) + Real Convergence (Right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <section className="xl:col-span-4 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between space-y-5">
          <div className="space-y-4">
            <div className="border-b border-slate-800/80 pb-3">
              <h2 className="text-sm font-semibold text-slate-100">
                04. 強化學習實驗室（因子 B 對照 × 因子 C 架構）
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5 font-mono-tabular">
                鎖定因子 A 分群，統一因子 C 架構同步訓練群組 1～{clusteringConfig.k} 模型與未分群之對照模型
              </p>
            </div>

            {/* Active Clustering Config Sync Banner */}
            <div className="p-3 bg-[#0D131F] border border-slate-800 rounded-md flex items-center justify-between gap-2 text-[11px]">
              <div className="text-slate-300">
                <span className="text-slate-400">目前套用分群：</span>
                <span className="text-sky-400 font-medium">
                  K={clusteringConfig.k} · {CLUSTERING_ALGORITHMS[clusteringConfig.algorithm].label}
                </span>
              </div>
              <button
                type="button"
                onClick={onNavigateToClusteringDiag}
                className="text-sky-400 hover:text-sky-300 whitespace-nowrap shrink-0 cursor-pointer"
              >
                修改分群 →
              </button>
            </div>

            {/* Unified RL Architecture Selector (4 Real Architectures) */}
            <div className="space-y-2.5 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-200 font-medium">
                  統一模型架構（{clusteringConfig.k + 1} 組模型共用）
                </span>
                <span className="text-[11px] font-mono-tabular text-sky-400">
                  {selectedArchMeta.citationRef}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {ARCH_OPTIONS.map((archId) => {
                  const meta = RL_ARCHITECTURES[archId];
                  const isActive = rlArchitecture === archId;
                  return (
                    <button
                      key={archId}
                      type="button"
                      onClick={() => setRlArchitecture(archId)}
                      className={`px-2.5 py-2 text-left rounded border text-[11px] transition-colors cursor-pointer ${
                        isActive
                          ? 'bg-sky-500/15 border-sky-500 text-slate-50 font-medium'
                          : 'bg-[#090D16] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                      }`}
                    >
                      <div className="truncate">{meta.shortName}</div>
                      <div className="text-[10px] text-slate-500 truncate mt-0.5">
                        {meta.paradigm.split(' ')[0]}
                      </div>
                    </button>
                  );
                })}
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed pt-1 border-t border-slate-800/70">
                {selectedArchMeta.updateRuleSummary}
              </p>
            </div>

            {/* 3-Way Split Controls with Explicit Start -> End Dates */}
            <div className="space-y-3 bg-[#0D131F] border border-slate-800 rounded-md p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-200 font-medium">時間軸切分比例與起訖始末</span>
                <span className="font-mono-tabular text-[11px] text-sky-400">
                  {trainPct}% / {testPct}% / {reservePct}%
                </span>
              </div>

              {/* Visual Proportional Timeline Bar */}
              <div className="w-full h-2.5 rounded overflow-hidden flex border border-slate-800 bg-[#090D16]">
                <div className="bg-sky-500 h-full" style={{ width: `${trainPct}%` }} title={`訓練集 ${trainPct}%`} />
                <div className="bg-amber-500 h-full" style={{ width: `${testPct}%` }} title={`測試集 ${testPct}%`} />
                <div className="bg-violet-500 h-full" style={{ width: `${reservePct}%` }} title={`近期保留集 ${reservePct}%`} />
              </div>

              <div>
                <div className="flex justify-between text-[11px] mb-1">
                  <span className="text-sky-400 font-medium">訓練集 ({trainPct}%)</span>
                  <span className="font-mono-tabular text-slate-300">
                    {splitPreview ? `${splitPreview.trainStart} → ${splitPreview.trainEnd} (${splitPreview.trainDays}日)` : '--'}
                  </span>
                </div>
                <input
                  type="range"
                  min={40}
                  max={75}
                  step={5}
                  value={trainPct}
                  onChange={(e) => handleTrainPctChange(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-[11px] mb-1">
                  <span className="text-amber-400 font-medium">測試集 ({testPct}%)</span>
                  <span className="font-mono-tabular text-slate-300">
                    {splitPreview ? `${splitPreview.testStart} → ${splitPreview.testEnd} (${splitPreview.testDays}日)` : '--'}
                  </span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={Math.max(10, 95 - trainPct)}
                  step={5}
                  value={testPct}
                  onChange={(e) => handleTestPctChange(Number(e.target.value))}
                  className="w-full accent-amber-500 cursor-pointer"
                />
              </div>

              <div className="flex justify-between text-[11px] pt-1.5 border-t border-slate-800/70">
                <span className="text-violet-400 font-medium">近期保留集 ({reservePct}%)</span>
                <span className="font-mono-tabular text-slate-300">
                  {splitPreview ? `${splitPreview.reserveStart} → ${splitPreview.reserveEnd} (${splitPreview.reserveDays}日)` : '--'}
                </span>
              </div>
            </div>

            {/* Exclusion Threshold & RL Hyperparameters */}
            <div className="space-y-2.5">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">排除新企業門檻（最低交易日）</span>
                  <span className="font-mono-tabular text-sky-400">{minTradingDays} 日</span>
                </div>
                <input
                  type="range"
                  min={350}
                  max={1050}
                  step={50}
                  value={minTradingDays}
                  onChange={(e) => setMinTradingDays(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">逐股路徑遍歷輪數 (Passes)</span>
                  <span className="font-mono-tabular text-sky-400">{passes} 輪</span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={16}
                  step={1}
                  value={passes}
                  onChange={(e) => setPasses(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">學習率 Learning Rate (α)</span>
                  <span className="font-mono-tabular text-sky-400">{learningRate.toFixed(4)}</span>
                </div>
                <input
                  type="range"
                  min={0.001}
                  max={0.025}
                  step={0.001}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">折扣因子 Discount (γ)</span>
                  <span className="font-mono-tabular text-sky-400">{gamma.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.7}
                  max={0.99}
                  step={0.01}
                  value={gamma}
                  onChange={(e) => setGamma(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">交易滑價與稅費成本 (bps)</span>
                  <span className="font-mono-tabular text-sky-400">{txCostBps} bps</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={40}
                  step={2}
                  value={txCostBps}
                  onChange={(e) => setTxCostBps(Number(e.target.value))}
                  className="w-full accent-sky-500 cursor-pointer"
                />
              </div>
            </div>
          </div>

          <button
            type="button"
            disabled={trainingBusy}
            onClick={handleTriggerTrain}
            className="w-full px-4 py-2.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-60 transition-colors inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            {trainingBusy ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                正在以 {selectedArchMeta.shortName} 訓練群組 1～{clusteringConfig.k} 模型與未分群之對照模型...
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                以統一架構 ({selectedArchMeta.shortName}) 執行訓練
              </>
            )}
          </button>
        </section>

        {/* Right: Convergence Curves & Cluster Breakdown */}
        <section className="xl:col-span-8 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                真實逐輪收斂曲線（統一架構 {experimentArchMeta.shortName}）：{activeCluster?.modelName ?? '群組 1 模型'} vs. 未分群之對照模型
              </h3>
              <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
                {experiment
                  ? `訓練期 ${experiment.splitBoundaries.trainStart} ~ ${experiment.splitBoundaries.trainEnd} (${experiment.splitBoundaries.trainDays} 日) · ${experiment.eligibleStockCount} 檔合格 · 耗時 ${experiment.durationMs} ms`
                  : '載入中...'}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {(experiment?.clusters ?? []).map((c) => (
                <button
                  key={c.clusterId}
                  type="button"
                  onClick={() => onSelectClusterId(c.clusterId)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                    selectedClusterId === c.clusterId
                      ? 'bg-[#161F30] text-slate-50 border-sky-500'
                      : 'bg-[#090D16] text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-xs shrink-0"
                    style={{ backgroundColor: c.color }}
                  />
                  {c.modelName}
                </button>
              ))}
            </div>
          </div>

          <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2">
              <span className="text-slate-300 font-medium">
                訓練集平均單步獎勵（Pass-by-Pass Average Step Reward）
              </span>
              <div className="flex items-center gap-4 text-[11px]">
                <span className="inline-flex items-center gap-1.5 text-sky-400">
                  <span className="w-3 h-0.5 bg-sky-400 inline-block" /> {activeCluster?.modelName ?? '群組 1 模型'}（群內 {activeCluster?.memberCount ?? 0} 檔路徑）
                </span>
                <span className="inline-flex items-center gap-1.5 text-amber-400">
                  <span className="w-3 h-0.5 bg-amber-400 inline-block" /> 未分群之對照模型（全市場 {experiment?.eligibleStockCount ?? 0} 檔路徑）
                </span>
              </div>
            </div>

            {convergenceSvg ? (
              <svg viewBox={`0 0 ${convergenceSvg.W} ${convergenceSvg.H}`} className="w-full h-[225px]">
                {convergenceSvg.yTicks.map((t, i) => (
                  <g key={i}>
                    <line
                      x1={convergenceSvg.pad.l}
                      y1={t.y}
                      x2={convergenceSvg.W - convergenceSvg.pad.r}
                      y2={t.y}
                      stroke="rgba(148,163,184,0.1)"
                    />
                    <text
                      x={convergenceSvg.pad.l - 6}
                      y={t.y + 3}
                      textAnchor="end"
                      fill="#64748B"
                      fontSize="9"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {t.val.toFixed(3)}
                    </text>
                  </g>
                ))}
                <line
                  x1={convergenceSvg.pad.l}
                  y1={convergenceSvg.zeroY}
                  x2={convergenceSvg.W - convergenceSvg.pad.r}
                  y2={convergenceSvg.zeroY}
                  stroke="rgba(148,163,184,0.28)"
                  strokeDasharray="3 3"
                />
                {convergenceSvg.traces.map((tr, i) => (
                  <text
                    key={tr.pass}
                    x={convergenceSvg.xAt(i)}
                    y={convergenceSvg.H - 8}
                    textAnchor="middle"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    P{tr.pass}
                  </text>
                ))}
                <path d={convergenceSvg.gPath} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
                <path d={convergenceSvg.cPath} fill="none" stroke="#38BDF8" strokeWidth="2.5" />
              </svg>
            ) : (
              <div className="h-[225px] flex items-center justify-center text-xs text-slate-400">
                等待執行訓練...
              </div>
            )}
          </div>

          {/* TD-Loss & Active Cluster Constituent Summary */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 bg-[#0D131F] border border-slate-800 rounded-md p-3">
              <div className="text-xs text-slate-300 font-medium mb-1">
                TD / Advantage 誤差收斂曲線（群組 1～{experiment?.config.clustering.k ?? clusteringConfig.k} 平均 vs. 未分群之對照模型）
              </div>
              {lossSvg && (
                <svg viewBox={`0 0 ${lossSvg.W} ${lossSvg.H}`} className="w-full h-[110px]">
                  <text
                    x={lossSvg.pad.l - 6}
                    y={lossSvg.pad.t + 8}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {lossSvg.maxL.toFixed(2)}
                  </text>
                  <path d={lossSvg.gLossPath} fill="none" stroke="#F59E0B" strokeWidth="1.6" strokeDasharray="3 3" />
                  <path d={lossSvg.cLossPath} fill="none" stroke="#A78BFA" strokeWidth="2.1" />
                </svg>
              )}
            </div>

            <div className="lg:col-span-6 bg-[#0D131F] border border-slate-800 rounded-md p-3 flex flex-col justify-between space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  {activeCluster?.modelName} 訓練個股（共 {activeCluster?.memberCount ?? 0} 檔）
                </span>
                <span className="font-mono-tabular text-[11px] text-slate-400">
                  年化波動 {activeCluster?.centroid.annualVolPct.toFixed(1)}%
                </span>
              </div>
              <p className="text-[11px] text-slate-400 font-mono-tabular leading-relaxed">
                {activeCluster?.memberCodes.slice(0, 18).join(' · ')}
                {(activeCluster?.memberCount ?? 0) > 18
                  ? ` ...等 ${(activeCluster?.memberCount ?? 0) - 18} 檔`
                  : ''}
              </p>
              <div className="pt-2 border-t border-slate-800/70 flex items-center justify-between text-[11px]">
                <span className="text-slate-400">
                  排除新創／交易日不足企業：{experiment?.excludedStockCount ?? 0} 檔
                </span>
                {(experiment?.excludedStockCount ?? 0) > 0 && (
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

          {showExcludedList && experiment && experiment.excludedSample.length > 0 && (
            <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 text-xs space-y-2">
              <div className="font-medium text-amber-400">
                因交易歷史不足（&lt; {experiment.config.minTradingDays} 日）被排除之新掛牌／資料不足企業：
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 font-mono-tabular text-[11px]">
                {experiment.excludedSample.slice(0, 12).map((ex) => (
                  <div key={ex.code} className="p-2 bg-[#111827] border border-slate-800 rounded">
                    <span className="text-slate-100 font-semibold">{ex.code}</span>{' '}
                    <span className="font-sans text-slate-300">{ex.name}</span>
                    <div className="text-slate-400 mt-0.5">
                      {ex.barCount} 交易日 · 上市日 {ex.listingDate}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
