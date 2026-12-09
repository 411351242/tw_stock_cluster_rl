import React, { useEffect, useMemo, useState } from 'react';
import { Play, RefreshCw, AlertCircle, ChevronDown, ChevronUp, Search } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RealExperimentResult,
  StockTrainingProfileResponse,
  TrainConfig,
} from '../shared/quantModel';

interface RLTrainingLabProps {
  experiment: RealExperimentResult | null;
  clusteringConfig: ClusteringConfig;
  selectedClusterId: number;
  onSelectClusterId: (id: number) => void;
  trainingBusy: boolean;
  trainingError: string | null;
  onRunTraining: (config: TrainConfig) => Promise<void>;
  onNavigateToClusteringDiag?: () => void;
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
  selectedClusterId,
  onSelectClusterId,
  trainingBusy,
  trainingError,
  onRunTraining,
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

  // Per-Enterprise RL Training Directory & Inspector State
  const [stockSearch, setStockSearch] = useState('');
  const [stockClusterFilter, setStockClusterFilter] = useState<number | 'all'>('all');
  const [stockSortBy, setStockSortBy] = useState<
    'reward_delta' | 'final_reward' | 'test_outperf' | 'code'
  >('reward_delta');
  const [selectedStockCode, setSelectedStockCode] = useState<string>('2330');
  const [stockProfile, setStockProfile] = useState<StockTrainingProfileResponse | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [weightActionTab, setWeightActionTab] = useState<0 | 1 | 2>(2);

  useEffect(() => {
    if (!experiment?.config) return;
    setRlArchitecture(experiment.config.rlArchitecture);
    setTrainPct(experiment.config.trainPct);
    setTestPct(experiment.config.testPct);
    setMinTradingDays(experiment.config.minTradingDays);
    setLearningRate(experiment.config.learningRate);
    setGamma(experiment.config.gamma);
    setPasses(experiment.config.passes);
    setTxCostBps(experiment.config.txCostBps);
  }, [experiment?.runId, experiment?.config]);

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

  const filteredStockRows = useMemo(() => {
    const all = experiment?.stockResults ?? [];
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
  }, [experiment?.stockResults, stockSearch, stockClusterFilter, stockSortBy]);

  useEffect(() => {
    const all = experiment?.stockResults ?? [];
    if (all.length === 0) return;
    if (!all.some((r) => r.code === selectedStockCode)) {
      const preferred =
        all.find((r) => r.code === '2330') ??
        all.find((r) => r.clusterId === selectedClusterId) ??
        all[0];
      if (preferred) setSelectedStockCode(preferred.code);
    }
  }, [experiment?.runId, experiment?.stockResults, selectedClusterId, selectedStockCode]);

  useEffect(() => {
    if (!experiment || !selectedStockCode) return;
    if (!experiment.stockResults.some((r) => r.code === selectedStockCode)) return;
    let cancelled = false;
    setProfileLoading(true);
    setProfileError(null);
    fetch(`/api/rl/stock-training/${encodeURIComponent(selectedStockCode)}`)
      .then(async (res) => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '無法載入個股訓練歷程');
        return data as StockTrainingProfileResponse;
      })
      .then((data) => {
        if (!cancelled) {
          setStockProfile(data);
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
  }, [experiment?.runId, selectedStockCode, experiment]);

  const stockRewardSvg = useMemo(() => {
    const series = stockProfile?.passSeries ?? [];
    if (series.length === 0) return null;
    const W = 540;
    const H = 175;
    const pad = { l: 48, r: 16, t: 16, b: 26 };
    const vals = series.flatMap((p) => [p.clusterAvgReward, p.gammaAvgReward]);
    const minY = Math.min(-0.08, Math.min(...vals) - 0.04);
    const maxY = Math.max(0.12, Math.max(...vals) + 0.04);
    const spanY = Math.max(0.05, maxY - minY);
    const xAt = (i: number) => pad.l + (i / Math.max(1, series.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);
    const cPath = series
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterAvgReward).toFixed(1)}`)
      .join(' ');
    const gPath = series
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.gammaAvgReward).toFixed(1)}`)
      .join(' ');
    return { W, H, pad, series, xAt, yAt, zeroY: yAt(0), minY, maxY, cPath, gPath };
  }, [stockProfile]);

  const stockQSvg = useMemo(() => {
    const series = stockProfile?.passSeries ?? [];
    if (series.length === 0) return null;
    const W = 540;
    const H = 175;
    const pad = { l: 48, r: 16, t: 16, b: 26 };
    const vals = series.flatMap((p) => [p.clusterQDef, p.clusterQCash, p.clusterQLong]);
    const minY = Math.min(0, Math.min(...vals) - 0.05);
    const maxY = Math.max(0.15, Math.max(...vals) + 0.05);
    const spanY = Math.max(0.05, maxY - minY);
    const xAt = (i: number) => pad.l + (i / Math.max(1, series.length - 1)) * (W - pad.l - pad.r);
    const yAt = (v: number) => H - pad.b - ((v - minY) / spanY) * (H - pad.t - pad.b);
    const defPath = series
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQDef).toFixed(1)}`)
      .join(' ');
    const cashPath = series
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQCash).toFixed(1)}`)
      .join(' ');
    const longPath = series
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p.clusterQLong).toFixed(1)}`)
      .join(' ');
    return { W, H, pad, series, xAt, yAt, zeroY: yAt(0), minY, maxY, defPath, cashPath, longPath };
  }, [stockProfile]);

  const clusterColorMap = useMemo(() => {
    const map = new Map<number, string>();
    for (const c of experiment?.clusters ?? []) map.set(c.clusterId, c.color);
    return map;
  }, [experiment?.clusters]);

  return (
    <div className="space-y-6">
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

      {/* Per-Enterprise RL Training Directory + Pre/Post Weights & Q-Value Inspector */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div className="space-y-1">
            <h3 className="text-base font-semibold text-slate-50">
              個別企業強化學習訓練視覺化（全體合格企業搜尋與訓練前後對照）
            </h3>
            <p className="text-xs text-slate-400">
              共 {(experiment?.stockResults.length ?? 0).toLocaleString()} 檔合格企業 · 點選任一企業列可展開訓練前後策略權重、三動作 Q 值偏好與逐輪訓練收斂曲線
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

        {/* Cluster Filter Row */}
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
            全部企業 ({experiment?.stockResults.length ?? 0})
          </button>
          {(experiment?.clusters ?? []).map((c) => (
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

        {/* Full-Universe Enterprise Training Table */}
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
                {filteredStockRows.map((row) => {
                  const isSel = row.code === selectedStockCode;
                  const cColor = clusterColorMap.get(row.clusterId) ?? '#38BDF8';
                  const hasTrainStats = typeof row.trainFinalReward === 'number';
                  const delta = row.trainRewardDelta ?? 0;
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
                      </td>
                      <td className="py-2 px-3 text-slate-400 whitespace-nowrap">{row.sector}</td>
                      <td className="py-2 px-3 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5 text-slate-300">
                          <span
                            className="w-2 h-2 rounded-xs shrink-0"
                            style={{ backgroundColor: cColor }}
                          />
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
          {profileError && (
            <div className="p-3 bg-rose-950/40 border border-rose-900/70 rounded text-xs text-rose-300 flex items-center justify-between gap-3">
              <span>{profileError}</span>
              <button
                type="button"
                onClick={() => setSelectedStockCode((c) => c)}
                className="px-2.5 py-1 bg-rose-900/50 text-rose-100 rounded hover:bg-rose-800/60 cursor-pointer whitespace-nowrap"
              >
                重新載入
              </button>
            </div>
          )}

          {profileLoading && !stockProfile ? (
            <div className="space-y-4">
              <div className="h-6 w-72 bg-slate-800/70 rounded animate-pulse" />
              <div className="h-44 bg-slate-800/40 rounded animate-pulse" />
            </div>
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
                  {profileLoading ? ' · 更新中...' : ''}
                </div>
              </div>

              {/* A. Pre-Training (Pass 1) vs Post-Training (Final Pass) Q-Value & Action Preference */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">
                      訓練前後三動作平均 Q 值 / 分數對照
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono-tabular">
                      Pass 1 探索初期 → Pass {stockProfile.passes} 收斂後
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
                        <div
                          key={act.idx}
                          className="p-2.5 bg-[#090D16] border border-slate-800/80 rounded space-y-1.5"
                        >
                          <div className="flex items-center justify-between">
                            <span className={`font-medium ${act.textCls}`}>{act.label}</span>
                            <div className="font-mono-tabular text-[11px] flex items-center gap-2">
                              <span className="text-slate-400">
                                初始 {qBefore.toFixed(3)} → 收斂{' '}
                                <strong className="text-slate-100">{qAfter.toFixed(3)}</strong>
                              </span>
                              <span
                                className={qDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'}
                              >
                                ({qDelta >= 0 ? '+' : ''}
                                {qDelta.toFixed(3)})
                              </span>
                              <span className="text-slate-500">·</span>
                              <span className="text-amber-400">
                                對照 {gAfter.toFixed(3)}
                              </span>
                            </div>
                          </div>
                          <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden flex">
                            <div
                              className={`${act.accent} h-full transition-all`}
                              style={{
                                width: `${Math.min(100, Math.max(4, Math.abs(qAfter) * 140))}%`,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Action Distribution Shift Pass 1 -> Final Pass + Single-Stock Reward Shift */}
                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">
                      訓練期動作佔比演變與獎勵提升
                    </span>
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
                        <span>Pass 1（初始高探索 ε=0.32）</span>
                        <span>
                          防禦 {stockProfile.preVsPost.pass1.clusterActionPct[0].toFixed(1)}% · 觀望{' '}
                          {stockProfile.preVsPost.pass1.clusterActionPct[1].toFixed(1)}% · 做多{' '}
                          {stockProfile.preVsPost.pass1.clusterActionPct[2].toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-3 rounded overflow-hidden flex border border-slate-800">
                        <div
                          className="bg-rose-500/80"
                          style={{
                            width: `${stockProfile.preVsPost.pass1.clusterActionPct[0]}%`,
                          }}
                        />
                        <div
                          className="bg-slate-600"
                          style={{
                            width: `${stockProfile.preVsPost.pass1.clusterActionPct[1]}%`,
                          }}
                        />
                        <div
                          className="bg-sky-500"
                          style={{
                            width: `${stockProfile.preVsPost.pass1.clusterActionPct[2]}%`,
                          }}
                        />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-300 font-mono-tabular">
                        <span>Pass {stockProfile.passes}（收斂期 ε=0.03）</span>
                        <span>
                          防禦 {stockProfile.preVsPost.finalPass.clusterActionPct[0].toFixed(1)}% ·
                          觀望 {stockProfile.preVsPost.finalPass.clusterActionPct[1].toFixed(1)}% ·
                          做多 {stockProfile.preVsPost.finalPass.clusterActionPct[2].toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-3 rounded overflow-hidden flex border border-slate-800">
                        <div
                          className="bg-rose-500"
                          style={{
                            width: `${stockProfile.preVsPost.finalPass.clusterActionPct[0]}%`,
                          }}
                        />
                        <div
                          className="bg-slate-500"
                          style={{
                            width: `${stockProfile.preVsPost.finalPass.clusterActionPct[1]}%`,
                          }}
                        />
                        <div
                          className="bg-sky-400"
                          style={{
                            width: `${stockProfile.preVsPost.finalPass.clusterActionPct[2]}%`,
                          }}
                        />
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

              {/* B. 8-Feature Pre/Post Strategy Weights & Enterprise State Exposure */}
              <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h5 className="text-xs font-semibold text-slate-100">
                      個股訓練前後 8 維狀態特徵策略權重對照與企業狀態實質曝險 (φ × w)
                    </h5>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      顯示訓練前零初始化（0.000）至收斂後的策略權重，並乘上 {stockProfile.code} 訓練期平均狀態特徵 φ 計算該企業實質決策貢獻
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
                            <td className="py-2 px-3 text-right text-slate-500">
                              {wBefore.toFixed(3)}
                            </td>
                            <td
                              className={`py-2 px-3 text-right font-medium ${
                                wAfter >= 0 ? 'text-sky-300' : 'text-rose-300'
                              }`}
                            >
                              {wAfter >= 0 ? '+' : ''}
                              {wAfter.toFixed(3)}
                            </td>
                            <td className="py-2 px-3 text-right text-amber-400/90">
                              {gAfter >= 0 ? '+' : ''}
                              {gAfter.toFixed(3)}
                            </td>
                            <td
                              className={`py-2 px-3 text-right font-semibold ${
                                expAfter >= 0 ? 'text-emerald-400' : 'text-rose-400'
                              }`}
                            >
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

              {/* C. Dual Per-Enterprise Pass-by-Pass Training Curves */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">
                      {stockProfile.code} 逐輪訓練步獎勵曲線
                    </span>
                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-sky-400">分群模型</span>
                      <span className="text-amber-400">未分群對照</span>
                    </div>
                  </div>
                  {stockRewardSvg && (
                    <svg
                      viewBox={`0 0 ${stockRewardSvg.W} ${stockRewardSvg.H}`}
                      className="w-full h-[170px]"
                    >
                      <line
                        x1={stockRewardSvg.pad.l}
                        y1={stockRewardSvg.zeroY}
                        x2={stockRewardSvg.W - stockRewardSvg.pad.r}
                        y2={stockRewardSvg.zeroY}
                        stroke="rgba(148,163,184,0.25)"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={stockRewardSvg.pad.l - 6}
                        y={stockRewardSvg.pad.t + 6}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="9"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {stockRewardSvg.maxY.toFixed(2)}
                      </text>
                      <text
                        x={stockRewardSvg.pad.l - 6}
                        y={stockRewardSvg.H - stockRewardSvg.pad.b}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="9"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {stockRewardSvg.minY.toFixed(2)}
                      </text>
                      {stockRewardSvg.series.map((pt, i) => (
                        <text
                          key={pt.pass}
                          x={stockRewardSvg.xAt(i)}
                          y={stockRewardSvg.H - 8}
                          textAnchor="middle"
                          fill="#64748B"
                          fontSize="9"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          P{pt.pass}
                        </text>
                      ))}
                      <path
                        d={stockRewardSvg.gPath}
                        fill="none"
                        stroke="#F59E0B"
                        strokeWidth="1.8"
                        strokeDasharray="4 3"
                      />
                      <path d={stockRewardSvg.cPath} fill="none" stroke="#38BDF8" strokeWidth="2.3" />
                    </svg>
                  )}
                </div>

                <div className="bg-[#111827] border border-slate-800 rounded-md p-4 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">
                      {stockProfile.code} 三動作平均 Q 值逐輪分化軌跡
                    </span>
                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-sky-400">做多 (+1)</span>
                      <span className="text-slate-300">觀望 (0)</span>
                      <span className="text-rose-400">防禦 (-1)</span>
                    </div>
                  </div>
                  {stockQSvg && (
                    <svg viewBox={`0 0 ${stockQSvg.W} ${stockQSvg.H}`} className="w-full h-[170px]">
                      <line
                        x1={stockQSvg.pad.l}
                        y1={stockQSvg.zeroY}
                        x2={stockQSvg.W - stockQSvg.pad.r}
                        y2={stockQSvg.zeroY}
                        stroke="rgba(148,163,184,0.25)"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={stockQSvg.pad.l - 6}
                        y={stockQSvg.pad.t + 6}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="9"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {stockQSvg.maxY.toFixed(2)}
                      </text>
                      <text
                        x={stockQSvg.pad.l - 6}
                        y={stockQSvg.H - stockQSvg.pad.b}
                        textAnchor="end"
                        fill="#64748B"
                        fontSize="9"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {stockQSvg.minY.toFixed(2)}
                      </text>
                      {stockQSvg.series.map((pt, i) => (
                        <text
                          key={pt.pass}
                          x={stockQSvg.xAt(i)}
                          y={stockQSvg.H - 8}
                          textAnchor="middle"
                          fill="#64748B"
                          fontSize="9"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          P{pt.pass}
                        </text>
                      ))}
                      <path d={stockQSvg.defPath} fill="none" stroke="#FB7185" strokeWidth="1.8" />
                      <path
                        d={stockQSvg.cashPath}
                        fill="none"
                        stroke="#94A3B8"
                        strokeWidth="1.6"
                        strokeDasharray="3 3"
                      />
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
