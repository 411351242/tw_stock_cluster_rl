import React, { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  Download,
  FileText,
  GitBranch,
  Grid,
  Layers,
  Menu,
  RefreshCw,
  Sliders,
  X,
} from 'lucide-react';
import {
  ACADEMIC_CITATIONS,
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  ClusteringDiagnostics,
  CrossFactorJobStatus,
  DEFAULT_CLUSTERING_CONFIG,
  DataSyncStatus,
  MarketUniverseResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
  TrainConfig,
} from './shared/quantModel';
import { OverviewSection } from './components/OverviewSection';
import { ClusteringDiagnosticsSection } from './components/ClusteringDiagnosticsSection';
import { ClusteringExplorer } from './components/ClusteringExplorer';
import { RLTrainingLab } from './components/RLTrainingLab';
import { DecisionAttributionSection } from './components/DecisionAttributionSection';
import { CrossFactorMatrixSection } from './components/CrossFactorMatrixSection';
import { BacktestComparison } from './components/BacktestComparison';
import { NLPCitationsSection } from './components/NLPCitationsSection';
import { DataPipelineSection } from './components/DataPipelineSection';

export type ReportTab =
  | 'overview'
  | 'clustering-diag'
  | 'clustering'
  | 'rl-lab'
  | 'attribution'
  | 'cross-matrix'
  | 'backtest'
  | 'nlp-citations'
  | 'data-pipeline';

const NAV_ITEMS: Array<{
  id: ReportTab;
  index: string;
  label: string;
  shortTitle: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { id: 'overview', index: '01', label: '01. 研究總覽與假說', shortTitle: '研究總覽與假說', icon: FileText },
  { id: 'clustering-diag', index: '02', label: '02. 分群實驗與診斷', shortTitle: '分群實驗與診斷', icon: Sliders },
  { id: 'clustering', index: '03', label: '03. 全市場分群光譜', shortTitle: '全市場分群光譜', icon: Layers },
  { id: 'rl-lab', index: '04', label: '04. 強化學習實驗室', shortTitle: '強化學習實驗室', icon: Cpu },
  { id: 'attribution', index: '05', label: '05. 模型決策歸因', shortTitle: '模型決策歸因', icon: GitBranch },
  { id: 'cross-matrix', index: '06', label: '06. 架構交叉因子分析', shortTitle: '架構交叉因子分析', icon: Grid },
  { id: 'backtest', index: '07', label: '07. 基準對比與回測', shortTitle: '基準對比與回測', icon: BarChart3 },
  { id: 'nlp-citations', index: '08', label: '08. 分群深度歸納與文獻', shortTitle: '分群深度歸納與文獻', icon: BookOpen },
  { id: 'data-pipeline', index: '09', label: '09. 原始與處理資料集', shortTitle: '原始與處理資料集', icon: Database },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ReportTab>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [universe, setUniverse] = useState<MarketUniverseResponse | null>(null);
  const [experiment, setExperiment] = useState<RealExperimentResult | null>(null);
  const [syncStatus, setSyncStatus] = useState<DataSyncStatus | null>(null);

  const [clusteringConfig, setClusteringConfig] = useState<ClusteringConfig>(
    DEFAULT_CLUSTERING_CONFIG
  );
  const [diagnostics, setDiagnostics] = useState<ClusteringDiagnostics | null>(null);
  const [diagnoseBusy, setDiagnoseBusy] = useState(false);
  const [diagnoseError, setDiagnoseError] = useState<string | null>(null);

  const [crossJob, setCrossJob] = useState<CrossFactorJobStatus | null>(null);

  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [trainingError, setTrainingError] = useState<string | null>(null);

  const [explorerClusterFilter, setExplorerClusterFilter] = useState<number | 'all'>('all');
  const [activeClusterId, setActiveClusterId] = useState<number>(0);

  const fetchAllInitial = useCallback(async (forceRefresh = false) => {
    if (forceRefresh) setSyncing(true);
    else setLoading(true);
    setErrorMsg(null);

    try {
      const [univRes, syncRes, expRes, crossRes] = await Promise.all([
        fetch(`/api/market/universe${forceRefresh ? '?refresh=1' : ''}`),
        fetch('/api/data/sync-status'),
        fetch('/api/rl/latest'),
        fetch('/api/rl/cross-matrix/status'),
      ]);

      const univData = await univRes.json();
      if (!univRes.ok) throw new Error(univData.error || '無法取得台股即時資料');
      setUniverse(univData as MarketUniverseResponse);

      if (syncRes.ok) {
        const syncData = await syncRes.json();
        setSyncStatus(syncData as DataSyncStatus);
      }

      if (expRes.ok) {
        const expData = (await expRes.json()) as RealExperimentResult;
        setExperiment(expData);
        if (expData.config?.clustering) {
          setClusteringConfig(expData.config.clustering);
        }
        if (expData.clusteringDiagnostics) {
          setDiagnostics(expData.clusteringDiagnostics);
        }
      }

      if (crossRes.ok) {
        const crossData = (await crossRes.json()) as CrossFactorJobStatus;
        setCrossJob(crossData);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '資料同步失敗');
    } finally {
      setLoading(false);
      setSyncing(false);
    }
  }, []);

  useEffect(() => {
    fetchAllInitial(false);
  }, [fetchAllInitial]);

  // Poll sync-status every 2.5s while background full-market download is running
  useEffect(() => {
    if (!syncStatus?.running) return;
    const id = window.setInterval(async () => {
      try {
        const res = await fetch(
          `/api/data/sync-status?minTradingDays=${experiment?.config.minTradingDays ?? 750}`
        );
        if (res.ok) {
          const data = (await res.json()) as DataSyncStatus;
          setSyncStatus(data);
        }
      } catch {
        // ignore transient poll error
      }
    }, 2500);
    return () => window.clearInterval(id);
  }, [syncStatus?.running, experiment?.config.minTradingDays]);

  // Poll cross-matrix status every 1.5s while background 4xK benchmark is running
  useEffect(() => {
    if (!crossJob?.running) return;
    const id = window.setInterval(async () => {
      try {
        const res = await fetch('/api/rl/cross-matrix/status');
        if (res.ok) {
          const data = (await res.json()) as CrossFactorJobStatus;
          setCrossJob(data);
        }
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => window.clearInterval(id);
  }, [crossJob?.running]);

  const handleRunDiagnose = async (cfg: ClusteringConfig) => {
    setDiagnoseBusy(true);
    setDiagnoseError(null);
    setClusteringConfig(cfg);
    try {
      const res = await fetch('/api/clustering/diagnose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clustering: cfg,
          trainPct: experiment?.config.trainPct ?? 60,
          testPct: experiment?.config.testPct ?? 25,
          minTradingDays: experiment?.config.minTradingDays ?? 750,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || '分群診斷運算失敗');
      }
      setDiagnostics(data as ClusteringDiagnostics);
    } catch (err) {
      setDiagnoseError(err instanceof Error ? err.message : '分群診斷發生錯誤');
    } finally {
      setDiagnoseBusy(false);
    }
  };

  const handleApplyClusteringAndGoToRL = async (cfg: ClusteringConfig) => {
    await handleRunDiagnose(cfg);
    setActiveClusterId(0);
    setActiveTab('rl-lab');
  };

  const handleRunTraining = async (config: TrainConfig) => {
    setTrainingBusy(true);
    setTrainingError(null);
    try {
      const res = await fetch('/api/rl/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || '訓練執行失敗');
      }
      const expData = data as RealExperimentResult;
      setExperiment(expData);
      if (expData.config?.clustering) {
        setClusteringConfig(expData.config.clustering);
      }
      if (expData.clusteringDiagnostics) {
        setDiagnostics(expData.clusteringDiagnostics);
      }
      if (activeClusterId >= expData.clusters.length) {
        setActiveClusterId(0);
      }
      if (
        typeof explorerClusterFilter === 'number' &&
        explorerClusterFilter >= expData.clusters.length
      ) {
        setExplorerClusterFilter('all');
      }

      const syncRes = await fetch(`/api/data/sync-status?minTradingDays=${config.minTradingDays}`);
      if (syncRes.ok) {
        setSyncStatus((await syncRes.json()) as DataSyncStatus);
      }
    } catch (err) {
      setTrainingError(err instanceof Error ? err.message : '訓練發生錯誤');
    } finally {
      setTrainingBusy(false);
    }
  };

  const handleStartCrossMatrix = async (passesPerArch: number) => {
    try {
      const res = await fetch('/api/rl/cross-matrix/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rlArchitecture: experiment?.config.rlArchitecture ?? 'TD_Q_LEARNING',
          trainPct: experiment?.config.trainPct ?? 60,
          testPct: experiment?.config.testPct ?? 25,
          minTradingDays: experiment?.config.minTradingDays ?? 750,
          passes: passesPerArch,
          learningRate: experiment?.config.learningRate ?? 0.045,
          gamma: experiment?.config.gamma ?? 0.9,
          txCostBps: experiment?.config.txCostBps ?? 15,
          clustering: clusteringConfig,
        }),
      });
      if (res.ok) {
        const statusRes = await fetch('/api/rl/cross-matrix/status');
        if (statusRes.ok) {
          setCrossJob((await statusRes.json()) as CrossFactorJobStatus);
        }
      }
    } catch {
      // ignore
    }
  };

  const handleStartFullSync = async () => {
    try {
      await fetch('/api/data/sync/start', { method: 'POST' });
      const res = await fetch(
        `/api/data/sync-status?minTradingDays=${experiment?.config.minTradingDays ?? 750}`
      );
      if (res.ok) {
        setSyncStatus((await res.json()) as DataSyncStatus);
      }
    } catch {
      // ignore
    }
  };

  const handlePauseFullSync = async () => {
    try {
      await fetch('/api/data/sync/pause', { method: 'POST' });
      const res = await fetch(
        `/api/data/sync-status?minTradingDays=${experiment?.config.minTradingDays ?? 750}`
      );
      if (res.ok) {
        setSyncStatus((await res.json()) as DataSyncStatus);
      }
    } catch {
      // ignore
    }
  };

  const handleSelectClusterAndNavigate = (
    clusterId: number,
    targetTab:
      | 'clustering-diag'
      | 'clustering'
      | 'rl-lab'
      | 'attribution'
      | 'cross-matrix'
      | 'backtest'
      | 'nlp-citations'
  ) => {
    setActiveClusterId(clusterId);
    if (targetTab === 'clustering') {
      setExplorerClusterFilter(clusterId);
    }
    setActiveTab(targetTab);
  };

  const handleExportReport = () => {
    const tradeDate = universe?.meta.tradeDate ?? new Date().toISOString().slice(0, 10);
    const archName = experiment
      ? RL_ARCHITECTURES[experiment.config.rlArchitecture].fullName
      : RL_ARCHITECTURES.TD_Q_LEARNING.fullName;
    const kCount = experiment?.config.clustering.k ?? clusteringConfig.k;
    const algoMeta =
      CLUSTERING_ALGORITHMS[
        experiment?.config.clustering.algorithm ?? clusteringConfig.algorithm
      ];
    const diag = experiment?.clusteringDiagnostics ?? diagnostics;

    const lines: string[] = [
      `# 台股五年期歷史分群診斷、1～${kCount} 號模型策略歸因與交叉因子研究報告`,
      ``,
      `- 交易資料截止日：${tradeDate}`,
      `- 統一實驗架構（1～${kCount} 號模型與 Gamma 共用）：${archName}`,
      `- 分群設定：K=${kCount} 群 · ${algoMeta.label} · 距離=${experiment?.config.clustering.distanceMetric ?? clusteringConfig.distanceMetric} · 標準化=${experiment?.config.clustering.standardization ?? clusteringConfig.standardization} · 動能窗口=${experiment?.config.clustering.momentumWindowDays ?? clusteringConfig.momentumWindowDays}日`,
      `- 全市場上市櫃清單：${universe?.meta.totalCount ?? 0} 檔（上市 ${universe?.meta.twseCount ?? 0} / 上櫃 ${universe?.meta.tpexCount ?? 0}）`,
      `- 五年期訓練合格樣本：${experiment?.eligibleStockCount ?? 0} 檔（已排除掛牌未滿 ${experiment?.config.minTradingDays ?? 750} 交易日企業 ${experiment?.excludedStockCount ?? 0} 檔）`,
      `- 訓練集 (${experiment?.config.trainPct ?? 60}%)：${experiment?.splitBoundaries.trainStart ?? ''} ~ ${experiment?.splitBoundaries.trainEnd ?? ''}（${experiment?.splitBoundaries.trainDays ?? 0} 日）`,
      `- 測試集 (${experiment?.config.testPct ?? 25}%)：${experiment?.splitBoundaries.testStart ?? ''} ~ ${experiment?.splitBoundaries.testEnd ?? ''}（${experiment?.splitBoundaries.testDays ?? 0} 日）`,
      `- 近期保留集 (${experiment?.config.reservePct ?? 15}%)：${experiment?.splitBoundaries.reserveStart ?? ''} ~ ${experiment?.splitBoundaries.reserveEnd ?? ''}（${experiment?.splitBoundaries.reserveDays ?? 0} 日）`,
      ``,
    ];

    if (diag) {
      const bestElbowK =
        [...diag.elbowCurve].sort((a, b) => b.avgSilhouette - a.avgSilhouette)[0]?.k ??
        diag.config.k;
      lines.push(`## 一、分群幾何品質與診斷指標`);
      lines.push(`- 整體 Silhouette 係數：${diag.avgSilhouette.toFixed(4)}`);
      lines.push(`- Davies-Bouldin 指數：${diag.daviesBouldin.toFixed(4)}`);
      lines.push(
        `- 收斂迭代步數：${diag.iterationTrace.length} 輪（建議最佳輪廓群數 K=${bestElbowK}）`
      );
      lines.push(``);
    }

    lines.push(`## 二、整體樣本外實證結果（1～${kCount} 號分群模型 vs. Gamma 模型）`);
    lines.push(
      `- 測試集夏普比率：分群模型 **${experiment?.overallClusterRLTest.sharpeRatio.toFixed(2) ?? '--'}** vs. Gamma **${experiment?.overallGammaTest.sharpeRatio.toFixed(2) ?? '--'}**`
    );
    lines.push(
      `- 測試集方向準確率：分群模型 **${experiment?.overallClusterRLTest.directionalAccuracy.toFixed(2) ?? '--'}%** vs. Gamma **${experiment?.overallGammaTest.directionalAccuracy.toFixed(2) ?? '--'}%**`
    );
    lines.push(
      `- 近期保留集累積報酬：分群模型 **${experiment?.overallClusterRLReserve.cumulativeReturnPct.toFixed(2) ?? '--'}%** vs. Gamma **${experiment?.overallGammaReserve.cumulativeReturnPct.toFixed(2) ?? '--'}%**`
    );
    lines.push(``);

    lines.push(`## 三、1～${kCount} 號分群模型明細與決策動作分佈`);
    lines.push(``);

    for (const c of experiment?.clusters ?? []) {
      const policy = experiment?.policySnapshots?.clusterModels.find(
        (m) => m.clusterId === c.clusterId
      );
      lines.push(`### ${c.modelName}：${c.label}（${c.memberCount} 檔）`);
      lines.push(
        `- 測試集表現：夏普 ${c.testMetrics.sharpeRatio.toFixed(2)} (Gamma: ${c.gammaOnClusterTest.sharpeRatio.toFixed(2)}) · 累積報酬 ${c.testMetrics.cumulativeReturnPct.toFixed(2)}% (Gamma: ${c.gammaOnClusterTest.cumulativeReturnPct.toFixed(2)}%) · 準確率 ${c.testMetrics.directionalAccuracy.toFixed(1)}%`
      );
      lines.push(
        `- 近期保留集表現：夏普 ${c.reserveMetrics.sharpeRatio.toFixed(2)} (Gamma: ${c.gammaOnClusterReserve.sharpeRatio.toFixed(2)}) · 累積報酬 ${c.reserveMetrics.cumulativeReturnPct.toFixed(2)}% (Gamma: ${c.gammaOnClusterReserve.cumulativeReturnPct.toFixed(2)}%)`
      );
      if (policy) {
        lines.push(
          `- 策略動作分佈：多頭 +1 (${policy.avgActionFreqPct.long.toFixed(1)}%) / 觀望 0 (${policy.avgActionFreqPct.cash.toFixed(1)}%) / 防禦 -1 (${policy.avgActionFreqPct.defensive.toFixed(1)}%)`
        );
      }
      lines.push(``);
    }

    if (crossJob?.result) {
      const cm = crossJob.result;
      lines.push(`## 四、4 種 RL 架構 × ${cm.clusteringConfig.k} 聚落雙因子交叉實證矩陣`);
      lines.push(
        `- 最佳交叉組合：${cm.interactionStats.bestPairClusterName} × ${cm.interactionStats.bestPairArchName}（夏普 ${cm.interactionStats.bestPairSharpe.toFixed(2)}） · 全矩陣平均分群 Alpha：${cm.interactionStats.avgClusteringAlpha >= 0 ? '+' : ''}${cm.interactionStats.avgClusteringAlpha.toFixed(2)}`
      );
      for (const b of cm.bestFitByCluster) {
        lines.push(
          `- ${b.modelName}（${b.clusterLabel}）：最適配架構 ${b.bestArchName}（測試夏普 ${b.bestTestSharpe.toFixed(2)}，Alpha ${b.bestSharpeAlpha >= 0 ? '+' : ''}${b.bestSharpeAlpha.toFixed(2)}）`
        );
      }
      lines.push(``);
    }

    lines.push(`## 五、參考文獻 (APA 7th)`);
    for (const cit of ACADEMIC_CITATIONS) {
      lines.push(`- ${cit.apa}`);
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `TW-ClusterRL-Research-Report-${tradeDate}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const activeNav = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-[#090D16] text-slate-100 flex">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex lg:w-[252px] lg:flex-col lg:fixed lg:inset-y-0 border-r border-slate-800/90 bg-[#0B101B]">
        <div className="h-14 px-5 flex items-center border-b border-slate-800/90">
          <span className="font-display text-base font-semibold tracking-tight text-slate-50 whitespace-nowrap shrink-0">
            TW-ClusterRL
          </span>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md transition-colors text-left whitespace-nowrap cursor-pointer ${
                  isActive
                    ? 'bg-[#161F30] text-sky-400 border border-slate-700/80'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-[#111827]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/90 space-y-2 text-[11px] text-slate-400">
          <div className="font-medium text-slate-300">五年期實盤訓練狀態</div>
          <p className="leading-relaxed font-mono-tabular">
            合格樣本 {experiment?.eligibleStockCount ?? 0} 檔 · 已快取 {syncStatus?.cachedCount ?? 0} /{' '}
            {syncStatus?.totalUniverse ?? 0} 檔
          </p>
          <p className="leading-relaxed font-mono-tabular text-slate-500">
            現行群數 K={clusteringConfig.k} · {CLUSTERING_ALGORITHMS[clusteringConfig.algorithm].label}
          </p>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/60"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-xs bg-[#0B101B] border-r border-slate-800 flex flex-col z-10">
            <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800">
              <span className="font-display text-base font-semibold text-slate-50">
                TW-ClusterRL
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="text-slate-400 hover:text-white p-1"
                aria-label="關閉選單"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md text-left cursor-pointer ${
                      isActive
                        ? 'bg-[#161F30] text-sky-400'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-[252px] flex flex-col min-w-0">
        {/* Top Bar Contract (Single Row, 3 Zones) */}
        <header className="h-14 sticky top-0 z-30 bg-[#090D16]/95 backdrop-blur border-b border-slate-800/90 px-4 lg:px-8 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 text-slate-400 hover:text-white rounded-md border border-slate-800"
              aria-label="開啟導覽選單"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs whitespace-nowrap shrink-0">
              <span className="text-slate-400 hidden sm:inline">台股分群強化學習研究</span>
              <span className="text-slate-600 hidden sm:inline">/</span>
              <span className="font-medium text-slate-100">{activeNav.shortTitle}</span>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-2 text-xs text-slate-400 font-mono-tabular whitespace-nowrap shrink-0">
            <span>{universe ? universe.meta.sourceLabel : '連線同步中...'}</span>
            <span aria-hidden="true">·</span>
            <span>{universe?.meta.tradeDate ?? '----/--/--'}</span>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              disabled={syncing}
              onClick={() => fetchAllInitial(true)}
              className="px-3 py-1.5 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-slate-500 disabled:opacity-50 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin text-sky-400' : ''}`} />
              <span className="hidden sm:inline">同步即時報價</span>
              <span className="sm:hidden">同步</span>
            </button>
            <button
              type="button"
              onClick={handleExportReport}
              className="px-3 py-1.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">匯出報告</span>
            </button>
          </div>
        </header>

        {/* Main Analytical Viewport */}
        <main className="flex-1 px-4 lg:px-8 py-6 max-w-[1440px] w-full mx-auto space-y-6">
          {errorMsg && (
            <div className="p-4 border border-rose-900/70 bg-rose-950/30 rounded-lg text-xs text-rose-300 flex items-center justify-between gap-4">
              <span>{errorMsg}</span>
              <button
                type="button"
                onClick={() => fetchAllInitial(true)}
                className="px-3 py-1 bg-rose-900/50 text-rose-100 rounded hover:bg-rose-800/60 whitespace-nowrap cursor-pointer"
              >
                重新連線
              </button>
            </div>
          )}

          {loading && !universe ? (
            <div className="space-y-6">
              <div className="h-56 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
              <div className="h-80 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
            </div>
          ) : (
            <>
              {activeTab === 'overview' && (
                <OverviewSection
                  universe={universe}
                  experiment={experiment}
                  syncStatus={syncStatus}
                  loading={loading}
                  trainingBusy={trainingBusy}
                  onSelectClusterAndNavigate={handleSelectClusterAndNavigate}
                />
              )}

              {activeTab === 'clustering-diag' && (
                <ClusteringDiagnosticsSection
                  clusteringConfig={clusteringConfig}
                  diagnostics={diagnostics}
                  diagnoseBusy={diagnoseBusy}
                  diagnoseError={diagnoseError}
                  onRunDiagnose={handleRunDiagnose}
                  onApplyAndGoToRL={handleApplyClusteringAndGoToRL}
                />
              )}

              {activeTab === 'clustering' && (
                <ClusteringExplorer
                  universe={universe}
                  experiment={experiment}
                  selectedClusterId={explorerClusterFilter}
                  onSelectClusterId={setExplorerClusterFilter}
                />
              )}

              {activeTab === 'rl-lab' && (
                <RLTrainingLab
                  experiment={experiment}
                  clusteringConfig={clusteringConfig}
                  syncStatus={syncStatus}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                  trainingBusy={trainingBusy}
                  trainingError={trainingError}
                  onRunTraining={handleRunTraining}
                  onStartFullSync={handleStartFullSync}
                  onPauseFullSync={handlePauseFullSync}
                  onNavigateToClusteringDiag={() => setActiveTab('clustering-diag')}
                />
              )}

              {activeTab === 'attribution' && (
                <DecisionAttributionSection
                  experiment={experiment}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                />
              )}

              {activeTab === 'cross-matrix' && (
                <CrossFactorMatrixSection
                  experiment={experiment}
                  clusteringConfig={clusteringConfig}
                  crossJob={crossJob}
                  onStartCrossMatrix={handleStartCrossMatrix}
                  onSelectClusterAndNavigate={(cid, tab) =>
                    handleSelectClusterAndNavigate(cid, tab)
                  }
                />
              )}

              {activeTab === 'backtest' && (
                <BacktestComparison
                  experiment={experiment}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                />
              )}

              {activeTab === 'nlp-citations' && (
                <NLPCitationsSection
                  universe={universe}
                  experiment={experiment}
                  crossMatrix={crossJob?.result ?? null}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                  onNavigateToCrossMatrix={() => setActiveTab('cross-matrix')}
                />
              )}

              {activeTab === 'data-pipeline' && (
                <DataPipelineSection
                  universe={universe}
                  experiment={experiment}
                  syncStatus={syncStatus}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
