import React, { useCallback, useEffect, useRef, useState } from 'react';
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
  Zap,
} from 'lucide-react';
import {
  ACADEMIC_CITATIONS,
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  ClusteringDiagnostics,
  CrossFactorJobStatus,
  DEFAULT_CLUSTERING_CONFIG,
  DataSyncStatus,
  MarketFreshnessResponse,
  MarketUniverseResponse,
  RLArchitectureId,
  RL_ARCHITECTURES,
  RealExperimentResult,
  TrainConfig,
  UserSettingsPayload,
  areClusteringConfigsEqual,
  evaluateH1Verdict,
} from './shared/quantModel';
import {
  buildSingleArchAnovaFromStockResults,
  formatAnovaReportMarkdown,
} from './shared/anovaStats';
import { OverviewSection } from './components/OverviewSection';
import { ClusteringDiagnosticsSection } from './components/ClusteringDiagnosticsSection';
import { ClusteringExplorer } from './components/ClusteringExplorer';
import { RLTrainingLab } from './components/RLTrainingLab';
import { DecisionAttributionSection } from './components/DecisionAttributionSection';
import { CrossFactorMatrixSection } from './components/CrossFactorMatrixSection';
import { BacktestComparison } from './components/BacktestComparison';
import { NLPCitationsSection } from './components/NLPCitationsSection';
import { DataPipelineSection } from './components/DataPipelineSection';
import { WorkflowStepper } from './components/WorkflowStepper';
import { ExpressWorkspace } from './components/ExpressWorkspace';

export type ReportTab =
  | 'express'
  | 'data-pipeline'
  | 'clustering-diag'
  | 'clustering'
  | 'rl-lab'
  | 'attribution'
  | 'backtest'
  | 'cross-matrix'
  | 'overview'
  | 'nlp-citations';

type PipelineTab = Exclude<ReportTab, 'express'>;

const NAV_ITEMS: Array<{
  id: PipelineTab;
  index: string;
  label: string;
  shortTitle: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { id: 'data-pipeline', index: '01', label: '01. 資料管線與時序切分', shortTitle: '資料管線與時序切分', icon: Database },
  { id: 'clustering-diag', index: '02', label: '02. 分群實驗與診斷', shortTitle: '分群實驗與診斷', icon: Sliders },
  { id: 'clustering', index: '03', label: '03. 全市場分群光譜', shortTitle: '全市場分群光譜', icon: Layers },
  { id: 'rl-lab', index: '04', label: '04. 強化學習實驗室', shortTitle: '強化學習實驗室', icon: Cpu },
  { id: 'attribution', index: '05', label: '05. 模型決策歸因', shortTitle: '模型決策歸因', icon: GitBranch },
  { id: 'backtest', index: '06', label: '06. 基準對比與回測', shortTitle: '基準對比與回測', icon: BarChart3 },
  { id: 'cross-matrix', index: '07', label: '07. 跨架構交叉矩陣與 ANOVA', shortTitle: '跨架構交叉矩陣', icon: Grid },
  { id: 'overview', index: '08', label: '08. 研究假說總覽與總結', shortTitle: '研究假說總覽', icon: FileText },
  { id: 'nlp-citations', index: '09', label: '09. 群組深度歸納與文獻', shortTitle: '群組深度歸納與文獻', icon: BookOpen },
];

const TW_SETTINGS_STORAGE_KEY = 'tw_clusterrl_settings_v1';

function readLocalSettings(): UserSettingsPayload | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return null;
    const raw = window.localStorage.getItem(TW_SETTINGS_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<UserSettingsPayload>;
    if (!parsed || !parsed.clusteringConfig || typeof parsed.clusteringConfig.k !== 'number') {
      return null;
    }
    return {
      clusteringConfig: parsed.clusteringConfig,
      rlHyperparams: parsed.rlHyperparams,
      updatedAt: typeof parsed.updatedAt === 'string' ? parsed.updatedAt : new Date(0).toISOString(),
      source: parsed.source === 'user' ? 'user' : 'default',
    };
  } catch {
    return null;
  }
}

function writeLocalSettings(settings: UserSettingsPayload): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(TW_SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // ignore storage quota errors
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ReportTab>('express');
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

  const [freshness, setFreshness] = useState<MarketFreshnessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [trainingError, setTrainingError] = useState<string | null>(null);
  const [reconcilingNotice, setReconcilingNotice] = useState<string | null>(null);
  const reconciledOnceRef = useRef(false);

  const [explorerClusterFilter, setExplorerClusterFilter] = useState<number | 'all'>('all');
  const [activeClusterId, setActiveClusterId] = useState<number>(0);

  const buildMergedTrainConfig = useCallback(
    (
      cfg: ClusteringConfig,
      hyper?: UserSettingsPayload['rlHyperparams'],
      baseExp?: RealExperimentResult | null
    ): TrainConfig => {
      const trainPct = hyper?.trainPct ?? baseExp?.config.trainPct ?? 60;
      const testPct = hyper?.testPct ?? baseExp?.config.testPct ?? 25;
      return {
        rlArchitecture: hyper?.rlArchitecture ?? baseExp?.config.rlArchitecture ?? 'TD_Q_LEARNING',
        trainPct,
        testPct,
        reservePct: Math.max(5, 100 - trainPct - testPct),
        minTradingDays: hyper?.minTradingDays ?? baseExp?.config.minTradingDays ?? 750,
        learningRate: hyper?.learningRate ?? baseExp?.config.learningRate ?? 0.008,
        gamma: hyper?.gamma ?? baseExp?.config.gamma ?? 0.92,
        passes: hyper?.passes ?? baseExp?.config.passes ?? 8,
        txCostBps: hyper?.txCostBps ?? baseExp?.config.txCostBps ?? 14,
        clustering: cfg,
      };
    },
    []
  );

  const handleRunTraining = useCallback(
    async (config: TrainConfig) => {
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
          writeLocalSettings({
            clusteringConfig: expData.config.clustering,
            rlHyperparams: {
              rlArchitecture: expData.config.rlArchitecture,
              trainPct: expData.config.trainPct,
              testPct: expData.config.testPct,
              minTradingDays: expData.config.minTradingDays,
              learningRate: expData.config.learningRate,
              gamma: expData.config.gamma,
              passes: expData.config.passes,
              txCostBps: expData.config.txCostBps,
            },
            updatedAt: new Date().toISOString(),
            source: 'user',
          });
        }
        if (expData.clusteringDiagnostics) {
          setDiagnostics(expData.clusteringDiagnostics);
        }
        setCrossJob((prev) =>
          prev?.result &&
          !areClusteringConfigsEqual(prev.result.clusteringConfig, expData.config.clustering)
            ? { ...prev, result: null }
            : prev
        );
        setActiveClusterId((prev) => (prev >= expData.clusters.length ? 0 : prev));
        setExplorerClusterFilter((prev) =>
          typeof prev === 'number' && prev >= expData.clusters.length ? 'all' : prev
        );

        const syncRes = await fetch(`/api/data/sync-status?minTradingDays=${config.minTradingDays}`);
        if (syncRes.ok) {
          setSyncStatus((await syncRes.json()) as DataSyncStatus);
        }
      } catch (err) {
        setTrainingError(err instanceof Error ? err.message : '訓練發生錯誤');
      } finally {
        setTrainingBusy(false);
      }
    },
    []
  );

  const handleRunDiagnose = useCallback(
    async (cfg: ClusteringConfig) => {
      setDiagnoseBusy(true);
      setDiagnoseError(null);
      setClusteringConfig(cfg);
      const localExisting = readLocalSettings();
      writeLocalSettings({
        clusteringConfig: cfg,
        rlHyperparams: localExisting?.rlHyperparams,
        updatedAt: new Date().toISOString(),
        source: 'user',
      });
      try {
        const res = await fetch('/api/clustering/diagnose', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            clustering: cfg,
            trainPct: experiment?.config.trainPct ?? 60,
            testPct: experiment?.config.testPct ?? 25,
            minTradingDays: experiment?.config.minTradingDays ?? 750,
            persist: true,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || '分群診斷運算失敗');
        }
        setDiagnostics(data as ClusteringDiagnostics);
        setCrossJob((prev) =>
          prev?.result && !areClusteringConfigsEqual(prev.result.clusteringConfig, cfg)
            ? { ...prev, result: null }
            : prev
        );
        setActiveClusterId(0);
        setExplorerClusterFilter('all');
      } catch (err) {
        setDiagnoseError(err instanceof Error ? err.message : '分群診斷發生錯誤');
      } finally {
        setDiagnoseBusy(false);
      }
    },
    [experiment?.config.minTradingDays, experiment?.config.testPct, experiment?.config.trainPct]
  );

  const fetchAllInitial = useCallback(
    async (forceRefresh = false) => {
      if (forceRefresh) setSyncing(true);
      else setLoading(true);
      setErrorMsg(null);

      let fetchedServerSettings: UserSettingsPayload | null = null;
      let fetchedExpData: RealExperimentResult | null = null;

      const univPromise = fetch(`/api/market/universe${forceRefresh ? '?refresh=1' : ''}`)
        .then(async (res) => {
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || '無法取得台股即時資料');
          const parsed = data as MarketUniverseResponse;
          setUniverse(parsed);
          if (forceRefresh) {
            setFreshness({
              cachedTradeDate: parsed.meta.tradeDate,
              latestMarketDate: parsed.meta.tradeDate,
              expectedTaipeiDate: parsed.meta.tradeDate,
              hasNewerDay: false,
              checkedAt: new Date().toISOString(),
              note: '已手動更新至最新交易日快照',
            });
          } else {
            fetch('/api/market/check-freshness')
              .then((fRes) => (fRes.ok ? fRes.json() : null))
              .then((fData) => {
                if (fData) setFreshness(fData as MarketFreshnessResponse);
              })
              .catch(() => undefined);
          }
        })
        .catch((err) => {
          setErrorMsg(err instanceof Error ? err.message : '資料同步失敗');
        });

      const syncPromise = fetch('/api/data/sync-status')
        .then(async (res) => {
          if (res.ok) setSyncStatus((await res.json()) as DataSyncStatus);
        })
        .catch(() => undefined);

      const settingsPromise = fetch('/api/settings')
        .then(async (res) => {
          if (res.ok) {
            fetchedServerSettings = (await res.json()) as UserSettingsPayload;
          }
        })
        .catch(() => undefined);

      const expPromise = fetch('/api/rl/latest')
        .then(async (res) => {
          if (res.ok) {
            const expData = (await res.json()) as RealExperimentResult;
            fetchedExpData = expData;
            setExperiment(expData);
            if (expData.config?.clustering) {
              setClusteringConfig(expData.config.clustering);
            }
            if (expData.clusteringDiagnostics) {
              setDiagnostics(expData.clusteringDiagnostics);
            }
          }
        })
        .catch(() => undefined)
        .finally(() => {
          setLoading(false);
        });

      const crossPromise = fetch('/api/rl/cross-matrix/status')
        .then(async (res) => {
          if (res.ok) setCrossJob((await res.json()) as CrossFactorJobStatus);
        })
        .catch(() => undefined);

      await Promise.allSettled([
        univPromise,
        syncPromise,
        settingsPromise,
        expPromise,
        crossPromise,
      ]);
      setLoading(false);
      setSyncing(false);

      // Reconcile persisted user settings across browser localStorage and server disk
      const localSettings = readLocalSettings();
      const serverSettings = fetchedServerSettings as UserSettingsPayload | null;
      let chosenSettings: UserSettingsPayload | null = null;

      if (localSettings?.source === 'user' && serverSettings?.source === 'user') {
        const localTs = Date.parse(localSettings.updatedAt) || 0;
        const serverTs = Date.parse(serverSettings.updatedAt) || 0;
        chosenSettings = localTs > serverTs ? localSettings : serverSettings;
      } else if (localSettings?.source === 'user') {
        chosenSettings = localSettings;
      } else if (serverSettings?.source === 'user') {
        chosenSettings = serverSettings;
      }

      if (chosenSettings && chosenSettings.source === 'user') {
        writeLocalSettings(chosenSettings);
        setClusteringConfig(chosenSettings.clusteringConfig);

        // Push local preference back to server if localStorage was newer (e.g., after container restart)
        if (
          !serverSettings ||
          serverSettings.source !== 'user' ||
          !areClusteringConfigsEqual(
            serverSettings.clusteringConfig,
            chosenSettings.clusteringConfig
          )
        ) {
          void fetch('/api/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(chosenSettings),
          }).catch(() => undefined);
        }

        const loadedExp = fetchedExpData as RealExperimentResult | null;
        if (
          !reconciledOnceRef.current &&
          (!loadedExp ||
            !areClusteringConfigsEqual(
              loadedExp.config.clustering,
              chosenSettings.clusteringConfig
            ))
        ) {
          reconciledOnceRef.current = true;
          setReconcilingNotice(
            `已偵測到您上次保存的分群設定（K=${chosenSettings.clusteringConfig.k} · ${CLUSTERING_ALGORITHMS[chosenSettings.clusteringConfig.algorithm].label}），正在自動更新分群光譜並重訓強化學習模型...`
          );
          try {
            await handleRunDiagnose(chosenSettings.clusteringConfig);
            await handleRunTraining(
              buildMergedTrainConfig(
                chosenSettings.clusteringConfig,
                chosenSettings.rlHyperparams,
                loadedExp
              )
            );
          } finally {
            setReconcilingNotice(null);
          }
        }
      }
    },
    [buildMergedTrainConfig, handleRunDiagnose, handleRunTraining]
  );

  useEffect(() => {
    fetchAllInitial(false);
  }, [fetchAllInitial]);

  // Delayed single re-check on mount in case server boot background seed finished right after initial load
  useEffect(() => {
    const timer = window.setTimeout(async () => {
      try {
        const res = await fetch(
          `/api/data/sync-status?minTradingDays=${experiment?.config.minTradingDays ?? 750}`
        );
        if (res.ok) {
          setSyncStatus((await res.json()) as DataSyncStatus);
        }
      } catch {
        // ignore
      }
    }, 2200);
    return () => window.clearTimeout(timer);
    // Run once shortly after mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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

  const handleQuickExpressRun = async (
    cfg: ClusteringConfig,
    rlOpts: { rlArchitecture: RLArchitectureId; passes: number; txCostBps: number }
  ) => {
    const nowIso = new Date().toISOString();
    const prevLocal = readLocalSettings();
    const mergedHyper: UserSettingsPayload['rlHyperparams'] = {
      rlArchitecture: rlOpts.rlArchitecture,
      trainPct: prevLocal?.rlHyperparams?.trainPct ?? experiment?.config.trainPct ?? 60,
      testPct: prevLocal?.rlHyperparams?.testPct ?? experiment?.config.testPct ?? 25,
      minTradingDays:
        prevLocal?.rlHyperparams?.minTradingDays ?? experiment?.config.minTradingDays ?? 750,
      learningRate:
        prevLocal?.rlHyperparams?.learningRate ?? experiment?.config.learningRate ?? 0.008,
      gamma: prevLocal?.rlHyperparams?.gamma ?? experiment?.config.gamma ?? 0.92,
      passes: rlOpts.passes,
      txCostBps: rlOpts.txCostBps,
    };

    writeLocalSettings({
      clusteringConfig: cfg,
      rlHyperparams: mergedHyper,
      updatedAt: nowIso,
      source: 'user',
    });

    void fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        clusteringConfig: cfg,
        rlHyperparams: mergedHyper,
        updatedAt: nowIso,
      }),
    }).catch(() => undefined);

    await handleRunDiagnose(cfg);
    await handleRunTraining(buildMergedTrainConfig(cfg, mergedHyper, experiment));
  };

  const handleRetrainWithLatestData = async () => {
    await handleRunTraining(
      buildMergedTrainConfig(clusteringConfig, readLocalSettings()?.rlHyperparams, experiment)
    );
  };

  const handleStartCrossMatrix = async (passesPerArch: number) => {
    const prevSnapshot = crossJob;
    setCrossJob((prev) => ({
      jobId: prev?.jobId || `xf_pending_${Date.now()}`,
      running: true,
      completedCount: 0,
      totalCount: 4,
      currentArch: 'TD_Q_LEARNING',
      error: null,
      result: prev?.result ?? null,
    }));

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
        setCrossJob((await res.json()) as CrossFactorJobStatus);
      } else {
        const errBody = await res.json().catch(() => ({}));
        setCrossJob({
          jobId: prevSnapshot?.jobId || '',
          running: false,
          completedCount: prevSnapshot?.completedCount ?? 0,
          totalCount: prevSnapshot?.totalCount ?? 4,
          currentArch: null,
          error: (errBody as { error?: string }).error || '啟動交叉因子分析失敗',
          result: prevSnapshot?.result ?? null,
        });
      }
    } catch {
      setCrossJob({
        jobId: prevSnapshot?.jobId || '',
        running: false,
        completedCount: prevSnapshot?.completedCount ?? 0,
        totalCount: prevSnapshot?.totalCount ?? 4,
        currentArch: null,
        error: '網路連線異常，無法啟動交叉因子分析',
        result: prevSnapshot?.result ?? null,
      });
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
    targetTab: ReportTab
  ) => {
    setActiveClusterId(clusterId);
    if (targetTab === 'clustering') {
      setExplorerClusterFilter(clusterId);
    }
    setActiveTab(targetTab);
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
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

    const h1Test = experiment
      ? evaluateH1Verdict(experiment.overallClusterRLTest, experiment.overallGammaTest)
      : null;
    const h1Reserve = experiment
      ? evaluateH1Verdict(experiment.overallClusterRLReserve, experiment.overallGammaReserve)
      : null;

    const lines: string[] = [
      `# TW-ClusterRL 三因子實證研究報告（因子 A 分群方法 × 因子 B 有無分群策略 H₁ × 因子 C 強化學習架構）`,
      ``,
      `- 交易資料截止日：${tradeDate}`,
      `- 因子 A（分群方法）：K=${kCount} 群組 · ${algoMeta.label} · 距離=${experiment?.config.clustering.distanceMetric ?? clusteringConfig.distanceMetric} · 標準化=${experiment?.config.clustering.standardization ?? clusteringConfig.standardization} · 動能窗口=${experiment?.config.clustering.momentumWindowDays ?? clusteringConfig.momentumWindowDays}日`,
      `- 因子 B（有無分群策略 H₁）：分群獨立訓練模型（群組 1～${kCount} 模型）vs. 未分群之對照模型`,
      `- 因子 C（統一控制強化學習架構）：${archName}（η=${experiment?.config.learningRate ?? 0.045}, γ=${experiment?.config.gamma ?? 0.9}, 成本=${experiment?.config.txCostBps ?? 15} bps）`,
      `- 全市場上市櫃個股清單：${universe?.meta.totalCount ?? 0} 檔個股（上市 ${universe?.meta.twseCount ?? 0} / 上櫃 ${universe?.meta.tpexCount ?? 0}）`,
      `- 五年期訓練合格樣本：${experiment?.eligibleStockCount ?? 0} 檔個股（已排除掛牌未滿 ${experiment?.config.minTradingDays ?? 750} 交易日個股 ${experiment?.excludedStockCount ?? 0} 檔）`,
      `- 零資料洩漏切分：訓練集 ${experiment?.config.trainPct ?? 60}% (${experiment?.splitBoundaries.trainStart ?? ''} ~ ${experiment?.splitBoundaries.trainEnd ?? ''}) · 測試集 ${experiment?.config.testPct ?? 25}% (${experiment?.splitBoundaries.testStart ?? ''} ~ ${experiment?.splitBoundaries.testEnd ?? ''}) · 保留集 ${experiment?.config.reservePct ?? 15}% (${experiment?.splitBoundaries.reserveStart ?? ''} ~ ${experiment?.splitBoundaries.reserveEnd ?? ''})`,
      ``,
    ];

    if (diag) {
      const bestElbowK =
        [...diag.elbowCurve].sort((a, b) => b.avgSilhouette - a.avgSilhouette)[0]?.k ??
        diag.config.k;
      lines.push(`## 一、因子 A：分群幾何品質與診斷指標`);
      lines.push(`- 整體 Silhouette 係數：${diag.avgSilhouette.toFixed(4)}`);
      lines.push(`- Davies-Bouldin 指數：${diag.daviesBouldin.toFixed(4)}`);
      lines.push(
        `- 收斂迭代步數：${diag.iterationTrace.length} 輪（建議最佳輪廓群數 K=${bestElbowK}）`
      );
      lines.push(``);
    }

    lines.push(`## 二、H₁ 假說檢定總結（因子 B：分群獨立訓練模型 vs. 未分群之對照模型）`);
    if (experiment && h1Test && h1Reserve) {
      lines.push(
        `- 測試集（TEST）判決：**${h1Test.label}**｜夏普 ${experiment.overallClusterRLTest.sharpeRatio.toFixed(2)} vs. ${experiment.overallGammaTest.sharpeRatio.toFixed(2)}（Δ ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}）｜累積報酬 ${experiment.overallClusterRLTest.cumulativeReturnPct >= 0 ? '+' : ''}${experiment.overallClusterRLTest.cumulativeReturnPct.toFixed(2)}% vs. ${experiment.overallGammaTest.cumulativeReturnPct >= 0 ? '+' : ''}${experiment.overallGammaTest.cumulativeReturnPct.toFixed(2)}%（Δ ${h1Test.returnDelta >= 0 ? '+' : ''}${h1Test.returnDelta.toFixed(2)}%）｜準確率 Δ ${h1Test.accDelta >= 0 ? '+' : ''}${h1Test.accDelta.toFixed(2)}%｜RMSE Δ ${h1Test.rmseReduction >= 0 ? '-' : '+'}${Math.abs(h1Test.rmseReduction).toFixed(3)}%`
      );
      lines.push(
        `- 保留集（RESERVE）判決：**${h1Reserve.label}**｜夏普 ${experiment.overallClusterRLReserve.sharpeRatio.toFixed(2)} vs. ${experiment.overallGammaReserve.sharpeRatio.toFixed(2)}（Δ ${h1Reserve.sharpeDelta >= 0 ? '+' : ''}${h1Reserve.sharpeDelta.toFixed(2)}）｜累積報酬 ${experiment.overallClusterRLReserve.cumulativeReturnPct >= 0 ? '+' : ''}${experiment.overallClusterRLReserve.cumulativeReturnPct.toFixed(2)}% vs. ${experiment.overallGammaReserve.cumulativeReturnPct >= 0 ? '+' : ''}${experiment.overallGammaReserve.cumulativeReturnPct.toFixed(2)}%（Δ ${h1Reserve.returnDelta >= 0 ? '+' : ''}${h1Reserve.returnDelta.toFixed(2)}%）`
      );
    } else {
      lines.push(`- 尚未完成樣本外實證運算。`);
    }
    lines.push(``);

    lines.push(`## 三、群組 1～${kCount} 模型明細與逐群組 H₁ 判決`);
    lines.push(``);

    for (const c of experiment?.clusters ?? []) {
      const policy = experiment?.policySnapshots?.clusterModels.find(
        (m) => m.clusterId === c.clusterId
      );
      const ch1Test = evaluateH1Verdict(c.testMetrics, c.gammaOnClusterTest);
      const ch1Reserve = evaluateH1Verdict(c.reserveMetrics, c.gammaOnClusterReserve);
      lines.push(`### ${c.modelName}：${c.label}（${c.memberCount} 檔個股）`);
      lines.push(
        `- 測試集 H₁ 判決：${ch1Test.shortLabel}｜夏普 ${c.testMetrics.sharpeRatio.toFixed(2)} vs. 未分群對照 ${c.gammaOnClusterTest.sharpeRatio.toFixed(2)}（Δ ${ch1Test.sharpeDelta >= 0 ? '+' : ''}${ch1Test.sharpeDelta.toFixed(2)}）· 報酬 ${c.testMetrics.cumulativeReturnPct.toFixed(2)}% vs. ${c.gammaOnClusterTest.cumulativeReturnPct.toFixed(2)}%（Δ ${ch1Test.returnDelta >= 0 ? '+' : ''}${ch1Test.returnDelta.toFixed(2)}%）`
      );
      lines.push(
        `- 近期保留集 H₁ 判決：${ch1Reserve.shortLabel}｜夏普 ${c.reserveMetrics.sharpeRatio.toFixed(2)} vs. 未分群對照 ${c.gammaOnClusterReserve.sharpeRatio.toFixed(2)}（Δ ${ch1Reserve.sharpeDelta >= 0 ? '+' : ''}${ch1Reserve.sharpeDelta.toFixed(2)}）· 報酬 ${c.reserveMetrics.cumulativeReturnPct.toFixed(2)}% vs. ${c.gammaOnClusterReserve.cumulativeReturnPct.toFixed(2)}%`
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
      const cmAlgo = CLUSTERING_ALGORITHMS[cm.clusteringConfig.algorithm] ?? algoMeta;
      lines.push(
        `## 四、鎖定因子 A（${cmAlgo.label} K=${cm.clusteringConfig.k}）下的「因子 B (H₁) × 因子 C (4 種強化學習架構)」交叉實證矩陣`
      );
      lines.push(
        `- 最佳交叉組合：${cm.interactionStats.bestPairClusterName} × ${cm.interactionStats.bestPairArchName}（夏普 ${cm.interactionStats.bestPairSharpe.toFixed(2)}） · 全矩陣平均分群超額效益 ΔSharpe：${cm.interactionStats.avgClusteringAlpha >= 0 ? '+' : ''}${cm.interactionStats.avgClusteringAlpha.toFixed(2)}`
      );
      for (const b of cm.bestFitByCluster) {
        lines.push(
          `- ${b.modelName}（${b.clusterLabel}）：最適配架構 ${b.bestArchName}（測試夏普 ${b.bestTestSharpe.toFixed(2)}，分群超額效益 ΔSharpe ${b.bestSharpeAlpha >= 0 ? '+' : ''}${b.bestSharpeAlpha.toFixed(2)}）`
        );
      }
      lines.push(``);
    }

    const anovaReport =
      crossJob?.result?.anova ??
      (experiment?.stockResults?.length
        ? buildSingleArchAnovaFromStockResults({
            stockResults: experiment.stockResults,
            clustersMeta: experiment.clusters.map((c) => ({
              clusterId: c.clusterId,
              modelName: c.modelName,
              clusterLabel: c.label,
              color: c.color,
            })),
          })
        : null);

    if (anovaReport) {
      lines.push(...formatAnovaReportMarkdown(anovaReport, Boolean(crossJob?.result?.anova)));
    }

    lines.push(`## 六、參考文獻 (APA 7th)`);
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

  const activeNav =
    activeTab === 'express'
      ? { shortTitle: '快速實驗版' }
      : (NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0]);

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
          <button
            type="button"
            onClick={() => setActiveTab('express')}
            className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md transition-colors text-left whitespace-nowrap cursor-pointer ${
              activeTab === 'express'
                ? 'bg-sky-500/15 text-sky-300 border border-sky-500/50'
                : 'text-slate-200 hover:text-white hover:bg-[#111827] border border-transparent'
            }`}
          >
            <Zap className="w-4 h-4 shrink-0 text-sky-400" />
            <span>00. 快速實驗版（單頁整合）</span>
          </button>

          <div className="my-2 border-t border-slate-800/80" />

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
              <button
                type="button"
                onClick={() => {
                  setActiveTab('express');
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md text-left cursor-pointer ${
                  activeTab === 'express'
                    ? 'bg-sky-500/15 text-sky-300'
                    : 'text-slate-200 hover:text-white'
                }`}
              >
                <Zap className="w-4 h-4 shrink-0 text-sky-400" />
                <span>00. 快速實驗版（單頁整合）</span>
              </button>

              <div className="my-2 border-t border-slate-800/80" />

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
            <span>{universe ? universe.meta.sourceLabel : '讀取本地快取...'}</span>
            <span aria-hidden="true">·</span>
            <span>{universe?.meta.tradeDate ?? '----/--/--'}</span>
            {freshness?.hasNewerDay && freshness.latestMarketDate && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-amber-400">
                  可更新至 {freshness.latestMarketDate}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              disabled={syncing}
              onClick={() => fetchAllInitial(true)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md border disabled:opacity-50 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                freshness?.hasNewerDay
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/70 hover:bg-amber-500/25'
                  : 'bg-[#161F30] text-slate-200 border-slate-700 hover:border-slate-500'
              }`}
              title={freshness?.note ?? '手動向 TWSE / TPEx 更新最新交易日收盤快照'}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin text-sky-400' : ''}`} />
              <span className="hidden sm:inline">
                {freshness?.hasNewerDay && freshness.latestMarketDate
                  ? `更新至 ${freshness.latestMarketDate}`
                  : '同步最新報價'}
              </span>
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
          <WorkflowStepper<PipelineTab>
            items={NAV_ITEMS}
            activeId={activeTab === 'express' ? 'data-pipeline' : activeTab}
            onSelect={(id) => setActiveTab(id)}
            isExpressMode={activeTab === 'express'}
            clusteringConfig={clusteringConfig}
            experiment={experiment}
            syncStatus={syncStatus}
            trainingBusy={trainingBusy}
            diagnoseBusy={diagnoseBusy}
            crossJob={crossJob}
            isSpectrumPreview={Boolean(
              diagnostics &&
                (!experiment ||
                  !areClusteringConfigsEqual(diagnostics.config, experiment.config.clustering))
            )}
            reconcilingNotice={reconcilingNotice}
          />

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

          <>
            {activeTab === 'express' && (
              <ExpressWorkspace
                universe={universe}
                experiment={experiment}
                syncStatus={syncStatus}
                clusteringConfig={clusteringConfig}
                crossJob={crossJob}
                diagnoseBusy={diagnoseBusy}
                trainingBusy={trainingBusy}
                errorMessage={diagnoseError || trainingError}
                selectedClusterId={activeClusterId}
                onSelectClusterId={setActiveClusterId}
                onQuickRun={handleQuickExpressRun}
                onStartCrossMatrix={handleStartCrossMatrix}
                onNavigateTab={(tab, cid) => {
                  if (typeof cid === 'number') {
                    handleSelectClusterAndNavigate(cid, tab);
                  } else {
                    setActiveTab(tab);
                  }
                }}
              />
            )}

            {activeTab === 'data-pipeline' && (
              <DataPipelineSection
                universe={universe}
                experiment={experiment}
                syncStatus={syncStatus}
                trainingBusy={trainingBusy}
                onStartFullSync={handleStartFullSync}
                onPauseFullSync={handlePauseFullSync}
                onRetrainWithLatestData={handleRetrainWithLatestData}
              />
            )}

            {activeTab === 'clustering-diag' && (
              <ClusteringDiagnosticsSection
                clusteringConfig={clusteringConfig}
                appliedExperimentConfig={experiment?.config.clustering ?? null}
                diagnostics={diagnostics}
                diagnoseBusy={diagnoseBusy}
                diagnoseError={diagnoseError}
                onRunDiagnose={handleRunDiagnose}
              />
            )}

            {activeTab === 'clustering' && (
              <ClusteringExplorer
                universe={universe}
                experiment={experiment}
                diagnostics={diagnostics}
                trainingBusy={trainingBusy}
                selectedClusterId={explorerClusterFilter}
                onSelectClusterId={setExplorerClusterFilter}
              />
            )}

            {activeTab === 'rl-lab' && (
              <RLTrainingLab
                experiment={experiment}
                clusteringConfig={clusteringConfig}
                selectedClusterId={activeClusterId}
                onSelectClusterId={setActiveClusterId}
                trainingBusy={trainingBusy}
                trainingError={trainingError}
                onRunTraining={handleRunTraining}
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

            {activeTab === 'backtest' && (
              <BacktestComparison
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
          </>
        </main>
      </div>
    </div>
  );
}
