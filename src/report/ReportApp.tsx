import React, { useEffect, useState } from 'react';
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
  Lock,
  Menu,
  Sliders,
  X,
  Zap,
} from 'lucide-react';
import {
  ACADEMIC_CITATIONS,
  CLUSTERING_ALGORITHMS,
  RL_ARCHITECTURES,
  evaluateH1Verdict,
} from '../shared/quantModel';
import {
  buildSingleArchAnovaFromStockResults,
  formatAnovaReportMarkdown,
} from '../shared/anovaStats';
import { OverviewSection } from '../components/OverviewSection';
import { BacktestComparison } from '../components/BacktestComparison';
import {
  ReadOnlyClusteringDiagnostics,
  ReadOnlyCrossFactorMatrix,
  ReadOnlyDataPipeline,
  ReadOnlyDecisionAttribution,
  ReadOnlyExpressSummary,
  ReadOnlyNLPCitations,
  ReadOnlyRLConvergence,
  ReadOnlySpectrumExplorer,
} from './ReadOnlyViews';
import type { ExportedReportSnapshot } from './types';
import { WorkflowStepper } from '../components/WorkflowStepper';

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

export default function ReportApp() {
  const [activeTab, setActiveTab] = useState<ReportTab>('express');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [snapshot, setSnapshot] = useState<ExportedReportSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [explorerClusterFilter, setExplorerClusterFilter] = useState<number | 'all'>('all');
  const [activeClusterId, setActiveClusterId] = useState<number>(0);

  useEffect(() => {
    fetch('./data/snapshot.json')
      .then(async (res) => {
        if (!res.ok) throw new Error('無法載入靜態研究報告快照檔案 (./data/snapshot.json)');
        return (await res.json()) as ExportedReportSnapshot;
      })
      .then((data) => {
        setSnapshot(data);
        setLoading(false);
      })
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : '載入失敗');
        setLoading(false);
      });
  }, []);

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

  const handleExportMarkdown = () => {
    if (!snapshot) return;
    const { experiment, universe, crossMatrix, tradeDate } = snapshot;
    const archName = RL_ARCHITECTURES[experiment.config.rlArchitecture].fullName;
    const kCount = experiment.config.clustering.k;
    const algoMeta = CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm];
    const h1Test = evaluateH1Verdict(experiment.overallClusterRLTest, experiment.overallGammaTest);
    const h1Reserve = evaluateH1Verdict(experiment.overallClusterRLReserve, experiment.overallGammaReserve);
    const lines: string[] = [
      `# TW-ClusterRL 三因子實證研究報告（唯讀快照：因子 A 分群方法 × 因子 B 有無分群策略 H₁ × 因子 C 強化學習架構）`,
      ``,
      `- 資料基準日：${tradeDate}（快照匯出時間：${snapshot.exportedAt.slice(0, 10)}）`,
      `- 因子 A（分群方法）：K=${kCount} 群組 · ${algoMeta.label} · ${experiment.config.clustering.distanceMetric}`,
      `- 因子 B（有無分群策略 H₁）：分群獨立訓練模型（群組 1～${kCount} 模型）vs. 未分群之對照模型`,
      `- 因子 C（控制強化學習架構）：${archName}`,
      `- 上市櫃個股總清單：${universe.meta.totalCount} 檔個股 · 五年期合格樣本：${experiment.eligibleStockCount} 檔個股`,
      `- 測試集 H₁ 判決：**${h1Test.label}**｜夏普 **${experiment.overallClusterRLTest.sharpeRatio.toFixed(2)}** vs. 未分群之對照模型 **${experiment.overallGammaTest.sharpeRatio.toFixed(2)}**（Δ ${h1Test.sharpeDelta >= 0 ? '+' : ''}${h1Test.sharpeDelta.toFixed(2)}）`,
      `- 保留集 H₁ 判決：**${h1Reserve.label}**｜報酬 **${experiment.overallClusterRLReserve.cumulativeReturnPct.toFixed(2)}%** vs. 未分群之對照模型 **${experiment.overallGammaReserve.cumulativeReturnPct.toFixed(2)}%**`,
      ``,
    ];
    if (crossMatrix) {
      lines.push(`## 四、交叉因子平均分群超額效益 ΔSharpe：${crossMatrix.interactionStats.avgClusteringAlpha >= 0 ? '+' : ''}${crossMatrix.interactionStats.avgClusteringAlpha.toFixed(2)}`);
      lines.push(``);
    }
    const anovaReport =
      crossMatrix?.anova ??
      (experiment.stockResults?.length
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
      lines.push(...formatAnovaReportMarkdown(anovaReport, Boolean(crossMatrix?.anova)));
    }
    lines.push(`## 六、參考文獻 (APA 7th)`);
    for (const cit of ACADEMIC_CITATIONS) lines.push(`- ${cit.apa}`);

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `TW-ClusterRL-Snapshot-${tradeDate}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const activeNav =
    activeTab === 'express'
      ? { shortTitle: '實證快照總覽' }
      : (NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0]);

  return (
    <div className="min-h-screen bg-[#090D16] text-slate-100 flex">
      <aside className="hidden lg:flex lg:w-[252px] lg:flex-col lg:fixed lg:inset-y-0 border-r border-slate-800/90 bg-[#0B101B]">
        <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800/90">
          <span className="font-display text-base font-semibold tracking-tight text-slate-50">
            TW-ClusterRL
          </span>
          <span className="text-[10px] font-mono-tabular px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-400 border border-sky-500/30">
            SNAPSHOT
          </span>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          <button
            type="button"
            onClick={() => setActiveTab('express')}
            className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md transition-colors text-left whitespace-nowrap cursor-pointer ${
              activeTab === 'express'
                ? 'bg-sky-500/15 text-sky-300 border border-sky-500/40'
                : 'text-slate-300 hover:text-slate-100 hover:bg-[#111827]'
            }`}
          >
            <Zap className="w-4 h-4 shrink-0 text-sky-400" />
            <span>00. 實證快照總覽（單頁整合）</span>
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

        {snapshot && (
          <div className="p-4 border-t border-slate-800/90 space-y-1.5 text-[11px] text-slate-400">
            <div className="font-medium text-slate-300 flex items-center gap-1.5">
              <Lock className="w-3 h-3 text-sky-400" />
              唯讀研究快照
            </div>
            <p className="font-mono-tabular">
              合格樣本 {snapshot.experiment.eligibleStockCount} 檔 · K={snapshot.experiment.config.clustering.k}
            </p>
            <p className="font-mono-tabular text-slate-500">
              基準日 {snapshot.tradeDate}
            </p>
          </div>
        )}
      </aside>

      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/60" onClick={() => setMobileMenuOpen(false)} />
          <aside className="relative w-64 max-w-xs bg-[#0B101B] border-r border-slate-800 flex flex-col z-10">
            <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800">
              <span className="font-display text-base font-semibold text-slate-50">TW-ClusterRL</span>
              <button type="button" onClick={() => setMobileMenuOpen(false)} className="text-slate-400 p-1">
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
                  activeTab === 'express' ? 'bg-sky-500/15 text-sky-300' : 'text-slate-300'
                }`}
              >
                <Zap className="w-4 h-4 shrink-0 text-sky-400" />
                <span>00. 實證快照總覽（單頁整合）</span>
              </button>
              <div className="my-2 border-t border-slate-800/80" />

              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2 text-xs font-medium rounded-md text-left cursor-pointer ${
                      activeTab === item.id ? 'bg-[#161F30] text-sky-400' : 'text-slate-400'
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

      <div className="flex-1 lg:pl-[252px] flex flex-col min-w-0">
        <header className="h-14 sticky top-0 z-30 bg-[#090D16]/95 backdrop-blur border-b border-slate-800/90 px-4 lg:px-8 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 text-slate-400 hover:text-white rounded-md border border-slate-800"
              aria-label="開啟選單"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs whitespace-nowrap shrink-0">
              <span className="text-slate-400 hidden sm:inline">台股分群強化學習研究（公開展示版）</span>
              <span className="text-slate-600 hidden sm:inline">/</span>
              <span className="font-medium text-slate-100">{activeNav.shortTitle}</span>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-2 text-xs text-slate-400 font-mono-tabular whitespace-nowrap shrink-0">
            <Lock className="w-3.5 h-3.5 text-sky-400" />
            <span>唯讀實證快照 · 基準日 {snapshot?.tradeDate ?? '----/--/--'}</span>
          </div>

          <button
            type="button"
            disabled={!snapshot}
            onClick={handleExportMarkdown}
            className="px-3 py-1.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-40 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">匯出報告</span>
          </button>
        </header>

        <main className="flex-1 px-4 lg:px-8 py-6 max-w-[1440px] w-full mx-auto space-y-6">
          <WorkflowStepper
            items={NAV_ITEMS}
            activeId={activeTab === 'express' ? 'data-pipeline' : activeTab}
            onSelect={(id) => setActiveTab(id)}
            clusteringConfig={snapshot?.experiment.config.clustering}
            experiment={snapshot?.experiment ?? null}
            syncStatus={snapshot?.syncStatus ?? null}
            crossJob={
              snapshot?.crossMatrix
                ? {
                    jobId: 'snapshot',
                    running: false,
                    completedCount: 4,
                    totalCount: 4,
                    currentArch: null,
                    error: null,
                    result: snapshot.crossMatrix,
                  }
                : null
            }
            readOnlySnapshot
            isExpressMode={activeTab === 'express'}
          />

          {errorMsg && (
            <div className="p-4 border border-rose-900/70 bg-rose-950/30 rounded-lg text-xs text-rose-300">
              {errorMsg}
            </div>
          )}

          {loading || !snapshot ? (
            <div className="space-y-6">
              <div className="h-56 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
              <div className="h-80 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
            </div>
          ) : (
            <>
              {activeTab === 'express' && (
                <ReadOnlyExpressSummary
                  snapshot={snapshot}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                  onNavigateTab={(tab, cid) => {
                    if (typeof cid === 'number') {
                      handleSelectClusterAndNavigate(cid, tab);
                    } else {
                      setActiveTab(tab);
                      if (typeof window !== 'undefined') {
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }
                    }
                  }}
                />
              )}

              {activeTab === 'data-pipeline' && (
                <ReadOnlyDataPipeline
                  universe={snapshot.universe}
                  experiment={snapshot.experiment}
                  syncStatus={snapshot.syncStatus}
                  availableSeriesCodes={snapshot.availableSeriesCodes}
                />
              )}

              {activeTab === 'clustering-diag' && (
                <ReadOnlyClusteringDiagnostics experiment={snapshot.experiment} />
              )}

              {activeTab === 'clustering' && (
                <ReadOnlySpectrumExplorer
                  universe={snapshot.universe}
                  experiment={snapshot.experiment}
                  selectedClusterId={explorerClusterFilter}
                  onSelectClusterId={setExplorerClusterFilter}
                  availableSeriesCodes={snapshot.availableSeriesCodes}
                />
              )}

              {activeTab === 'rl-lab' && (
                <ReadOnlyRLConvergence
                  experiment={snapshot.experiment}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                  availableTrainingCodes={snapshot.availableTrainingCodes ?? []}
                />
              )}

              {activeTab === 'attribution' && (
                <ReadOnlyDecisionAttribution
                  experiment={snapshot.experiment}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                  availableTraceCodes={snapshot.availableTraceCodes}
                />
              )}

              {activeTab === 'backtest' && (
                <BacktestComparison
                  experiment={snapshot.experiment}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                />
              )}

              {activeTab === 'cross-matrix' && (
                <ReadOnlyCrossFactorMatrix
                  matrix={snapshot.crossMatrix}
                  experiment={snapshot.experiment}
                  onSelectClusterAndNavigate={(cid, tab) => handleSelectClusterAndNavigate(cid, tab)}
                />
              )}

              {activeTab === 'overview' && (
                <OverviewSection
                  universe={snapshot.universe}
                  experiment={snapshot.experiment}
                  syncStatus={snapshot.syncStatus}
                  loading={false}
                  trainingBusy={false}
                  onSelectClusterAndNavigate={handleSelectClusterAndNavigate}
                />
              )}

              {activeTab === 'nlp-citations' && (
                <ReadOnlyNLPCitations
                  experiment={snapshot.experiment}
                  nlpSummaries={snapshot.nlpSummaries}
                  crossMatrix={snapshot.crossMatrix}
                  selectedClusterId={activeClusterId}
                  onSelectClusterId={setActiveClusterId}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
