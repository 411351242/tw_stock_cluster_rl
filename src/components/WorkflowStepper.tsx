import React from 'react';
import { ArrowLeft, ArrowRight, CheckCircle2, RefreshCw, RotateCcw, Zap } from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  ClusteringConfig,
  CrossFactorJobStatus,
  DataSyncStatus,
  RealExperimentResult,
} from '../shared/quantModel';

export interface WorkflowNavStep<T extends string = string> {
  id: T;
  index: string;
  label: string;
  shortTitle: string;
}

interface WorkflowStepperProps<T extends string> {
  items: ReadonlyArray<WorkflowNavStep<T>>;
  activeId: T;
  onSelect: (id: T) => void;
  clusteringConfig?: ClusteringConfig;
  experiment?: RealExperimentResult | null;
  syncStatus?: DataSyncStatus | null;
  trainingBusy?: boolean;
  diagnoseBusy?: boolean;
  crossJob?: CrossFactorJobStatus | null;
  isSpectrumPreview?: boolean;
  reconcilingNotice?: string | null;
  readOnlySnapshot?: boolean;
  isExpressMode?: boolean;
}

export function WorkflowStepper<T extends string>({
  items,
  activeId,
  onSelect,
  clusteringConfig,
  experiment = null,
  syncStatus = null,
  trainingBusy = false,
  diagnoseBusy = false,
  crossJob = null,
  isSpectrumPreview = false,
  reconcilingNotice = null,
  readOnlySnapshot = false,
  isExpressMode = false,
}: WorkflowStepperProps<T>) {
  const currentIdx = Math.max(
    0,
    items.findIndex((item) => item.id === activeId)
  );
  const currentItem = items[currentIdx];
  const prevItem = currentIdx > 0 ? items[currentIdx - 1] : null;
  const nextItem = currentIdx < items.length - 1 ? items[currentIdx + 1] : null;
  const firstItem = items[0];

  const handleNavigate = (targetId: T) => {
    onSelect(targetId);
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const effectiveConfig = clusteringConfig ?? experiment?.config.clustering;
  const effectiveK = effectiveConfig?.k ?? 6;
  const algoLabel = effectiveConfig
    ? (CLUSTERING_ALGORITHMS[effectiveConfig.algorithm]?.label ?? effectiveConfig.algorithm)
    : '分位數 K-Means';
  const isBusy = Boolean(
    reconcilingNotice || trainingBusy || diagnoseBusy || crossJob?.running
  );

  const syncPct =
    syncStatus && syncStatus.totalUniverse > 0
      ? Math.min(100, Math.round((syncStatus.cachedCount / syncStatus.totalUniverse) * 100))
      : 0;

  let progressMessage = effectiveConfig
    ? `${readOnlySnapshot ? '快照設定' : '現行設定'} K=${effectiveK}（${algoLabel}）· 合格訓練樣本 ${experiment?.eligibleStockCount ?? 0} 檔 · 交叉矩陣${crossJob?.result ? '已完成' : '待執行'}`
    : '正在載入研究進度與實驗參數...';
  if (reconcilingNotice) {
    progressMessage = reconcilingNotice;
  } else if (trainingBusy) {
    progressMessage = `正在依現行分群設定（K=${effectiveK} · ${algoLabel}）自動重訓群組 1～${effectiveK} 模型與未分群之對照模型，完成後將自動覆寫保存...`;
  } else if (diagnoseBusy) {
    progressMessage = `正在重算訓練集分群幾何與輪廓係數（K=${effectiveK} · ${algoLabel}）...`;
  } else if (crossJob?.running) {
    progressMessage = `正在執行 4 架構 × ${effectiveK} 群組交叉實驗（已完成 ${crossJob.completedCount} / ${crossJob.totalCount}）...`;
  } else if (isSpectrumPreview) {
    progressMessage = `分群光譜已即時更新至 K=${effectiveK}，待強化學習模型重訓後同步樣本外帳本。`;
  }

  return (
    <nav
      aria-label="資料科學章節步驟與進度導覽"
      className={`rounded-lg px-4 py-3 sm:px-5 space-y-2.5 border transition-colors ${
        isBusy
          ? 'bg-sky-950/35 border-sky-800/80'
          : 'bg-[#0F172A] border-slate-800/90'
      }`}
    >
      {/* Row 1: Step Navigation (Prev / Step Progress / Next) */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
        {isExpressMode ? (
          <>
            <div className="flex items-center gap-2 text-xs text-sky-400 font-medium whitespace-nowrap">
              <Zap className="w-3.5 h-3.5 shrink-0" />
              <span>00. 快速實驗版 · 單頁整合工作台</span>
            </div>

            <div className="flex items-center justify-center gap-3">
              <span className="text-xs text-slate-400 whitespace-nowrap">
                切換完整章節 01～09：
              </span>
              <div className="hidden md:flex items-center gap-1" aria-hidden="true">
                {items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavigate(item.id)}
                    title={item.label}
                    className="w-3 h-1.5 rounded-sm bg-slate-700 hover:bg-sky-400 transition-colors cursor-pointer"
                  />
                ))}
              </div>
            </div>

            <div className="flex items-center justify-end">
              {firstItem && (
                <button
                  type="button"
                  onClick={() => handleNavigate(firstItem.id)}
                  className="w-full sm:w-auto px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700/80 rounded-md hover:border-sky-500 hover:text-white transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>進入完整 9 步流程：{firstItem.index}. {firstItem.shortTitle}</span>
                  <ArrowRight className="w-3.5 h-3.5 shrink-0" />
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center justify-start">
              {prevItem ? (
                <button
                  type="button"
                  onClick={() => handleNavigate(prevItem.id)}
                  className="w-full sm:w-auto px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700/80 rounded-md hover:border-slate-500 hover:text-white transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <ArrowLeft className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                  <span>上一步：{prevItem.index}. {prevItem.shortTitle}</span>
                </button>
              ) : (
                <span className="text-xs text-slate-400 font-mono-tabular whitespace-nowrap px-1">
                  資料科學研究起點 · {currentItem?.index ?? '01'}
                </span>
              )}
            </div>

            <div className="flex items-center justify-center gap-3">
              <span className="text-xs font-mono-tabular text-slate-300 whitespace-nowrap">
                步驟 <strong className="text-sky-400">{currentIdx + 1}</strong> / {items.length}
                <span className="hidden lg:inline text-slate-400">
                  {' '}
                  · {currentItem?.shortTitle}
                </span>
              </span>
              <div className="hidden md:flex items-center gap-1" aria-hidden="true">
                {items.map((item, idx) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavigate(item.id)}
                    title={item.label}
                    className={`h-1.5 rounded-sm transition-colors cursor-pointer ${
                      idx === currentIdx
                        ? 'w-5 bg-sky-400'
                        : idx < currentIdx
                          ? 'w-2.5 bg-sky-500/45 hover:bg-sky-400/70'
                          : 'w-2.5 bg-slate-700 hover:bg-slate-500'
                    }`}
                  />
                ))}
              </div>
            </div>

            <div className="flex items-center justify-end">
              {nextItem ? (
                <button
                  type="button"
                  onClick={() => handleNavigate(nextItem.id)}
                  className="w-full sm:w-auto px-3.5 py-1.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>下一步：{nextItem.index}. {nextItem.shortTitle}</span>
                  <ArrowRight className="w-3.5 h-3.5 shrink-0" />
                </button>
              ) : firstItem ? (
                <button
                  type="button"
                  onClick={() => handleNavigate(firstItem.id)}
                  className="w-full sm:w-auto px-3.5 py-1.5 text-xs font-medium bg-[#161F30] text-sky-300 border border-sky-500/40 rounded-md hover:bg-sky-500/15 transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5 shrink-0" />
                  <span>回到起點：{firstItem.index}. {firstItem.shortTitle}</span>
                </button>
              ) : null}
            </div>
          </>
        )}
      </div>

      {/* Row 2: Live Progress & Pipeline Status */}
      <div className="pt-2 border-t border-slate-800/80 flex flex-col lg:flex-row lg:items-center justify-between gap-2 text-xs">
        <div className={`flex items-center gap-2 ${isBusy ? 'text-sky-200' : 'text-slate-300'}`}>
          {isBusy ? (
            <RefreshCw className="w-3.5 h-3.5 text-sky-400 animate-spin shrink-0" />
          ) : (
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
          )}
          <span>{progressMessage}</span>
        </div>

        {syncStatus && (
          <div className="flex items-center gap-2.5 text-[11px] font-mono-tabular text-slate-400 whitespace-nowrap shrink-0">
            {syncStatus.running ? (
              <span className="inline-flex items-center gap-1.5 text-sky-300">
                <RefreshCw className="w-3 h-3 animate-spin text-sky-400" />
                背景抓檔 {syncStatus.cachedCount.toLocaleString()} /{' '}
                {syncStatus.totalUniverse.toLocaleString()} 檔（{syncPct}%）
              </span>
            ) : (
              <span>
                全市場日線快取 {syncStatus.cachedCount.toLocaleString()} /{' '}
                {syncStatus.totalUniverse.toLocaleString()} 檔（{syncPct}%）
              </span>
            )}
            <div className="w-20 h-1.5 bg-[#090D16] rounded-full overflow-hidden border border-slate-800">
              <div
                className="h-full bg-sky-500 transition-all duration-300"
                style={{ width: `${syncPct}%` }}
              />
            </div>
          </div>
        )}
      </div>
    </nav>
  );
}
