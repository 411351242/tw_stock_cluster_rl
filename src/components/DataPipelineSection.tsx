import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  Database,
  Download,
  Pause,
  Play,
  Search,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
} from 'lucide-react';
import {
  CLUSTER_PROFILES,
  DataSyncStatus,
  MarketType,
  MarketUniverseResponse,
  RealExperimentResult,
  SplitSegment,
  StockClusterPoint,
  StockTimeSeriesDetail,
} from '../shared/quantModel';

interface DataPipelineSectionProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  syncStatus: DataSyncStatus | null;
  trainingBusy?: boolean;
  onStartFullSync?: () => Promise<void>;
  onPauseFullSync?: () => Promise<void>;
  onRetrainWithLatestData?: () => void;
}

type DatasetScope = 'timeseries_5y' | 'snapshot_1d';
type TableViewMode = 'split' | 'raw' | 'processed';
const PAGE_SIZE = 25;

function escapeCsvCell(val: string | number): string {
  const s = String(val ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export const DataPipelineSection: React.FC<DataPipelineSectionProps> = ({
  universe,
  experiment,
  syncStatus,
  trainingBusy = false,
  onStartFullSync,
  onPauseFullSync,
  onRetrainWithLatestData,
}) => {
  const [datasetScope, setDatasetScope] = useState<DatasetScope>('timeseries_5y');

  // --- 5-Year Time Series State ---
  const [seriesCodeInput, setSeriesCodeInput] = useState('2330');
  const [activeSeriesCode, setActiveSeriesCode] = useState('2330');
  const [seriesDetail, setSeriesDetail] = useState<StockTimeSeriesDetail | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [splitFilter, setSplitFilter] = useState<'ALL' | SplitSegment>('ALL');
  const [seriesPage, setSeriesPage] = useState(1);

  // --- 1-Day Full Market Snapshot State ---
  const [viewMode, setViewMode] = useState<TableViewMode>('split');
  const [marketFilter, setMarketFilter] = useState<'ALL' | MarketType>('ALL');
  const [clusterFilter, setClusterFilter] = useState<number | 'all'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);
  const [inspectedStock, setInspectedStock] = useState<StockClusterPoint | null>(null);
  const [copiedKey, setCopiedKey] = useState<'raw' | 'processed' | null>(null);

  const trainPct = experiment?.config.trainPct ?? 60;
  const testPct = experiment?.config.testPct ?? 25;
  const minDays = experiment?.config.minTradingDays ?? 750;

  useEffect(() => {
    if (datasetScope !== 'timeseries_5y') return;
    let cancelled = false;
    setSeriesLoading(true);
    setSeriesError(null);

    fetch(
      `/api/data/series/${encodeURIComponent(activeSeriesCode)}?trainPct=${trainPct}&testPct=${testPct}&minTradingDays=${minDays}`
    )
      .then(async (res) => {
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || '無法載入五年期歷史資料');
        return d as StockTimeSeriesDetail;
      })
      .then((d) => {
        if (!cancelled) {
          setSeriesDetail(d);
          setSeriesPage(1);
          setSeriesLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSeriesError(err instanceof Error ? err.message : '載入失敗');
          setSeriesLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeSeriesCode, datasetScope, trainPct, testPct, minDays]);

  const filteredSeriesRows = useMemo(() => {
    if (!seriesDetail) return [];
    const merged = seriesDetail.processedRows.map((p, idx) => ({
      raw: seriesDetail.rawBars[idx],
      processed: p,
    }));
    const reversed = [...merged].reverse(); // newest first
    if (splitFilter === 'ALL') return reversed;
    return reversed.filter((r) => r.processed.split === splitFilter);
  }, [seriesDetail, splitFilter]);

  const seriesTotalPages = Math.max(1, Math.ceil(filteredSeriesRows.length / PAGE_SIZE));
  const seriesPageRows = useMemo(() => {
    const start = (seriesPage - 1) * PAGE_SIZE;
    return filteredSeriesRows.slice(start, start + PAGE_SIZE);
  }, [filteredSeriesRows, seriesPage]);

  const handleDownload5YSeriesCsv = (kind: 'raw' | 'processed') => {
    if (!seriesDetail) return;
    let headers: string[];
    let rows: string[][];
    if (kind === 'raw') {
      headers = ['date', 'open', 'high', 'low', 'close', 'volume'];
      rows = seriesDetail.rawBars.map((b) =>
        [b.date, b.open, b.high, b.low, b.close, b.volume].map(escapeCsvCell)
      );
    } else {
      headers = [
        'date',
        'split',
        'close',
        'ret1dPct',
        'ret5dPct',
        'ret20dPct',
        'vol20dPct',
        'ma20GapPct',
        'rsi14',
        'volumeRatio',
      ];
      rows = seriesDetail.processedRows.map((p) =>
        [
          p.date,
          p.split,
          p.close,
          p.ret1dPct,
          p.ret5dPct,
          p.ret20dPct,
          p.vol20dPct,
          p.ma20GapPct,
          p.rsi14,
          p.volumeRatio,
        ].map(escapeCsvCell)
      );
    }
    const csv = '\uFEFF' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${seriesDetail.code}-5Y-${kind}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  // --- Snapshot Filters ---
  const filteredStocks = useMemo(() => {
    const all = universe?.stocks ?? [];
    const q = searchQuery.trim().toLowerCase();
    return all.filter((s) => {
      if (marketFilter !== 'ALL' && s.market !== marketFilter) return false;
      if (clusterFilter !== 'all' && s.clusterId !== clusterFilter) return false;
      if (
        q &&
        !s.code.toLowerCase().includes(q) &&
        !s.name.toLowerCase().includes(q) &&
        !s.sector.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [universe, marketFilter, clusterFilter, searchQuery]);

  const totalPages = Math.max(1, Math.ceil(filteredStocks.length / PAGE_SIZE));

  useEffect(() => {
    setPage(1);
  }, [marketFilter, clusterFilter, searchQuery]);

  useEffect(() => {
    if (!inspectedStock && filteredStocks.length > 0) {
      const tsmc = filteredStocks.find((s) => s.code === '2330') ?? filteredStocks[0];
      setInspectedStock(tsmc);
    }
  }, [filteredStocks, inspectedStock]);

  const pageRows = useMemo(() => {
    const start = (page - 1) * PAGE_SIZE;
    return filteredStocks.slice(start, start + PAGE_SIZE);
  }, [filteredStocks, page]);

  const handleCopyJson = async (kind: 'raw' | 'processed') => {
    if (!inspectedStock) return;
    const content =
      kind === 'raw'
        ? JSON.stringify(inspectedStock.rawPayload ?? {}, null, 2)
        : JSON.stringify(inspectedStock, null, 2);
    try {
      await navigator.clipboard.writeText(content);
      setCopiedKey(kind);
      window.setTimeout(() => setCopiedKey((prev) => (prev === kind ? null : prev)), 1600);
    } catch {
      // ignore
    }
  };

  const handleDownloadSnapshotCsv = (kind: 'raw' | 'processed') => {
    const tradeDate = universe?.meta.tradeDate ?? new Date().toISOString().slice(0, 10);
    let headers: string[];
    let rows: string[][];
    if (kind === 'raw') {
      headers = [
        'sourceEndpoint',
        'rawDate',
        'rawCode',
        'rawName',
        'rawIndustryCode',
        'rawOpen',
        'rawHigh',
        'rawLow',
        'rawClose',
        'rawChange',
        'rawVolume',
      ];
      rows = filteredStocks.map((s) => {
        const r = s.rawPayload;
        return [
          r?.sourceEndpoint ?? '',
          r?.rawDate ?? '',
          r?.rawCode ?? s.code,
          r?.rawName ?? s.name,
          r?.rawIndustryCode ?? '',
          r?.rawOpen ?? '',
          r?.rawHigh ?? '',
          r?.rawLow ?? '',
          r?.rawClose ?? '',
          r?.rawChange ?? '',
          r?.rawVolume ?? '',
        ].map(escapeCsvCell);
      });
    } else {
      headers = [
        'tradeDate',
        'code',
        'name',
        'market',
        'sector',
        'price',
        'changePct',
        'annualVolPct',
        'momentum60dPct',
        'beta',
        'clusterId',
      ];
      rows = filteredStocks.map((s) =>
        [
          s.tradeDate,
          s.code,
          s.name,
          s.market,
          s.sector,
          s.price,
          s.changePct,
          s.annualVolPct,
          s.momentum60dPct,
          s.beta,
          s.clusterId,
        ].map(escapeCsvCell)
      );
    }
    const csv = '\uFEFF' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tw-stock-snapshot-${kind}-${tradeDate}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Top Switcher between 5Y Multi-Day Series and 1D Full Market Snapshot */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            01. 原始資料（Raw Data）與經處理資料（Processed Data）管線檢視器
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 font-mono-tabular">
            五年期日線因果序列（TRAIN {trainPct}% / TEST {testPct}% / RESERVE {Math.max(5, 100 - trainPct - testPct)}%）· TWSE + TPEx 當日收盤快照
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md self-start">
          <button
            type="button"
            onClick={() => setDatasetScope('timeseries_5y')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              datasetScope === 'timeseries_5y'
                ? 'bg-sky-500 text-slate-950'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            五年期多日歷史序列 (Train / Test / Reserve)
          </button>
          <button
            type="button"
            onClick={() => setDatasetScope('snapshot_1d')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              datasetScope === 'snapshot_1d'
                ? 'bg-sky-500 text-slate-950'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            全市場當日快照 (TWSE + TPEx)
          </button>
        </div>
      </section>

      {/* Auto-Resume Full-Market 5-Year Historical Sync Monitor */}
      {syncStatus && (
        <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-2.5">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-100">
                <Database className="w-4 h-4 text-sky-400 shrink-0" />
                <span>全市場五年期歷史日線背景接續抓取（開機自動啟動，略過已快取個股）</span>
              </div>
              <p className="text-[11px] text-slate-400 font-mono-tabular">
                已補齊 {syncStatus.cachedCount.toLocaleString()} /{' '}
                {syncStatus.totalUniverse.toLocaleString()} 檔上市櫃個股（
                {syncStatus.totalUniverse > 0
                  ? Math.min(100, Math.round((syncStatus.cachedCount / syncStatus.totalUniverse) * 100))
                  : 0}
                %）· 合格訓練樣本 {syncStatus.eligibleCount.toLocaleString()} 檔 · 新創／不足{' '}
                {syncStatus.excludedNewCount.toLocaleString()} 檔
                {syncStatus.running && syncStatus.currentBatchTicker
                  ? ` · 正在接續抓取：${syncStatus.currentBatchTicker}`
                  : syncStatus.cachedCount >= syncStatus.totalUniverse && syncStatus.totalUniverse > 0
                    ? ' · 全市場五年期歷史序列已全數快取完成'
                    : ' · 背景佇列已暫停，可隨時接續'}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {onRetrainWithLatestData &&
                syncStatus.eligibleCount > (experiment?.eligibleStockCount ?? 0) && (
                  <button
                    type="button"
                    disabled={trainingBusy}
                    onClick={onRetrainWithLatestData}
                    className="px-3 py-1.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 disabled:opacity-50 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${trainingBusy ? 'animate-spin' : ''}`} />
                    納入新增 {syncStatus.eligibleCount - (experiment?.eligibleStockCount ?? 0)} 檔重訓模型
                  </button>
                )}

              {syncStatus.running ? (
                onPauseFullSync && (
                  <button
                    type="button"
                    onClick={onPauseFullSync}
                    className="px-3 py-1.5 text-xs font-medium bg-amber-500 text-slate-950 rounded-md hover:bg-amber-400 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Pause className="w-3.5 h-3.5" />
                    暫停背景補齊
                  </button>
                )
              ) : (
                onStartFullSync &&
                syncStatus.cachedCount < syncStatus.totalUniverse && (
                  <button
                    type="button"
                    onClick={onStartFullSync}
                    className="px-3 py-1.5 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-sky-500 inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5 text-sky-400" />
                    接續抓取剩餘個股
                  </button>
                )
              )}
            </div>
          </div>

          <div className="w-full h-1.5 bg-[#090D16] rounded-full overflow-hidden border border-slate-800">
            <div
              className="h-full bg-sky-500 transition-all duration-300"
              style={{
                width: `${
                  syncStatus.totalUniverse > 0
                    ? Math.min(100, Math.round((syncStatus.cachedCount / syncStatus.totalUniverse) * 100))
                    : 0
                }%`,
              }}
            />
          </div>
        </section>
      )}

      {datasetScope === 'timeseries_5y' ? (
        <>
          {/* Ticker Selector & Split Summary */}
          <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-4">
            <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-2.5">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (seriesCodeInput.trim()) {
                      setActiveSeriesCode(seriesCodeInput.trim().toUpperCase());
                    }
                  }}
                  className="flex items-center gap-2"
                >
                  <input
                    type="text"
                    value={seriesCodeInput}
                    onChange={(e) => setSeriesCodeInput(e.target.value)}
                    placeholder="輸入台股代號 (如 2330)"
                    className="w-40 px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-100 font-mono-tabular focus:outline-none focus:border-sky-500"
                  />
                  <button
                    type="submit"
                    className="px-3 py-1.5 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 cursor-pointer whitespace-nowrap"
                  >
                    查詢 5 年序列
                  </button>
                </form>

                {syncStatus && syncStatus.cachedCodes.length > 0 && (
                  <select
                    value={activeSeriesCode}
                    onChange={(e) => {
                      setSeriesCodeInput(e.target.value);
                      setActiveSeriesCode(e.target.value);
                    }}
                    aria-label="快速切換已快取公司"
                    className="px-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-200 focus:outline-none focus:border-sky-500 cursor-pointer"
                  >
                    {syncStatus.cachedCodes.map((c) => (
                      <option key={c.code} value={c.code}>
                        {c.code} {c.name} ({c.barCount} 日 · {c.market})
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                  {(['ALL', 'TRAIN', 'TEST', 'RESERVE'] as const).map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => {
                        setSplitFilter(sp);
                        setSeriesPage(1);
                      }}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors cursor-pointer ${
                        splitFilter === sp
                          ? 'bg-slate-700 text-slate-50'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {sp === 'ALL' ? '全部區間' : sp}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => handleDownload5YSeriesCsv('raw')}
                  disabled={!seriesDetail}
                  className="px-3 py-1.5 text-xs bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-slate-500 disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 text-amber-400" />
                  匯出 5Y Raw CSV
                </button>
                <button
                  type="button"
                  onClick={() => handleDownload5YSeriesCsv('processed')}
                  disabled={!seriesDetail}
                  className="px-3 py-1.5 text-xs bg-sky-500 text-slate-950 font-medium rounded-md hover:bg-sky-400 disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  匯出 5Y Processed CSV
                </button>
              </div>
            </div>

            {seriesDetail && (() => {
              const trainRows = seriesDetail.processedRows.filter((r) => r.split === 'TRAIN');
              const testRows = seriesDetail.processedRows.filter((r) => r.split === 'TEST');
              const resRows = seriesDetail.processedRows.filter((r) => r.split === 'RESERVE');
              const rangeStr = (arr: typeof trainRows) =>
                arr.length > 0 ? `${arr[0].date}~${arr[arr.length - 1].date}` : '--';
              return (
                <div className="space-y-2.5 pt-3 border-t border-slate-800/80 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2 text-slate-300">
                      <span className="font-semibold text-slate-100">
                        {seriesDetail.code} {seriesDetail.name}
                      </span>
                      <span className="text-slate-500">·</span>
                      <span>{seriesDetail.market} · {seriesDetail.sector}</span>
                      <span className="text-slate-500">·</span>
                      <span className="font-mono-tabular text-slate-400">
                        掛牌日 {seriesDetail.listingDate || '--'}
                      </span>
                      <span className="text-slate-500">·</span>
                      <span className={seriesDetail.eligible ? 'text-emerald-400' : 'text-rose-400'}>
                        {seriesDetail.eligible ? '合格納入五年訓練母體' : seriesDetail.excludeReason}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-5 gap-y-1 font-mono-tabular text-[11px] bg-[#0D131F] border border-slate-800 rounded px-3 py-2">
                    <span className="text-sky-400">
                      TRAIN ({trainPct}%): {rangeStr(trainRows)} ({seriesDetail.splitSummary.trainCount}日)
                    </span>
                    <span className="text-amber-400">
                      TEST ({testPct}%): {rangeStr(testRows)} ({seriesDetail.splitSummary.testCount}日)
                    </span>
                    <span className="text-violet-400">
                      RESERVE ({Math.max(5, 100 - trainPct - testPct)}%): {rangeStr(resRows)} ({seriesDetail.splitSummary.reserveCount}日)
                    </span>
                  </div>
                </div>
              );
            })()}
          </section>

          {/* 5Y Daily Table */}
          <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-800/80 flex items-center justify-between text-xs text-slate-400">
              <span className="font-mono-tabular">
                左側琥珀：Yahoo Finance 原始 OHLCV · 右側青藍：因果特徵向量 (Processed)
              </span>
              <div className="flex items-center gap-2 font-mono-tabular shrink-0">
                <span>共 {filteredSeriesRows.length} 個交易日</span>
                <span>第 {seriesPage} / {seriesTotalPages} 頁</span>
                <button
                  type="button"
                  disabled={seriesPage <= 1}
                  onClick={() => setSeriesPage((p) => Math.max(1, p - 1))}
                  className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={seriesPage >= seriesTotalPages}
                  onClick={() => setSeriesPage((p) => Math.min(seriesTotalPages, p + 1))}
                  className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {seriesLoading ? (
              <div className="py-12 flex items-center justify-center gap-2 text-xs text-slate-400">
                <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
                正在讀取 {activeSeriesCode} 五年期日線與計算因果特徵...
              </div>
            ) : seriesError ? (
              <div className="py-12 text-center text-xs text-rose-400">{seriesError}</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] font-medium">
                      <th className="py-2.5 px-3 text-slate-300 whitespace-nowrap">交易日</th>
                      <th className="py-2.5 px-2 text-slate-300 whitespace-nowrap">切分區間</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 whitespace-nowrap">[Raw] Open</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 whitespace-nowrap">[Raw] High</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 whitespace-nowrap">[Raw] Low</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 whitespace-nowrap">[Raw] Close</th>
                      <th className="py-2.5 px-2 text-right text-amber-400 whitespace-nowrap">[Raw] Volume</th>
                      <th className="py-2.5 px-2 text-center text-slate-600">→</th>
                      <th className="py-2.5 px-2 text-right text-sky-400 whitespace-nowrap">1D報酬%</th>
                      <th className="py-2.5 px-2 text-right text-sky-400 whitespace-nowrap">5D報酬%</th>
                      <th className="py-2.5 px-2 text-right text-sky-400 whitespace-nowrap">20D報酬%</th>
                      <th className="py-2.5 px-2 text-right text-sky-400 whitespace-nowrap">20D年化波動</th>
                      <th className="py-2.5 px-2 text-right text-sky-400 whitespace-nowrap">MA20乖離</th>
                      <th className="py-2.5 px-3 text-right text-sky-400 whitespace-nowrap">RSI14 / 量比</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 text-xs font-mono-tabular">
                    {seriesPageRows.map(({ raw, processed }) => {
                      const splitColor =
                        processed.split === 'TRAIN'
                          ? 'text-sky-400'
                          : processed.split === 'TEST'
                            ? 'text-amber-400'
                            : 'text-violet-400';
                      return (
                        <tr key={processed.date} className="hover:bg-[#161F30]/75">
                          <td className="py-2 px-3 text-slate-200 whitespace-nowrap">{raw.date}</td>
                          <td className={`py-2 px-2 font-semibold whitespace-nowrap ${splitColor}`}>
                            {processed.split}
                          </td>
                          <td className="py-2 px-2 text-right text-slate-300">{raw.open.toFixed(2)}</td>
                          <td className="py-2 px-2 text-right text-slate-300">{raw.high.toFixed(2)}</td>
                          <td className="py-2 px-2 text-right text-slate-300">{raw.low.toFixed(2)}</td>
                          <td className="py-2 px-2 text-right text-slate-100 font-semibold">{raw.close.toFixed(2)}</td>
                          <td className="py-2 px-2 text-right text-slate-400">{raw.volume.toLocaleString()}</td>
                          <td className="py-2 px-2 text-center text-slate-600">
                            <ArrowRight className="w-3.5 h-3.5 inline" />
                          </td>
                          <td
                            className={`py-2 px-2 text-right ${
                              processed.ret1dPct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                            }`}
                          >
                            {processed.ret1dPct >= 0 ? '+' : ''}
                            {processed.ret1dPct.toFixed(2)}%
                          </td>
                          <td className="py-2 px-2 text-right text-slate-300">
                            {processed.ret5dPct >= 0 ? '+' : ''}
                            {processed.ret5dPct.toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-right text-slate-300">
                            {processed.ret20dPct >= 0 ? '+' : ''}
                            {processed.ret20dPct.toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-right text-slate-200">
                            {processed.vol20dPct.toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-right text-slate-300">
                            {processed.ma20GapPct >= 0 ? '+' : ''}
                            {processed.ma20GapPct.toFixed(1)}%
                          </td>
                          <td className="py-2 px-3 text-right text-slate-300 whitespace-nowrap">
                            {processed.rsi14.toFixed(1)} / {processed.volumeRatio.toFixed(2)}x
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      ) : (
        <>
          {/* 1-Day Full Market Snapshot Controls */}
          <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 flex flex-col xl:flex-row xl:items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                {(
                  [
                    { id: 'split', label: 'Raw vs. Processed 並排' },
                    { id: 'raw', label: 'Raw Data 原始欄位' },
                    { id: 'processed', label: 'Processed Data 特徵' },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setViewMode(tab.id)}
                    className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                      viewMode === tab.id
                        ? 'bg-sky-500 text-slate-950'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                {(['ALL', 'TWSE', 'TPEx'] as const).map((mkt) => (
                  <button
                    key={mkt}
                    type="button"
                    onClick={() => setMarketFilter(mkt)}
                    className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer ${
                      marketFilter === mkt
                        ? 'bg-slate-700 text-slate-50'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {mkt === 'ALL' ? '全市場' : mkt}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <div className="relative w-48">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="篩選代號/名稱..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
              </div>
              <button
                type="button"
                onClick={() => handleDownloadSnapshotCsv('raw')}
                className="px-2.5 py-1.5 text-xs bg-[#161F30] text-slate-200 border border-slate-700 rounded-md hover:border-slate-500 inline-flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5 text-amber-400" />
                快照 Raw CSV
              </button>
              <button
                type="button"
                onClick={() => handleDownloadSnapshotCsv('processed')}
                className="px-2.5 py-1.5 text-xs bg-sky-500 text-slate-950 font-medium rounded-md hover:bg-sky-400 inline-flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                快照 Processed CSV
              </button>
            </div>
          </section>

          <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-800/80 flex items-center justify-between text-xs text-slate-400">
              <span>TWSE STOCK_DAY_ALL 與 TPEx tpex_mainboard_quotes 全市場即時快照</span>
              <div className="flex items-center gap-2 font-mono-tabular">
                <span>共 {filteredStocks.length.toLocaleString()} 檔</span>
                <span>第 {page} / {totalPages} 頁</span>
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="p-1 bg-[#090D16] border border-slate-700 rounded disabled:opacity-40 cursor-pointer"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 bg-[#0D131F] text-[11px] font-medium">
                    <th className="py-2.5 px-4 text-slate-300">個股</th>
                    {viewMode !== 'processed' && (
                      <>
                        <th className="py-2.5 px-3 text-amber-400">[Raw] 來源端點</th>
                        <th className="py-2.5 px-3 text-amber-400">[Raw] 民國日期</th>
                        <th className="py-2.5 px-3 text-right text-amber-400">[Raw] 收盤字串</th>
                        <th className="py-2.5 px-3 text-right text-amber-400">[Raw] 成交量字串</th>
                      </>
                    )}
                    {viewMode !== 'raw' && (
                      <>
                        <th className="py-2.5 px-3 text-sky-400">[Processed] 產業 / ISO日期</th>
                        <th className="py-2.5 px-3 text-right text-sky-400">[Processed] 漲跌幅</th>
                        <th className="py-2.5 px-4 text-right text-sky-400">[Processed] 群組</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-xs">
                  {pageRows.map((s) => {
                    const raw = s.rawPayload;
                    const cluster = CLUSTER_PROFILES[s.clusterId];
                    return (
                      <tr
                        key={`${s.market}-${s.code}`}
                        onClick={() => setInspectedStock(s)}
                        className={`cursor-pointer transition-colors ${
                          inspectedStock?.code === s.code ? 'bg-sky-500/10' : 'hover:bg-[#161F30]/75'
                        }`}
                      >
                        <td className="py-2.5 px-4 whitespace-nowrap">
                          <span className="font-mono-tabular font-semibold text-slate-100 mr-1.5">
                            {s.code}
                          </span>
                          <span className="text-slate-300">{s.name}</span>
                        </td>
                        {viewMode !== 'processed' && (
                          <>
                            <td className="py-2.5 px-3 font-mono-tabular text-[11px] text-amber-300/90 whitespace-nowrap">
                              {raw?.sourceEndpoint ?? '--'}
                            </td>
                            <td className="py-2.5 px-3 font-mono-tabular text-slate-300 whitespace-nowrap">
                              &quot;{raw?.rawDate ?? '--'}&quot;
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                              &quot;{raw?.rawClose ?? '--'}&quot;
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-400 whitespace-nowrap">
                              &quot;{raw?.rawVolume ?? '--'}&quot;
                            </td>
                          </>
                        )}
                        {viewMode !== 'raw' && (
                          <>
                            <td className="py-2.5 px-3 text-slate-300 whitespace-nowrap">
                              {s.sector} · <span className="font-mono-tabular text-[11px] text-slate-400">{s.tradeDate}</span>
                            </td>
                            <td
                              className={`py-2.5 px-3 text-right font-mono-tabular whitespace-nowrap ${
                                s.changePct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                              }`}
                            >
                              {s.changePct >= 0 ? '+' : ''}
                              {s.changePct.toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-4 text-right whitespace-nowrap text-slate-200">
                              {cluster?.shortLabel}
                            </td>
                          </>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {inspectedStock && (
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-800/80 bg-[#0D131F] flex items-center justify-between">
                  <span className="text-xs font-medium text-amber-400">
                    Raw API Payload · {inspectedStock.code} {inspectedStock.name}
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopyJson('raw')}
                    className="inline-flex items-center gap-1 text-[11px] text-slate-300 hover:text-white cursor-pointer"
                  >
                    {copiedKey === 'raw' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copiedKey === 'raw' ? '已複製' : '複製'}
                  </button>
                </div>
                <pre className="p-4 text-[11px] font-mono-tabular text-slate-300 overflow-x-auto max-h-[280px]">
                  {JSON.stringify(inspectedStock.rawPayload ?? {}, null, 2)}
                </pre>
              </div>
              <div className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-800/80 bg-[#0D131F] flex items-center justify-between">
                  <span className="text-xs font-medium text-sky-400">
                    Processed Feature Vector · {inspectedStock.code} {inspectedStock.name}
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopyJson('processed')}
                    className="inline-flex items-center gap-1 text-[11px] text-slate-300 hover:text-white cursor-pointer"
                  >
                    {copiedKey === 'processed' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copiedKey === 'processed' ? '已複製' : '複製'}
                  </button>
                </div>
                <pre className="p-4 text-[11px] font-mono-tabular text-slate-200 overflow-x-auto max-h-[280px]">
                  {JSON.stringify({ ...inspectedStock, rawPayload: undefined }, null, 2)}
                </pre>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
};
