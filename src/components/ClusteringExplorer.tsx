import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Search,
  ArrowUpRight,
  ArrowDownRight,
  Crosshair,
  RefreshCw,
} from 'lucide-react';
import {
  CLUSTERING_ALGORITHMS,
  CLUSTER_PROFILES,
  ClusteringDiagnostics,
  MarketType,
  MarketUniverseResponse,
  RL_ARCHITECTURES,
  RealExperimentResult,
  StockClusterPoint,
  StockHistoryResponse,
  StockTimeSeriesDetail,
  StockVerificationRow,
  areClusteringConfigsEqual,
} from '../shared/quantModel';

interface ClusteringExplorerProps {
  universe: MarketUniverseResponse | null;
  experiment: RealExperimentResult | null;
  diagnostics?: ClusteringDiagnostics | null;
  trainingBusy?: boolean;
  selectedClusterId: number | 'all';
  onSelectClusterId: (id: number | 'all') => void;
}

type SpectrumMode = 'train_5y' | 'snapshot_1d';
type AxisMode = 'pca' | 'risk_return';

interface Display5YStockRow extends StockVerificationRow {
  pendingRetrain: boolean;
}

export const ClusteringExplorer: React.FC<ClusteringExplorerProps> = ({
  universe,
  experiment,
  diagnostics,
  selectedClusterId,
  onSelectClusterId,
}) => {
  const [spectrumMode, setSpectrumMode] = useState<SpectrumMode>('train_5y');
  const [marketFilter, setMarketFilter] = useState<'ALL' | MarketType>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [axisMode, setAxisMode] = useState<AxisMode>('pca');

  const [selected5YStock, setSelected5YStock] = useState<Display5YStockRow | null>(null);
  const [hovered5YStock, setHovered5YStock] = useState<{
    stock: Display5YStockRow;
    x: number;
    y: number;
  } | null>(null);
  const [seriesDetail, setSeriesDetail] = useState<StockTimeSeriesDetail | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);

  const [selectedSnapshotStock, setSelectedSnapshotStock] = useState<StockClusterPoint | null>(null);
  const [hoveredSnapshotStock, setHoveredSnapshotStock] = useState<{
    stock: StockClusterPoint;
    x: number;
    y: number;
  } | null>(null);
  const [historyData, setHistoryData] = useState<StockHistoryResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const [inspectorMode, setInspectorMode] = useState<'forecast' | 'raw_processed'>('forecast');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const isPreviewFromDiagnostics = Boolean(
    diagnostics &&
      (!experiment ||
        !areClusteringConfigsEqual(diagnostics.config, experiment.config.clustering))
  );

  const activeArchMeta = experiment
    ? RL_ARCHITECTURES[experiment.config.rlArchitecture]
    : RL_ARCHITECTURES.TD_Q_LEARNING;
  const activeAlgoMeta =
    isPreviewFromDiagnostics && diagnostics
      ? CLUSTERING_ALGORITHMS[diagnostics.config.algorithm]
      : experiment
        ? CLUSTERING_ALGORITHMS[experiment.config.clustering.algorithm]
        : CLUSTERING_ALGORITHMS.KMEANS_QUANTILE;
  const kCount =
    isPreviewFromDiagnostics && diagnostics
      ? diagnostics.config.k
      : (experiment?.config.clustering.k ?? 6);

  const active5YClusters = useMemo(() => {
    if (isPreviewFromDiagnostics && diagnostics) {
      return diagnostics.perClusterQuality.map((pq) => {
        const members = diagnostics.boundaryAudit.filter(
          (b) => b.assignedClusterId === pq.clusterId
        );
        const denom = Math.max(1, members.length);
        const pcaX = members.reduce((s, m) => s + m.pcaX, 0) / denom;
        const pcaY = members.reduce((s, m) => s + m.pcaY, 0) / denom;
        const annualVolPct =
          members.reduce((s, m) => s + (m.features?.annualVol ?? 0), 0) / denom;
        const momentum60dPct =
          members.reduce((s, m) => s + (m.features?.momentum ?? 0), 0) / denom;
        return {
          clusterId: pq.clusterId,
          modelName: pq.modelName,
          label: pq.label,
          color: pq.color,
          memberCount: pq.memberCount,
          centroid: {
            pcaX,
            pcaY,
            annualVolPct,
            momentum60dPct,
          },
        };
      });
    }
    return (experiment?.clusters ?? []).map((c) => ({
      clusterId: c.clusterId,
      modelName: c.modelName,
      label: c.label,
      color: c.color,
      memberCount: c.memberCount,
      centroid: {
        pcaX: c.centroid.pcaX,
        pcaY: c.centroid.pcaY,
        annualVolPct: c.centroid.annualVolPct,
        momentum60dPct: c.centroid.momentum60dPct,
      },
    }));
  }, [isPreviewFromDiagnostics, diagnostics, experiment]);

  const all5YStocks = useMemo<Display5YStockRow[]>(() => {
    if (isPreviewFromDiagnostics && diagnostics) {
      const expByCode = new Map(
        (experiment?.stockResults ?? []).map((s) => [s.code, s] as const)
      );
      return diagnostics.boundaryAudit.map((b) => {
        const prev = expByCode.get(b.code);
        return {
          code: b.code,
          name: b.name,
          market: b.market,
          sector: b.sector,
          clusterId: b.assignedClusterId,
          modelName: b.assignedModelName,
          trainAnnualVolPct: b.features?.annualVol ?? 0,
          trainMom60dPct: b.features?.momentum ?? 0,
          trainMaxDrawdownPct: b.features?.maxDrawdown ?? 0,
          trainDownsideVolPct: b.features?.downsideVol ?? 0,
          trainTrendR2: b.features?.trendR2 ?? 0,
          pcaX: b.pcaX,
          pcaY: b.pcaY,
          silhouette: b.silhouette,
          boundaryMargin: b.margin,
          nearestAltClusterId: b.nearestAltClusterId,
          testClusterReturnPct: prev?.testClusterReturnPct ?? 0,
          testGammaReturnPct: prev?.testGammaReturnPct ?? 0,
          testClusterDirAcc: prev?.testClusterDirAcc ?? 0,
          testGammaDirAcc: prev?.testGammaDirAcc ?? 0,
          reserveClusterReturnPct: prev?.reserveClusterReturnPct ?? 0,
          reserveGammaReturnPct: prev?.reserveGammaReturnPct ?? 0,
          outperformanceTestPct: prev?.outperformanceTestPct ?? 0,
          pendingRetrain: true,
        };
      });
    }
    return (experiment?.stockResults ?? []).map((s) => ({
      ...s,
      pendingRetrain: false,
    }));
  }, [isPreviewFromDiagnostics, diagnostics, experiment]);

  // Reset cluster filter if out of range after K reduction
  useEffect(() => {
    if (typeof selectedClusterId === 'number' && selectedClusterId >= kCount) {
      onSelectClusterId('all');
    }
  }, [selectedClusterId, kCount, onSelectClusterId]);

  // --- Filtered datasets for both modes ---
  const filtered5YStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return all5YStocks.filter((s) => {
      if (marketFilter !== 'ALL' && s.market !== marketFilter) return false;
      if (selectedClusterId !== 'all' && s.clusterId !== selectedClusterId) return false;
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
  }, [all5YStocks, marketFilter, selectedClusterId, searchQuery]);

  const filteredSnapshotStocks = useMemo(() => {
    const all = universe?.stocks ?? [];
    const q = searchQuery.trim().toLowerCase();
    return all.filter((s) => {
      if (marketFilter !== 'ALL' && s.market !== marketFilter) return false;
      if (selectedClusterId !== 'all' && s.clusterId !== selectedClusterId) return false;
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
  }, [universe, marketFilter, selectedClusterId, searchQuery]);

  // Default selections & sync when cluster assignment updates
  useEffect(() => {
    if (!all5YStocks.length) return;
    const matched = selected5YStock
      ? all5YStocks.find((s) => s.code === selected5YStock.code)
      : null;
    if (!matched) {
      const tsmc = all5YStocks.find((s) => s.code === '2330') ?? all5YStocks[0];
      setSelected5YStock(tsmc);
    } else if (
      matched.clusterId !== selected5YStock?.clusterId ||
      matched.pendingRetrain !== selected5YStock?.pendingRetrain
    ) {
      setSelected5YStock(matched);
    }
  }, [all5YStocks, selected5YStock]);

  useEffect(() => {
    if (!universe?.stocks.length) return;
    if (!selectedSnapshotStock) {
      const tsmc = universe.stocks.find((s) => s.code === '2330') ?? universe.stocks[0];
      setSelectedSnapshotStock(tsmc);
    }
  }, [universe, selectedSnapshotStock]);

  // Fetch 5-Year Time Series for 5Y selected stock
  useEffect(() => {
    if (spectrumMode !== 'train_5y' || !selected5YStock) return;
    let cancelled = false;
    setSeriesLoading(true);
    setSeriesError(null);
    const trainPct = experiment?.config.trainPct ?? 60;
    const testPct = experiment?.config.testPct ?? 25;
    const minDays = experiment?.config.minTradingDays ?? 750;

    fetch(
      `/api/data/series/${encodeURIComponent(selected5YStock.code)}?trainPct=${trainPct}&testPct=${testPct}&minTradingDays=${minDays}`
    )
      .then(async (res) => {
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || '無法載入五年期個股序列');
        return d as StockTimeSeriesDetail;
      })
      .then((d) => {
        if (!cancelled) {
          setSeriesDetail(d);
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
  }, [spectrumMode, selected5YStock, experiment?.config]);

  // Fetch 90d history + 5d forecast for snapshot mode
  useEffect(() => {
    if (spectrumMode !== 'snapshot_1d' || !selectedSnapshotStock) return;
    let cancelled = false;
    setHistoryLoading(true);
    setHistoryError(null);

    const url = `/api/market/history/${encodeURIComponent(selectedSnapshotStock.code)}?market=${selectedSnapshotStock.market}&price=${selectedSnapshotStock.price}&clusterId=${selectedSnapshotStock.clusterId}`;
    fetch(url)
      .then(async (res) => {
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.error || '無法載入個股歷史走勢');
        }
        return res.json() as Promise<StockHistoryResponse>;
      })
      .then((data) => {
        if (!cancelled) {
          setHistoryData(data);
          setHistoryLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setHistoryError(err instanceof Error ? err.message : '載入失敗');
          setHistoryLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [spectrumMode, selectedSnapshotStock]);

  // Axis bounds computed dynamically for 5Y vs 1D snapshot
  const bounds = useMemo(() => {
    if (spectrumMode === 'train_5y') {
      if (axisMode === 'pca') {
        return {
          minX: -3.6,
          maxX: 3.9,
          minY: -3.3,
          maxY: 3.3,
          labelX: '訓練集行為 PCA 主成分 1（波動與回撤風險軸）',
          labelY: 'PCA 2（動能成長軸）',
        };
      }
      const vols = filtered5YStocks.map((s) => s.trainAnnualVolPct);
      const moms = filtered5YStocks.map((s) => s.trainMom60dPct);
      const minVol = vols.length ? Math.max(4, Math.floor(Math.min(...vols) - 4)) : 10;
      const maxVol = vols.length ? Math.ceil(Math.max(...vols) + 4) : 70;
      const minMom = moms.length ? Math.floor(Math.min(...moms) - 4) : -15;
      const maxMom = moms.length ? Math.ceil(Math.max(...moms) + 4) : 35;
      return {
        minX: minVol,
        maxX: Math.max(minVol + 10, maxVol),
        minY: minMom,
        maxY: Math.max(minMom + 10, maxMom),
        labelX: '訓練集年化波動率 (%)',
        labelY: '訓練集 60日平均動能 (%)',
      };
    }

    if (axisMode === 'pca') {
      return {
        minX: -3.2,
        maxX: 3.6,
        minY: -2.8,
        maxY: 2.6,
        labelX: 'PCA 主成分 1（波動與動能因子）',
        labelY: 'PCA 主成分 2（成長與流動性結構）',
      };
    }
    return {
      minX: 6,
      maxX: 62,
      minY: -15,
      maxY: 36,
      labelX: '年化股價波動率 (%)',
      labelY: '60日動能報酬 (%)',
    };
  }, [spectrumMode, axisMode, filtered5YStocks]);

  const canvasWidth = containerRef.current?.clientWidth || 720;

  // Render high-density Canvas scatter plot
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const width = container.clientWidth || 720;
    const height = 380;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const pad = { left: 48, right: 20, top: 20, bottom: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const toX = (val: number) =>
      pad.left + ((val - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
    const toY = (val: number) =>
      height - pad.bottom - ((val - bounds.minY) / (bounds.maxY - bounds.minY)) * plotH;

    ctx.fillStyle = '#0D131F';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748B';

    for (let i = 0; i <= 4; i++) {
      const vx = bounds.minX + ((bounds.maxX - bounds.minX) * i) / 4;
      const x = toX(vx);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, height - pad.bottom);
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.fillText(axisMode === 'pca' ? vx.toFixed(1) : `${vx.toFixed(0)}%`, x, height - pad.bottom + 14);

      const vy = bounds.minY + ((bounds.maxY - bounds.minY) * i) / 4;
      const y = toY(vy);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(axisMode === 'pca' ? vy.toFixed(1) : `${vy.toFixed(0)}%`, pad.left - 6, y + 3);
    }

    ctx.fillStyle = '#94A3B8';
    ctx.font = '11px "Plus Jakarta Sans", "Noto Sans TC", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(bounds.labelX, pad.left + plotW / 2, height - 6);

    if (spectrumMode === 'train_5y' && active5YClusters.length > 0) {
      // Draw cluster centroid ellipses from real 5-year Train-set clustering (live diagnostics or trained experiment)
      active5YClusters.forEach((c) => {
        if (c.memberCount === 0) return;
        if (selectedClusterId !== 'all' && selectedClusterId !== c.clusterId) return;
        const cx = toX(axisMode === 'pca' ? c.centroid.pcaX : c.centroid.annualVolPct);
        const cy = toY(axisMode === 'pca' ? c.centroid.pcaY : c.centroid.momentum60dPct);

        ctx.save();
        ctx.strokeStyle = c.color;
        ctx.globalAlpha = 0.3;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.ellipse(cx, cy, 48, 38, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      });

      // Draw each eligible stock from real 5Y training set
      filtered5YStocks.forEach((stock) => {
        const vx = axisMode === 'pca' ? stock.pcaX : stock.trainAnnualVolPct;
        const vy = axisMode === 'pca' ? stock.pcaY : stock.trainMom60dPct;
        const x = toX(vx);
        const y = toY(vy);
        if (x < pad.left || x > width - pad.right || y < pad.top || y > height - pad.bottom) return;

        const color = active5YClusters[stock.clusterId]?.color ?? '#94A3B8';
        const isSelected = selected5YStock?.code === stock.code;
        const isHovered = hovered5YStock?.stock.code === stock.code;

        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 6.5 : isHovered ? 5.5 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isSelected || isHovered ? 1 : 0.85;
        ctx.fill();

        if (isSelected || isHovered) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#F8FAFC';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });

      ctx.globalAlpha = 1;
      active5YClusters.forEach((c) => {
        if (c.memberCount === 0) return;
        if (selectedClusterId !== 'all' && selectedClusterId !== c.clusterId) return;
        const cx = toX(axisMode === 'pca' ? c.centroid.pcaX : c.centroid.annualVolPct);
        const cy = toY(axisMode === 'pca' ? c.centroid.pcaY : c.centroid.momentum60dPct);

        ctx.fillStyle = 'rgba(9, 13, 22, 0.88)';
        ctx.fillRect(cx - 26, cy - 10, 52, 18);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 1;
        ctx.strokeRect(cx - 26, cy - 10, 52, 18);

        ctx.fillStyle = '#F8FAFC';
        ctx.font = '600 10px "JetBrains Mono", "Noto Sans TC", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(c.modelName, cx, cy + 3);
      });
    } else {
      // Snapshot 1D full-market rendering
      CLUSTER_PROFILES.forEach((c) => {
        if (selectedClusterId !== 'all' && selectedClusterId !== c.id) return;
        const cx = toX(axisMode === 'pca' ? c.centroid.pcaX : c.centroid.annualVolPct);
        const cy = toY(axisMode === 'pca' ? c.centroid.pcaY : c.centroid.momentum60dPct);

        ctx.save();
        ctx.strokeStyle = c.color;
        ctx.globalAlpha = 0.28;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.ellipse(cx, cy, axisMode === 'pca' ? 54 : 62, axisMode === 'pca' ? 42 : 48, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      });

      filteredSnapshotStocks.forEach((stock) => {
        const vx = axisMode === 'pca' ? stock.pcaX : stock.annualVolPct;
        const vy = axisMode === 'pca' ? stock.pcaY : stock.momentum60dPct;
        const x = toX(vx);
        const y = toY(vy);
        if (x < pad.left || x > width - pad.right || y < pad.top || y > height - pad.bottom) return;

        const color = CLUSTER_PROFILES[stock.clusterId]?.color ?? '#94A3B8';
        const isSelected = selectedSnapshotStock?.code === stock.code;
        const isHovered = hoveredSnapshotStock?.stock.code === stock.code;

        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 6 : isHovered ? 5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isSelected || isHovered ? 1 : 0.72;
        ctx.fill();

        if (isSelected || isHovered) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#F8FAFC';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });

      ctx.globalAlpha = 1;
      CLUSTER_PROFILES.forEach((c) => {
        if (selectedClusterId !== 'all' && selectedClusterId !== c.id) return;
        const cx = toX(axisMode === 'pca' ? c.centroid.pcaX : c.centroid.annualVolPct);
        const cy = toY(axisMode === 'pca' ? c.centroid.pcaY : c.centroid.momentum60dPct);

        ctx.fillStyle = 'rgba(9, 13, 22, 0.86)';
        ctx.fillRect(cx - 24, cy - 10, 48, 18);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 1;
        ctx.strokeRect(cx - 24, cy - 10, 48, 18);

        ctx.fillStyle = '#F8FAFC';
        ctx.font = '600 10px "JetBrains Mono", "Noto Sans TC", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(c.shortLabel, cx, cy + 3);
      });
    }
  }, [
    spectrumMode,
    active5YClusters,
    filtered5YStocks,
    filteredSnapshotStocks,
    axisMode,
    bounds,
    selectedClusterId,
    selected5YStock,
    hovered5YStock,
    selectedSnapshotStock,
    hoveredSnapshotStock,
  ]);

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    const width = rect.width;
    const height = 380;
    const pad = { left: 48, right: 20, top: 20, bottom: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const toX = (val: number) =>
      pad.left + ((val - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
    const toY = (val: number) =>
      height - pad.bottom - ((val - bounds.minY) / (bounds.maxY - bounds.minY)) * plotH;

    let bestDist = 196; // 14px radius squared

    if (spectrumMode === 'train_5y') {
      let closest: Display5YStockRow | null = null;
      for (const s of filtered5YStocks) {
        const sx = toX(axisMode === 'pca' ? s.pcaX : s.trainAnnualVolPct);
        const sy = toY(axisMode === 'pca' ? s.pcaY : s.trainMom60dPct);
        const dist = (sx - mx) ** 2 + (sy - my) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          closest = s;
        }
      }
      setHovered5YStock(closest ? { stock: closest, x: mx, y: my } : null);
      setHoveredSnapshotStock(null);
    } else {
      let closest: StockClusterPoint | null = null;
      for (const s of filteredSnapshotStocks) {
        const sx = toX(axisMode === 'pca' ? s.pcaX : s.annualVolPct);
        const sy = toY(axisMode === 'pca' ? s.pcaY : s.momentum60dPct);
        const dist = (sx - mx) ** 2 + (sy - my) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          closest = s;
        }
      }
      setHoveredSnapshotStock(closest ? { stock: closest, x: mx, y: my } : null);
      setHovered5YStock(null);
    }
  };

  const handleCanvasClick = () => {
    if (spectrumMode === 'train_5y' && hovered5YStock) {
      setSelected5YStock(hovered5YStock.stock);
    } else if (spectrumMode === 'snapshot_1d' && hoveredSnapshotStock) {
      setSelectedSnapshotStock(hoveredSnapshotStock.stock);
    }
  };

  // Multi-year 5Y SVG chart with TRAIN / TEST / RESERVE boundaries
  const series5YSvg = useMemo(() => {
    if (!seriesDetail || seriesDetail.processedRows.length === 0) return null;
    const rows = seriesDetail.processedRows;
    // Downsample evenly to <= 260 points for crisp SVG rendering while preserving split cutoffs
    const step = Math.max(1, Math.floor(rows.length / 240));
    const sampled = rows.filter((_r, idx) => idx % step === 0 || idx === rows.length - 1);

    const prices = sampled.map((r) => r.close);
    const minP = Math.min(...prices) * 0.96;
    const maxP = Math.max(...prices) * 1.04;
    const span = Math.max(0.01, maxP - minP);

    const W = 540;
    const H = 210;
    const pad = { l: 46, r: 16, t: 18, b: 28 };
    const xAt = (idx: number) =>
      pad.l + (idx / Math.max(1, sampled.length - 1)) * (W - pad.l - pad.r);
    const yAt = (price: number) =>
      H - pad.b - ((price - minP) / span) * (H - pad.t - pad.b);

    const testStartIdx = sampled.findIndex((r) => r.split === 'TEST');
    const reserveStartIdx = sampled.findIndex((r) => r.split === 'RESERVE');

    const buildSplitPath = (targetSplit: 'TRAIN' | 'TEST' | 'RESERVE') => {
      const pts: string[] = [];
      sampled.forEach((r, idx) => {
        if (r.split === targetSplit) {
          pts.push(`${pts.length === 0 ? 'M' : 'L'} ${xAt(idx).toFixed(1)} ${yAt(r.close).toFixed(1)}`);
        }
      });
      return pts.join(' ');
    };

    const yTicks = [0, 0.33, 0.66, 1].map((t) => {
      const val = minP + span * t;
      return { val, y: yAt(val) };
    });

    return {
      W,
      H,
      pad,
      trainPath: buildSplitPath('TRAIN'),
      testPath: buildSplitPath('TEST'),
      reservePath: buildSplitPath('RESERVE'),
      testSplitX: testStartIdx >= 0 ? xAt(testStartIdx) : null,
      reserveSplitX: reserveStartIdx >= 0 ? xAt(reserveStartIdx) : null,
      yTicks,
      startDate: rows[0].date,
      endDate: rows[rows.length - 1].date,
      latestRow: rows[rows.length - 1],
      latestRaw: seriesDetail.rawBars[seriesDetail.rawBars.length - 1],
    };
  }, [seriesDetail]);

  // 1D snapshot 60d + 5d forecast SVG
  const stockChartSvg = useMemo(() => {
    if (!historyData || historyData.bars.length === 0) return null;
    const bars = historyData.bars.slice(-60);
    const forecast = historyData.forecast;

    const allPrices = [
      ...bars.map((b) => b.close),
      ...forecast.flatMap((f) => [f.upperBound, f.lowerBound, f.clusterRLPrice, f.globalRLPrice]),
    ];
    const minP = Math.min(...allPrices) * 0.98;
    const maxP = Math.max(...allPrices) * 1.02;
    const span = Math.max(0.01, maxP - minP);

    const W = 540;
    const H = 210;
    const pad = { l: 46, r: 16, t: 16, b: 26 };
    const totalSteps = bars.length + forecast.length - 1;

    const xAt = (idx: number) => pad.l + (idx / Math.max(1, totalSteps)) * (W - pad.l - pad.r);
    const yAt = (price: number) => H - pad.b - ((price - minP) / span) * (H - pad.t - pad.b);

    const histPath = bars
      .map((b, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(b.close).toFixed(1)}`)
      .join(' ');

    const lastIdx = bars.length - 1;
    const lastBar = bars[lastIdx];

    const clusterPath = [
      `M ${xAt(lastIdx).toFixed(1)} ${yAt(lastBar.close).toFixed(1)}`,
      ...forecast.map((f, i) => `L ${xAt(lastIdx + 1 + i).toFixed(1)} ${yAt(f.clusterRLPrice).toFixed(1)}`),
    ].join(' ');

    const globalPath = [
      `M ${xAt(lastIdx).toFixed(1)} ${yAt(lastBar.close).toFixed(1)}`,
      ...forecast.map((f, i) => `L ${xAt(lastIdx + 1 + i).toFixed(1)} ${yAt(f.globalRLPrice).toFixed(1)}`),
    ].join(' ');

    const bandUpper = [
      `${xAt(lastIdx).toFixed(1)},${yAt(lastBar.close).toFixed(1)}`,
      ...forecast.map((f, i) => `${xAt(lastIdx + 1 + i).toFixed(1)},${yAt(f.upperBound).toFixed(1)}`),
    ];
    const bandLower = [...forecast]
      .reverse()
      .map((f, idx) => {
        const origIdx = forecast.length - 1 - idx;
        return `${xAt(lastIdx + 1 + origIdx).toFixed(1)},${yAt(f.lowerBound).toFixed(1)}`;
      });
    const bandPolygon = [...bandUpper, ...bandLower].join(' ');

    const yTicks = [0, 0.33, 0.66, 1].map((t) => {
      const val = minP + span * t;
      return { val, y: yAt(val) };
    });

    return {
      W,
      H,
      pad,
      histPath,
      clusterPath,
      globalPath,
      bandPolygon,
      splitX: xAt(lastIdx),
      yTicks,
      startDate: bars[0].date,
      lastDate: lastBar.date,
    };
  }, [historyData]);

  const clusterButtons =
    spectrumMode === 'train_5y' && active5YClusters.length > 0
      ? active5YClusters.map((c) => ({
          id: c.clusterId,
          shortLabel: c.modelName,
          fullName: c.label,
          color: c.color,
        }))
      : CLUSTER_PROFILES.map((c) => ({
          id: c.id,
          shortLabel: c.shortLabel,
          fullName: c.name,
          color: c.color,
        }));

  const active5YCluster =
    selected5YStock && active5YClusters.length > 0
      ? active5YClusters[selected5YStock.clusterId] ?? active5YClusters[0]
      : active5YClusters[0];
  const activeSnapshotProfile = selectedSnapshotStock
    ? CLUSTER_PROFILES[selectedSnapshotStock.clusterId]
    : CLUSTER_PROFILES[0];

  return (
    <div className="space-y-6">
      {/* Spectrum Mode & Filter Toolbar */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg p-4 space-y-3">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
          <div className="flex flex-wrap items-center gap-3">
            {/* Primary Mode Toggle: 5Y Real Clusters vs 1D Full Market Snapshot */}
            <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setSpectrumMode('train_5y')}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  spectrumMode === 'train_5y'
                    ? 'bg-sky-500 text-slate-950'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                五年期訓練集分群（1～{kCount} 群）
              </button>
              <button
                type="button"
                onClick={() => {
                  if (typeof selectedClusterId === 'number' && selectedClusterId >= 6) {
                    onSelectClusterId('all');
                  }
                  setSpectrumMode('snapshot_1d');
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  spectrumMode === 'snapshot_1d'
                    ? 'bg-sky-500 text-slate-950'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                全市場當日快照（{universe?.meta.totalCount.toLocaleString() ?? '1,900+'} 檔）
              </button>
            </div>

            {spectrumMode === 'train_5y' && experiment && (
              <div className="text-[11px] text-slate-400 font-mono-tabular">
                訓練集 {experiment.splitBoundaries.trainStart} → {experiment.splitBoundaries.trainEnd}（{experiment.splitBoundaries.trainDays} 日 · 因子 A {activeAlgoMeta.label} · 因子 C {activeArchMeta.shortName}）
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative flex-1 sm:w-56">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="搜尋代號、股名或產業..."
                className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#090D16] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
              />
            </div>

            <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setAxisMode('pca')}
                className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  axisMode === 'pca' ? 'bg-slate-700 text-slate-50' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                PCA 空間
              </button>
              <button
                type="button"
                onClick={() => setAxisMode('risk_return')}
                className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  axisMode === 'risk_return' ? 'bg-slate-700 text-slate-50' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                波動 × 動能
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Market Filter */}
          <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            {(['ALL', 'TWSE', 'TPEx'] as const).map((mkt) => (
              <button
                key={mkt}
                type="button"
                onClick={() => setMarketFilter(mkt)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  marketFilter === mkt
                    ? 'bg-slate-700 text-slate-50'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {mkt === 'ALL' ? '全部上市櫃' : mkt === 'TWSE' ? 'TWSE 上市' : 'TPEx 上櫃'}
              </button>
            ))}
          </div>

          {/* Cluster Filter Tabs */}
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
            <button
              type="button"
              onClick={() => onSelectClusterId('all')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                selectedClusterId === 'all'
                  ? 'bg-slate-700 text-slate-50'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              全群組
            </button>
            {clusterButtons.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onSelectClusterId(c.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedClusterId === c.id
                    ? 'bg-[#161F30] text-slate-50 border border-slate-600'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                <span
                  className="w-2 h-2 rounded-xs shrink-0"
                  style={{ backgroundColor: c.color }}
                  aria-hidden="true"
                />
                {c.shortLabel}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Main Split: Scatter Map (Left) + Individual Stock Inspector (Right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <section className="xl:col-span-7 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-4 mb-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                {spectrumMode === 'train_5y'
                  ? `五年期訓練集「${activeAlgoMeta.label}」分群光譜（K=${kCount} · ${filtered5YStocks.length} 檔合格）`
                  : `全市場當日橫斷面分群散佈圖（${filteredSnapshotStocks.length.toLocaleString()} 檔）`}
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {spectrumMode === 'train_5y'
                  ? '座標與群心僅由訓練期計算；點選個股檢視五年三段路徑與模型對照'
                  : '懸停檢視即時報價座標；點選個股載入近 60 日走勢與未來 5 日推論'}
              </p>
            </div>
            <span className="text-[11px] text-slate-400 font-mono-tabular whitespace-nowrap shrink-0">
              {axisMode === 'pca' ? 'PC1 × PC2' : 'Vol × Mom60D'}
            </span>
          </div>

          <div ref={containerRef} className="relative w-full rounded-md overflow-hidden border border-slate-800">
            <canvas
              ref={canvasRef}
              onMouseMove={handleCanvasMouseMove}
              onMouseLeave={() => {
                setHovered5YStock(null);
                setHoveredSnapshotStock(null);
              }}
              onClick={handleCanvasClick}
              className="block w-full cursor-crosshair"
            />
            {spectrumMode === 'train_5y' && hovered5YStock && (
              <div
                className="pointer-events-none absolute z-10 bg-[#090D16]/95 border border-slate-700 rounded-md px-3 py-2 text-xs shadow-lg"
                style={{
                  left: Math.min(canvasWidth - 205, Math.max(10, hovered5YStock.x + 12)),
                  top: Math.max(10, hovered5YStock.y - 72),
                }}
              >
                <div className="flex items-center justify-between gap-3 font-medium text-slate-100">
                  <span>
                    {hovered5YStock.stock.code} {hovered5YStock.stock.name}
                  </span>
                  <span className="text-[11px] text-sky-400">{hovered5YStock.stock.modelName}</span>
                </div>
                <div className="flex items-center gap-3 mt-1 font-mono-tabular text-[11px]">
                  <span className="text-slate-300">波動 {hovered5YStock.stock.trainAnnualVolPct.toFixed(1)}%</span>
                  <span className="text-slate-300">動能 {hovered5YStock.stock.trainMom60dPct >= 0 ? '+' : ''}{hovered5YStock.stock.trainMom60dPct.toFixed(1)}%</span>
                </div>
                <div className="text-[11px] font-mono-tabular mt-1 text-slate-400">
                  {hovered5YStock.stock.pendingRetrain
                    ? 'RL 樣本外超額效益 Δ：待重訓同步'
                    : `測試超額 Δ ${hovered5YStock.stock.outperformanceTestPct >= 0 ? '+' : ''}${hovered5YStock.stock.outperformanceTestPct.toFixed(1)}% (vs. 未分群之對照模型)`}
                </div>
              </div>
            )}
            {spectrumMode === 'snapshot_1d' && hoveredSnapshotStock && (
              <div
                className="pointer-events-none absolute z-10 bg-[#090D16]/95 border border-slate-700 rounded-md px-3 py-2 text-xs shadow-lg"
                style={{
                  left: Math.min(canvasWidth - 185, Math.max(10, hoveredSnapshotStock.x + 12)),
                  top: Math.max(10, hoveredSnapshotStock.y - 68),
                }}
              >
                <div className="flex items-center justify-between gap-4 font-medium text-slate-100">
                  <span>
                    {hoveredSnapshotStock.stock.code} {hoveredSnapshotStock.stock.name}
                  </span>
                  <span className="text-[11px] text-slate-400">{hoveredSnapshotStock.stock.market}</span>
                </div>
                <div className="flex items-center gap-3 mt-1 font-mono-tabular">
                  <span className="text-slate-200">{hoveredSnapshotStock.stock.price.toFixed(2)}</span>
                  <span
                    className={
                      hoveredSnapshotStock.stock.changePct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                    }
                  >
                    {hoveredSnapshotStock.stock.changePct >= 0 ? '+' : ''}
                    {hoveredSnapshotStock.stock.changePct.toFixed(2)}%
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 mt-1">
                  {CLUSTER_PROFILES[hoveredSnapshotStock.stock.clusterId]?.shortLabel} · 波動{' '}
                  {hoveredSnapshotStock.stock.annualVolPct}%
                </div>
              </div>
            )}
          </div>

          <div className="mt-3 pt-3 border-t border-slate-800/80 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-300">
            {clusterButtons.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onSelectClusterId(selectedClusterId === c.id ? 'all' : c.id)}
                className="inline-flex items-center gap-1.5 hover:text-white cursor-pointer"
              >
                <span
                  className="w-2.5 h-2.5 rounded-xs shrink-0"
                  style={{ backgroundColor: c.color }}
                />
                <span>
                  {c.shortLabel} {c.fullName.replace(/^(?:聚落|群組) \d+（|）$/g, '').slice(0, 8)}
                </span>
              </button>
            ))}
          </div>
        </section>

        {/* Right Inspector: Adapts between 5Y Real Trajectory Inspector and 1D Snapshot Forecast */}
        <section className="xl:col-span-5 border border-slate-800/90 bg-[#111827] rounded-lg p-5 flex flex-col justify-between space-y-4">
          {spectrumMode === 'train_5y' ? (
            selected5YStock && active5YCluster ? (
              <>
                <div className="flex items-start justify-between gap-4 pb-3 border-b border-slate-800/80">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                      <span>{selected5YStock.market}</span>
                      <span aria-hidden="true">·</span>
                      <span>{selected5YStock.sector}</span>
                      <span aria-hidden="true">·</span>
                      <span style={{ color: active5YCluster.color }}>
                        {active5YCluster.modelName} ({active5YCluster.label})
                      </span>
                    </div>
                    <h3 className="text-lg font-semibold text-slate-50 mt-0.5">
                      {selected5YStock.code} {selected5YStock.name}
                    </h3>
                  </div>
                  <div className="text-right font-mono-tabular">
                    <div className="text-xs text-slate-400">測試集超額 vs. 未分群對照</div>
                    {selected5YStock.pendingRetrain ? (
                      <div className="text-sm font-medium text-amber-400 mt-0.5">
                        待重訓同步
                      </div>
                    ) : (
                      <div
                        className={`text-lg font-semibold ${
                          selected5YStock.outperformanceTestPct >= 0 ? 'text-sky-400' : 'text-amber-400'
                        }`}
                      >
                        {selected5YStock.outperformanceTestPct >= 0 ? '+' : ''}
                        {selected5YStock.outperformanceTestPct.toFixed(2)}%
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 pb-1">
                  <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                    <button
                      type="button"
                      onClick={() => setInspectorMode('forecast')}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                        inspectorMode === 'forecast'
                          ? 'bg-sky-500 text-slate-950'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      五年路徑與三區間績效
                    </button>
                    <button
                      type="button"
                      onClick={() => setInspectorMode('raw_processed')}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                        inspectorMode === 'raw_processed'
                          ? 'bg-sky-500 text-slate-950'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Raw / Processed 特徵
                    </button>
                  </div>
                  <span className="text-[11px] text-slate-400 font-mono-tabular">
                    架構：{activeArchMeta.shortName}
                  </span>
                </div>

                {inspectorMode === 'raw_processed' ? (
                  <div className="space-y-3">
                    <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
                      <div className="text-[11px] font-medium text-amber-400 mb-2">
                        最新日線 Raw OHLCV（Yahoo Finance 未調整序列末端）
                      </div>
                      {series5YSvg ? (
                        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px] font-mono-tabular">
                          <div className="flex justify-between">
                            <span className="text-slate-500">date</span>
                            <span className="text-slate-200">{series5YSvg.latestRaw.date}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">close</span>
                            <span className="text-slate-200">{series5YSvg.latestRaw.close.toFixed(2)}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">open / high</span>
                            <span className="text-slate-200">{series5YSvg.latestRaw.open.toFixed(1)} / {series5YSvg.latestRaw.high.toFixed(1)}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">volume</span>
                            <span className="text-slate-200">{series5YSvg.latestRaw.volume.toLocaleString()}</span>
                          </div>
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400">載入中...</div>
                      )}
                    </div>

                    <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
                      <div className="text-[11px] font-medium text-sky-400 mb-2">
                        訓練集分群特徵與最新因果向量（Processed Data）
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px] font-mono-tabular">
                        <div className="flex justify-between">
                          <span className="text-slate-500">trainVol / DD</span>
                          <span className="text-slate-200">{selected5YStock.trainAnnualVolPct.toFixed(1)}% / {selected5YStock.trainMaxDrawdownPct.toFixed(1)}%</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">pca (X, Y)</span>
                          <span className="text-sky-400">({selected5YStock.pcaX.toFixed(2)}, {selected5YStock.pcaY.toFixed(2)})</span>
                        </div>
                        {series5YSvg && (
                          <>
                            <div className="flex justify-between">
                              <span className="text-slate-500">ret1d / ret20d</span>
                              <span className="text-slate-200">{series5YSvg.latestRow.ret1dPct.toFixed(2)}% / {series5YSvg.latestRow.ret20dPct.toFixed(1)}%</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-slate-500">RSI14 / VolRatio</span>
                              <span className="text-slate-200">{series5YSvg.latestRow.rsi14.toFixed(1)} / {series5YSvg.latestRow.volumeRatio.toFixed(2)}x</span>
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-300 font-medium inline-flex items-center gap-1.5">
                          <Crosshair className="w-3.5 h-3.5 text-sky-400" />
                          五年真實收盤路徑（訓練 / 測試 / 保留區間標示）
                        </span>
                      </div>

                      {seriesLoading ? (
                        <div className="h-[205px] rounded-md bg-[#0D131F] border border-slate-800 flex items-center justify-center text-xs text-slate-400 gap-2">
                          <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
                          載入五年期日線軌跡中...
                        </div>
                      ) : seriesError ? (
                        <div className="h-[205px] rounded-md bg-[#0D131F] border border-rose-900/50 flex items-center justify-center text-xs text-rose-400 px-4 text-center">
                          {seriesError}
                        </div>
                      ) : series5YSvg ? (
                        <div className="bg-[#0D131F] border border-slate-800 rounded-md p-2">
                          <svg viewBox={`0 0 ${series5YSvg.W} ${series5YSvg.H}`} className="w-full h-[196px]">
                            {series5YSvg.yTicks.map((t, i) => (
                              <g key={i}>
                                <line
                                  x1={series5YSvg.pad.l}
                                  y1={t.y}
                                  x2={series5YSvg.W - series5YSvg.pad.r}
                                  y2={t.y}
                                  stroke="rgba(148,163,184,0.1)"
                                />
                                <text
                                  x={series5YSvg.pad.l - 6}
                                  y={t.y + 3}
                                  textAnchor="end"
                                  fill="#64748B"
                                  fontSize="9"
                                  fontFamily="JetBrains Mono, monospace"
                                >
                                  {t.val.toFixed(1)}
                                </text>
                              </g>
                            ))}
                            {series5YSvg.testSplitX !== null && (
                              <line
                                x1={series5YSvg.testSplitX}
                                y1={series5YSvg.pad.t}
                                x2={series5YSvg.testSplitX}
                                y2={series5YSvg.H - series5YSvg.pad.b}
                                stroke="rgba(245, 158, 11, 0.45)"
                                strokeDasharray="3 3"
                              />
                            )}
                            {series5YSvg.reserveSplitX !== null && (
                              <line
                                x1={series5YSvg.reserveSplitX}
                                y1={series5YSvg.pad.t}
                                x2={series5YSvg.reserveSplitX}
                                y2={series5YSvg.H - series5YSvg.pad.b}
                                stroke="rgba(167, 139, 250, 0.45)"
                                strokeDasharray="3 3"
                              />
                            )}
                            <path d={series5YSvg.trainPath} fill="none" stroke="#38BDF8" strokeWidth="1.9" />
                            <path d={series5YSvg.testPath} fill="none" stroke="#F59E0B" strokeWidth="2.1" />
                            <path d={series5YSvg.reservePath} fill="none" stroke="#A78BFA" strokeWidth="2.2" />

                            <text
                              x={series5YSvg.pad.l}
                              y={series5YSvg.H - 7}
                              fill="#64748B"
                              fontSize="9"
                              fontFamily="JetBrains Mono, monospace"
                            >
                              {series5YSvg.startDate}
                            </text>
                            <text
                              x={series5YSvg.W - series5YSvg.pad.r}
                              y={series5YSvg.H - 7}
                              textAnchor="end"
                              fill="#A78BFA"
                              fontSize="9"
                              fontFamily="JetBrains Mono, monospace"
                            >
                              {series5YSvg.endDate}
                            </text>
                          </svg>
                          <div className="flex flex-wrap items-center justify-end gap-4 px-2 pb-1 text-[11px] text-slate-400">
                            <span className="inline-flex items-center gap-1.5 text-sky-400">
                              <span className="w-3 h-0.5 bg-sky-400 inline-block" /> 訓練集
                            </span>
                            <span className="inline-flex items-center gap-1.5 text-amber-400">
                              <span className="w-3 h-0.5 bg-amber-400 inline-block" /> 測試集
                            </span>
                            <span className="inline-flex items-center gap-1.5 text-violet-400">
                              <span className="w-3 h-0.5 bg-violet-400 inline-block" /> 近期保留集
                            </span>
                          </div>
                        </div>
                      ) : null}
                    </div>

                    <div className="grid grid-cols-2 gap-3 text-xs font-mono-tabular">
                      <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-1">
                        <div className="text-[11px] text-slate-400 font-sans">測試集策略報酬 ({selected5YStock.modelName} vs. 未分群對照)</div>
                        {selected5YStock.pendingRetrain ? (
                          <div className="text-[11px] text-amber-400 py-1">待新分群強化學習重訓後計算</div>
                        ) : (
                          <>
                            <div className="flex items-baseline justify-between">
                              <span className="text-sky-400 font-semibold">
                                {selected5YStock.testClusterReturnPct >= 0 ? '+' : ''}
                                {selected5YStock.testClusterReturnPct.toFixed(1)}%
                              </span>
                              <span className="text-amber-400 text-[11px]">
                                未分群對照 {selected5YStock.testGammaReturnPct >= 0 ? '+' : ''}
                                {selected5YStock.testGammaReturnPct.toFixed(1)}%
                              </span>
                            </div>
                            <div className="text-[11px] text-slate-400">
                              方向準確率 {selected5YStock.testClusterDirAcc.toFixed(1)}% vs {selected5YStock.testGammaDirAcc.toFixed(1)}%
                            </div>
                          </>
                        )}
                      </div>

                      <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3 space-y-1">
                        <div className="text-[11px] text-slate-400 font-sans">近期保留集報酬 ({selected5YStock.modelName} vs. 未分群對照)</div>
                        {selected5YStock.pendingRetrain ? (
                          <div className="text-[11px] text-amber-400 py-1">
                            訓練波動 {selected5YStock.trainAnnualVolPct.toFixed(1)}% · 回撤 {selected5YStock.trainMaxDrawdownPct.toFixed(1)}%
                          </div>
                        ) : (
                          <>
                            <div className="flex items-baseline justify-between">
                              <span className="text-violet-400 font-semibold">
                                {selected5YStock.reserveClusterReturnPct >= 0 ? '+' : ''}
                                {selected5YStock.reserveClusterReturnPct.toFixed(1)}%
                              </span>
                              <span className="text-amber-400 text-[11px]">
                                未分群對照 {selected5YStock.reserveGammaReturnPct >= 0 ? '+' : ''}
                                {selected5YStock.reserveGammaReturnPct.toFixed(1)}%
                              </span>
                            </div>
                            <div className="text-[11px] text-slate-400">
                              訓練波動 {selected5YStock.trainAnnualVolPct.toFixed(1)}% · 回撤 {selected5YStock.trainMaxDrawdownPct.toFixed(1)}%
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  </>
                )}
              </>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                請點選左側訓練集光譜上的任一企業
              </div>
            )
          ) : selectedSnapshotStock ? (
            <>
              <div className="flex items-start justify-between gap-4 pb-3 border-b border-slate-800/80">
                <div>
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <span>{selectedSnapshotStock.market}</span>
                    <span aria-hidden="true">·</span>
                    <span>{selectedSnapshotStock.sector}</span>
                    <span aria-hidden="true">·</span>
                    <span style={{ color: activeSnapshotProfile.color }}>
                      {activeSnapshotProfile.shortLabel}
                    </span>
                  </div>
                  <h3 className="text-lg font-semibold text-slate-50 mt-0.5">
                    {selectedSnapshotStock.code} {selectedSnapshotStock.name}
                  </h3>
                </div>
                <div className="text-right font-mono-tabular">
                  <div className="text-xl font-semibold text-slate-50">
                    {selectedSnapshotStock.price.toFixed(2)}
                  </div>
                  <div
                    className={`text-xs font-medium inline-flex items-center ${
                      selectedSnapshotStock.changePct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                    }`}
                  >
                    {selectedSnapshotStock.changePct >= 0 ? (
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    ) : (
                      <ArrowDownRight className="w-3.5 h-3.5" />
                    )}
                    {selectedSnapshotStock.changePct >= 0 ? '+' : ''}
                    {selectedSnapshotStock.change.toFixed(2)} ({selectedSnapshotStock.changePct >= 0 ? '+' : ''}
                    {selectedSnapshotStock.changePct.toFixed(2)}%)
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 pb-1">
                <div className="flex items-center gap-1 p-1 bg-[#090D16] border border-slate-800 rounded-md">
                  <button
                    type="button"
                    onClick={() => setInspectorMode('forecast')}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                      inspectorMode === 'forecast'
                        ? 'bg-sky-500 text-slate-950'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    走勢與 RL 預測
                  </button>
                  <button
                    type="button"
                    onClick={() => setInspectorMode('raw_processed')}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                      inspectorMode === 'raw_processed'
                        ? 'bg-sky-500 text-slate-950'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Raw / Processed 數據
                  </button>
                </div>

                {inspectorMode === 'forecast' && (
                  <span className="text-[11px] text-slate-400">
                    {historyData?.historySource === 'live_yahoo_tw'
                      ? '歷史日線：即時市場序列'
                      : '歷史日線：群組波動校準'}
                  </span>
                )}
              </div>

              {inspectorMode === 'raw_processed' ? (
                <div className="space-y-3">
                  <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
                    <div className="text-[11px] font-medium text-amber-400 mb-2">
                      Raw Data（{selectedSnapshotStock.rawPayload?.sourceEndpoint ?? 'TWSE / TPEx'} 原始交換欄位）
                    </div>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px] font-mono-tabular">
                      <div className="flex justify-between">
                        <span className="text-slate-500">rawDate</span>
                        <span className="text-slate-200">&quot;{selectedSnapshotStock.rawPayload?.rawDate ?? '--'}&quot;</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">rawCode</span>
                        <span className="text-slate-200">&quot;{selectedSnapshotStock.rawPayload?.rawCode ?? selectedSnapshotStock.code}&quot;</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">rawClose</span>
                        <span className="text-slate-200">&quot;{selectedSnapshotStock.rawPayload?.rawClose ?? '--'}&quot;</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">rawChange</span>
                        <span className="text-slate-200">&quot;{selectedSnapshotStock.rawPayload?.rawChange ?? '--'}&quot;</span>
                      </div>
                    </div>
                  </div>

                  <div className="bg-[#0D131F] border border-slate-800 rounded-md p-3">
                    <div className="text-[11px] font-medium text-sky-400 mb-2">
                      Processed Data（特徵工程與分群指派結果）
                    </div>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px] font-mono-tabular">
                      <div className="flex justify-between">
                        <span className="text-slate-500">tradeDate</span>
                        <span className="text-slate-200">{selectedSnapshotStock.tradeDate}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">clusterId</span>
                        <span className="text-sky-400">{selectedSnapshotStock.clusterId} ({activeSnapshotProfile.shortLabel})</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">annualVolPct</span>
                        <span className="text-slate-200">{selectedSnapshotStock.annualVolPct.toFixed(2)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">momentum60dPct</span>
                        <span className="text-slate-200">{selectedSnapshotStock.momentum60dPct.toFixed(2)}%</span>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <>
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-300 font-medium inline-flex items-center gap-1.5">
                        <Crosshair className="w-3.5 h-3.5 text-sky-400" />
                        近60日實盤與未來 5 日 RL 預測軌跡
                      </span>
                    </div>

                    {historyLoading ? (
                      <div className="h-[210px] rounded-md bg-[#0D131F] border border-slate-800 flex items-center justify-center text-xs text-slate-400 gap-2">
                        <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
                        載入歷史線圖並執行推論中...
                      </div>
                    ) : historyError ? (
                      <div className="h-[210px] rounded-md bg-[#0D131F] border border-rose-900/50 flex items-center justify-center text-xs text-rose-400 px-4 text-center">
                        {historyError}
                      </div>
                    ) : stockChartSvg ? (
                      <div className="bg-[#0D131F] border border-slate-800 rounded-md p-2">
                        <svg viewBox={`0 0 ${stockChartSvg.W} ${stockChartSvg.H}`} className="w-full h-[200px]">
                          {stockChartSvg.yTicks.map((t, i) => (
                            <g key={i}>
                              <line
                                x1={stockChartSvg.pad.l}
                                y1={t.y}
                                x2={stockChartSvg.W - stockChartSvg.pad.r}
                                y2={t.y}
                                stroke="rgba(148,163,184,0.1)"
                              />
                              <text
                                x={stockChartSvg.pad.l - 6}
                                y={t.y + 3}
                                textAnchor="end"
                                fill="#64748B"
                                fontSize="9"
                                fontFamily="JetBrains Mono, monospace"
                              >
                                {t.val.toFixed(1)}
                              </text>
                            </g>
                          ))}
                          <line
                            x1={stockChartSvg.splitX}
                            y1={stockChartSvg.pad.t}
                            x2={stockChartSvg.splitX}
                            y2={stockChartSvg.H - stockChartSvg.pad.b}
                            stroke="rgba(148,163,184,0.35)"
                            strokeDasharray="3 3"
                          />
                          <polygon points={stockChartSvg.bandPolygon} fill="rgba(56, 189, 248, 0.16)" />
                          <path d={stockChartSvg.histPath} fill="none" stroke="#94A3B8" strokeWidth="1.75" />
                          <path d={stockChartSvg.globalPath} fill="none" stroke="#F59E0B" strokeWidth="1.75" strokeDasharray="4 3" />
                          <path d={stockChartSvg.clusterPath} fill="none" stroke="#38BDF8" strokeWidth="2.25" />
                        </svg>
                        <div className="flex items-center justify-end gap-4 px-2 pb-1 text-[11px] text-slate-400">
                          <span className="inline-flex items-center gap-1.5">
                            <span className="w-3 h-0.5 bg-slate-400 inline-block" /> 實盤收盤
                          </span>
                          <span className="inline-flex items-center gap-1.5 text-sky-400">
                            <span className="w-3 h-0.5 bg-sky-400 inline-block" /> 分群獨立訓練模型
                          </span>
                          <span className="inline-flex items-center gap-1.5 text-amber-400">
                            <span className="w-3 h-0.5 bg-amber-400 inline-block" /> 未分群之對照模型
                          </span>
                        </div>
                      </div>
                    ) : null}
                  </div>

                  {historyData && (
                    <div className="overflow-x-auto border border-slate-800 rounded-md">
                      <table className="w-full text-[11px] font-mono-tabular">
                        <thead>
                          <tr className="bg-[#0D131F] text-slate-400 border-b border-slate-800">
                            <th className="py-1.5 px-2.5 text-left">期別</th>
                            <th className="py-1.5 px-2 text-right">分群模型目標價</th>
                            <th className="py-1.5 px-2 text-right">未分群對照</th>
                            <th className="py-1.5 px-2.5 text-right">策略訊號</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/70">
                          {historyData.forecast.map((f) => (
                            <tr key={f.step} className="hover:bg-[#161F30]/60">
                              <td className="py-1.5 px-2.5 text-slate-300">{f.label}</td>
                              <td className="py-1.5 px-2 text-right font-semibold text-sky-400">
                                {f.clusterRLPrice.toFixed(2)}
                              </td>
                              <td className="py-1.5 px-2 text-right text-amber-400/90">
                                {f.globalRLPrice.toFixed(2)}
                              </td>
                              <td className="py-1.5 px-2.5 text-right text-slate-200">
                                {f.actionSignal} ({f.confidencePct}%)
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}
            </>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-400">
              請從左側散佈圖選擇任一台股個股
            </div>
          )}
        </section>
      </div>

      {/* Bottom Constituent Table aligned with active mode */}
      <section className="border border-slate-800/90 bg-[#111827] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800/80 flex items-center justify-between gap-4">
          <h3 className="text-sm font-semibold text-slate-100">
            {spectrumMode === 'train_5y'
              ? '五年期訓練集分群個股明細（顯示全部合格訓練樣本）'
              : '全市場當日快照分群明細（顯示前 60 筆依成交量排序）'}
          </h3>
          <span className="text-xs text-slate-400 font-mono-tabular">
            共 {spectrumMode === 'train_5y' ? filtered5YStocks.length : filteredSnapshotStocks.length.toLocaleString()} 檔符合條件
          </span>
        </div>
        <div className="overflow-x-auto max-h-[360px]">
          {spectrumMode === 'train_5y' ? (
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#0D131F] z-10 border-b border-slate-800">
                <tr className="text-[11px] font-medium text-slate-400">
                  <th className="py-2.5 px-4 whitespace-nowrap">代號 / 名稱</th>
                  <th className="py-2.5 px-3 whitespace-nowrap">市場與產業</th>
                  <th className="py-2.5 px-3 whitespace-nowrap">對應模型</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">訓練集波動</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">訓練集 60D 動能</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">測試集報酬 (vs. 未分群對照)</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">保留集報酬 (vs. 未分群對照)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs">
                {filtered5YStocks.map((stock) => {
                  const cluster = active5YClusters[stock.clusterId];
                  const isSelected = selected5YStock?.code === stock.code;
                  return (
                    <tr
                      key={stock.code}
                      onClick={() => setSelected5YStock(stock)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-sky-500/10' : 'hover:bg-[#161F30]/80'
                      }`}
                    >
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <span className="font-mono-tabular font-semibold text-slate-100 mr-2">
                          {stock.code}
                        </span>
                        <span className="text-slate-200">{stock.name}</span>
                      </td>
                      <td className="py-2.5 px-3 text-slate-400 whitespace-nowrap">
                        {stock.market} · {stock.sector}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5 text-slate-200">
                          <span
                            className="w-2 h-2 rounded-xs shrink-0"
                            style={{ backgroundColor: cluster?.color ?? '#94A3B8' }}
                          />
                          {stock.modelName}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                        {stock.trainAnnualVolPct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                        {stock.trainMom60dPct >= 0 ? '+' : ''}
                        {stock.trainMom60dPct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular whitespace-nowrap">
                        {stock.pendingRetrain ? (
                          <span className="text-slate-500">待重訓同步</span>
                        ) : (
                          <>
                            <span className="text-sky-400 font-semibold">
                              {stock.testClusterReturnPct >= 0 ? '+' : ''}
                              {stock.testClusterReturnPct.toFixed(1)}%
                            </span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400/90">
                              {stock.testGammaReturnPct >= 0 ? '+' : ''}
                              {stock.testGammaReturnPct.toFixed(1)}%
                            </span>
                          </>
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-tabular whitespace-nowrap">
                        {stock.pendingRetrain ? (
                          <span className="text-slate-500">待重訓同步</span>
                        ) : (
                          <>
                            <span className="text-violet-400 font-semibold">
                              {stock.reserveClusterReturnPct >= 0 ? '+' : ''}
                              {stock.reserveClusterReturnPct.toFixed(1)}%
                            </span>
                            <span className="text-slate-500 mx-1">/</span>
                            <span className="text-amber-400/90">
                              {stock.reserveGammaReturnPct >= 0 ? '+' : ''}
                              {stock.reserveGammaReturnPct.toFixed(1)}%
                            </span>
                          </>
                        )}
                      </td>
                    </tr>
                  );
                })}
                {filtered5YStocks.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      找不到符合條件的五年期訓練樣本，請清除搜尋條件或調整篩選。
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#0D131F] z-10 border-b border-slate-800">
                <tr className="text-[11px] font-medium text-slate-400">
                  <th className="py-2.5 px-4 whitespace-nowrap">代號 / 名稱</th>
                  <th className="py-2.5 px-3 whitespace-nowrap">市場與產業</th>
                  <th className="py-2.5 px-3 whitespace-nowrap">歸屬群組</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">收盤/成交價</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">漲跌幅</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">年化波動</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">Beta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 text-xs">
                {filteredSnapshotStocks.slice(0, 60).map((stock) => {
                  const cluster = CLUSTER_PROFILES[stock.clusterId];
                  const isSelected = selectedSnapshotStock?.code === stock.code;
                  const isPos = stock.changePct >= 0;
                  return (
                    <tr
                      key={`${stock.market}-${stock.code}`}
                      onClick={() => setSelectedSnapshotStock(stock)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-sky-500/10' : 'hover:bg-[#161F30]/80'
                      }`}
                    >
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <span className="font-mono-tabular font-semibold text-slate-100 mr-2">
                          {stock.code}
                        </span>
                        <span className="text-slate-200">{stock.name}</span>
                      </td>
                      <td className="py-2.5 px-3 text-slate-400 whitespace-nowrap">
                        {stock.market} · {stock.sector}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5 text-slate-200">
                          <span
                            className="w-2 h-2 rounded-xs shrink-0"
                            style={{ backgroundColor: cluster?.color ?? '#94A3B8' }}
                          />
                          {cluster?.shortLabel}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-100 whitespace-nowrap">
                        {stock.price.toFixed(2)}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono-tabular whitespace-nowrap ${
                          isPos ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {isPos ? '+' : ''}
                        {stock.changePct.toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                        {stock.annualVolPct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-tabular text-slate-400 whitespace-nowrap">
                        {stock.beta.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
};
