import type {
  CrossFactorMatrixResult,
  DataSyncStatus,
  MarketUniverseResponse,
  NLPSummaryResponse,
  RealExperimentResult,
  StockDecisionTraceResponse,
  StockTimeSeriesDetail,
} from '../shared/quantModel';

export interface ExportedReportSnapshot {
  schemaVersion: 1;
  exportedAt: string;
  tradeDate: string;
  universe: MarketUniverseResponse;
  syncStatus: DataSyncStatus;
  experiment: RealExperimentResult;
  crossMatrix: CrossFactorMatrixResult | null;
  nlpSummaries: Record<string, NLPSummaryResponse>;
  availableSeriesCodes: string[];
  availableTraceCodes: string[];
  availableTrainingCodes?: string[];
}

export interface ExportedStockTraceBundle {
  TEST: StockDecisionTraceResponse;
  RESERVE: StockDecisionTraceResponse;
}

export type ExportedStockSeries = StockTimeSeriesDetail;
