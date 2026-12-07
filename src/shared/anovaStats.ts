/**
 * Pure statistical inference engine for TW-ClusterRL:
 * - Exact Regularized Incomplete Beta I_x(a, b) via Lanczos log-gamma & Lentz continued fraction
 * - Exact F-distribution upper-tail p-value and Student's t two-tailed p-value
 * - Exact Effect-Coded Normal Equations Type-III Factorial ANOVA (2-way & 3-way unbalanced)
 * - Per-cluster paired H1 (Cluster - Gamma) t-tests with Holm-Bonferroni family-wise correction
 */

export type AnovaMetricKey = 'sharpe' | 'returnPct' | 'dirAcc' | 'rmsePct';

export type AlphaThreshold = 0.01 | 0.05 | 0.1;

export interface AlphaSignificanceFlags {
  at001: boolean; // p < 0.01 (***)
  at005: boolean; // p < 0.05 (**)
  at010: boolean; // p < 0.10 (*)
  starLabel: '***' | '**' | '*' | 'ns';
}

export interface AnovaEffectRow {
  termId:
    | 'factorB'
    | 'factorC'
    | 'cluster'
    | 'bxC'
    | 'bxCluster'
    | 'cxCluster'
    | 'bxCxCluster'
    | 'error'
    | 'total';
  label: string;
  factorTag: string;
  sumSquares: number;
  df: number;
  meanSquare: number;
  fValue: number | null;
  pValue: number | null;
  partialEtaSq: number | null;
  sig: AlphaSignificanceFlags | null;
}

export interface ClusterPairedH1TestRow {
  clusterId: number;
  modelName: string;
  clusterLabel: string;
  color: string;
  n: number;
  clusterMean: number;
  gammaMean: number;
  meanDiff: number; // Cluster - Gamma (note: for RMSE negative means Cluster reduced error)
  stdError: number;
  tValue: number;
  df: number;
  pValue: number;
  pAdjustedHolm: number;
  cohensDz: number;
  sigRaw: AlphaSignificanceFlags;
  sigHolm: AlphaSignificanceFlags;
}

export interface AnovaMetricTable {
  metric: AnovaMetricKey;
  metricLabel: string;
  unitLabel: string;
  higherIsBetter: boolean;
  designType: 'two_way_stock' | 'three_way_stock';
  totalObservations: number;
  uniqueStocks: number;
  activeClusterCount: number;
  archCount: number;
  overallPairedDiff: number;
  overallPairedSE: number;
  overallPairedT: number;
  overallPairedP: number;
  overallCohensDz: number;
  overallPairedSig: AlphaSignificanceFlags;
  rows: AnovaEffectRow[];
  clusterPairedTests: ClusterPairedH1TestRow[];
}

export interface MultiMetricAnovaReport {
  generatedAt: string;
  alphaLevels: [0.01, 0.05, 0.1];
  metrics: Record<AnovaMetricKey, AnovaMetricTable>;
}

export const ANOVA_METRIC_META: Record<
  AnovaMetricKey,
  { label: string; unit: string; higherIsBetter: boolean }
> = {
  sharpe: { label: '測試集個股夏普比率', unit: '', higherIsBetter: true },
  returnPct: { label: '測試集個股累積報酬', unit: '%', higherIsBetter: true },
  dirAcc: { label: '測試集方向準確率', unit: '%', higherIsBetter: true },
  rmsePct: { label: '測試集報酬預測 RMSE', unit: '%', higherIsBetter: false },
};

// ============================================================================
// 1. Exact Mathematical Special Functions (Log-Gamma, Beta CDF, F-CDF, t-CDF)
// ============================================================================

const LANCZOS_COEFFS = [
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

export function logGamma(z: number): number {
  if (z < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm1 = z - 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < LANCZOS_COEFFS.length; i++) {
    x += LANCZOS_COEFFS[i] / (zm1 + i + 1);
  }
  const t = zm1 + LANCZOS_COEFFS.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a: number, b: number, x: number): number {
  const MAXIT = 200;
  const EPS = 3e-14;
  const FPMIN = 1e-300;

  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

/**
 * Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1, a > 0, b > 0.
 */
export function regularizedIncompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return Math.min(1, Math.max(0, (bt * betacf(a, b, x)) / a));
  }
  return Math.min(1, Math.max(0, 1 - (bt * betacf(b, a, 1 - x)) / b));
}

/**
 * Exact upper-tail p-value P(F_{df1, df2} >= fValue).
 */
export function fTestPValue(fValue: number, df1: number, df2: number): number {
  if (!Number.isFinite(fValue) || df1 <= 0 || df2 <= 0) return 1;
  if (fValue <= 0) return 1;
  const x = df2 / (df2 + df1 * fValue);
  return regularizedIncompleteBeta(x, df2 / 2, df1 / 2);
}

/**
 * Exact two-tailed Student's t p-value P(|T_df| >= |tValue|).
 */
export function tTestTwoTailedPValue(tValue: number, df: number): number {
  if (!Number.isFinite(tValue) || df <= 0) return 1;
  if (tValue === 0) return 1;
  const x = df / (df + tValue * tValue);
  return regularizedIncompleteBeta(x, df / 2, 0.5);
}

export function classifySignificance(pValue: number): AlphaSignificanceFlags {
  const p = Number.isFinite(pValue) ? Math.min(1, Math.max(0, pValue)) : 1;
  const at001 = p < 0.01;
  const at005 = p < 0.05;
  const at010 = p < 0.1;
  const starLabel: AlphaSignificanceFlags['starLabel'] = at001
    ? '***'
    : at005
      ? '**'
      : at010
        ? '*'
        : 'ns';
  return { at001, at005, at010, starLabel };
}

export function formatPValue(p: number | null): string {
  if (p === null || !Number.isFinite(p)) return '--';
  if (p < 0.0001) return '< 0.0001';
  return p.toFixed(4);
}

// ============================================================================
// 2. Linear Algebra Helpers for Type-III Sum of Squares
// ============================================================================

function effectCode(levelIdx: number, numLevels: number): number[] {
  if (numLevels <= 1) return [];
  const vec = new Array<number>(numLevels - 1).fill(0);
  if (levelIdx < numLevels - 1) {
    vec[levelIdx] = 1;
  } else {
    for (let j = 0; j < numLevels - 1; j++) vec[j] = -1;
  }
  return vec;
}

function kronecker(a: number[], b: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      out.push(a[i] * b[j]);
    }
  }
  return out;
}

/**
 * Invert symmetric positive-definite matrix using Gauss-Jordan with partial pivoting.
 */
function invertMatrix(mat: number[][]): number[][] | null {
  const n = mat.length;
  if (n === 0) return [];
  const aug: number[][] = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(2 * n).fill(0);
    for (let j = 0; j < n; j++) row[j] = mat[i][j];
    row[n + i] = 1;
    return row;
  });

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(aug[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const piv = aug[col][col];
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= piv;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j++) {
        aug[r][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

function quadraticTypeIII(betaSub: number[], covSub: number[][]): number {
  const invCov = invertMatrix(covSub);
  if (!invCov) return 0;
  let ss = 0;
  for (let i = 0; i < betaSub.length; i++) {
    let inner = 0;
    for (let j = 0; j < betaSub.length; j++) {
      inner += invCov[i][j] * betaSub[j];
    }
    ss += betaSub[i] * inner;
  }
  return Math.max(0, ss);
}

// ============================================================================
// 3. Observation Input & Core Factorial ANOVA Builder
// ============================================================================

export interface StockAnovaObs {
  code: string;
  clusterId: number;
  archIdx: number; // 0..3 for 3-way, 0 for 2-way
  clusterVal: number;
  gammaVal: number;
}

export interface ClusterMetaForAnova {
  clusterId: number;
  modelName: string;
  clusterLabel: string;
  color: string;
}

interface CellStats {
  n: number;
  sum: number;
  sumSq: number;
}

export function computeAnovaMetricTable(params: {
  metric: AnovaMetricKey;
  observations: StockAnovaObs[];
  clustersMeta: ClusterMetaForAnova[];
  archCount: number;
}): AnovaMetricTable {
  const { metric, observations, clustersMeta, archCount } = params;
  const meta = ANOVA_METRIC_META[metric];
  const isThreeWay = archCount > 1;

  // Determine active clusters that actually have >= 2 stocks so within-cell df > 0
  const stockCodesByCluster = new Map<number, Set<string>>();
  for (const o of observations) {
    if (!Number.isFinite(o.clusterVal) || !Number.isFinite(o.gammaVal)) continue;
    let set = stockCodesByCluster.get(o.clusterId);
    if (!set) {
      set = new Set<string>();
      stockCodesByCluster.set(o.clusterId, set);
    }
    set.add(o.code);
  }

  const activeClusterIds = clustersMeta
    .map((c) => c.clusterId)
    .filter((cid) => (stockCodesByCluster.get(cid)?.size ?? 0) >= 2);

  const clusterIdxMap = new Map<number, number>();
  activeClusterIds.forEach((cid, idx) => clusterIdxMap.set(cid, idx));

  const J_K = activeClusterIds.length;
  const J_B = 2; // 0 = Clustered, 1 = Gamma
  const J_C = Math.max(1, archCount);

  // Accumulate cell sufficient statistics: (kIdx, bIdx, cIdx) -> { n, sum, sumSq }
  const cellMap = new Map<string, CellStats>();
  const addCellObs = (kIdx: number, bIdx: number, cIdx: number, val: number) => {
    const key = `${kIdx}_${bIdx}_${cIdx}`;
    let st = cellMap.get(key);
    if (!st) {
      st = { n: 0, sum: 0, sumSq: 0 };
      cellMap.set(key, st);
    }
    st.n += 1;
    st.sum += val;
    st.sumSq += val * val;
  };

  // Paired differences averaged per unique stock across architectures (avoid pseudoreplication!)
  const stockPairedMap = new Map<
    string,
    { clusterId: number; cSum: number; gSum: number; count: number }
  >();

  let totalObs = 0;
  let globalSum = 0;
  let globalSumSq = 0;

  for (const o of observations) {
    const kIdx = clusterIdxMap.get(o.clusterId);
    if (kIdx === undefined) continue;
    if (!Number.isFinite(o.clusterVal) || !Number.isFinite(o.gammaVal)) continue;

    addCellObs(kIdx, 0, o.archIdx, o.clusterVal);
    addCellObs(kIdx, 1, o.archIdx, o.gammaVal);

    totalObs += 2;
    globalSum += o.clusterVal + o.gammaVal;
    globalSumSq += o.clusterVal * o.clusterVal + o.gammaVal * o.gammaVal;

    let sp = stockPairedMap.get(o.code);
    if (!sp) {
      sp = { clusterId: o.clusterId, cSum: 0, gSum: 0, count: 0 };
      stockPairedMap.set(o.code, sp);
    }
    sp.cSum += o.clusterVal;
    sp.gSum += o.gammaVal;
    sp.count += 1;
  }

  // Paired H1 statistics overall & per cluster (each unique stock is 1 paired unit)
  const overallDiffs: number[] = [];
  const diffsByCluster = new Map<
    number,
    { cVals: number[]; gVals: number[]; diffs: number[] }
  >();

  for (const sp of stockPairedMap.values()) {
    if (sp.count <= 0) continue;
    const cAvg = sp.cSum / sp.count;
    const gAvg = sp.gSum / sp.count;
    const diff = cAvg - gAvg;
    overallDiffs.push(diff);
    let bucket = diffsByCluster.get(sp.clusterId);
    if (!bucket) {
      bucket = { cVals: [], gVals: [], diffs: [] };
      diffsByCluster.set(sp.clusterId, bucket);
    }
    bucket.cVals.push(cAvg);
    bucket.gVals.push(gAvg);
    bucket.diffs.push(diff);
  }

  const nStocks = overallDiffs.length;
  const overallPairedDiff =
    nStocks > 0 ? overallDiffs.reduce((s, d) => s + d, 0) / nStocks : 0;
  const overallPairedVar =
    nStocks > 1
      ? overallDiffs.reduce((s, d) => s + (d - overallPairedDiff) ** 2, 0) / (nStocks - 1)
      : 0;
  const overallPairedSD = Math.sqrt(Math.max(0, overallPairedVar));
  const overallPairedSE = nStocks > 0 ? overallPairedSD / Math.sqrt(nStocks) : 0;
  const overallPairedT = overallPairedSE > 1e-12 ? overallPairedDiff / overallPairedSE : 0;
  const overallPairedP = nStocks > 1 ? tTestTwoTailedPValue(overallPairedT, nStocks - 1) : 1;
  const overallCohensDz = overallPairedSD > 1e-12 ? overallPairedDiff / overallPairedSD : 0;

  // Per-cluster paired tests + Holm-Bonferroni correction
  const rawClusterTests: Array<Omit<ClusterPairedH1TestRow, 'pAdjustedHolm' | 'sigHolm'>> = [];
  for (const cid of activeClusterIds) {
    const cMeta = clustersMeta.find((c) => c.clusterId === cid);
    const bucket = diffsByCluster.get(cid);
    const n = bucket?.diffs.length ?? 0;
    const cMean = n > 0 ? bucket!.cVals.reduce((s, v) => s + v, 0) / n : 0;
    const gMean = n > 0 ? bucket!.gVals.reduce((s, v) => s + v, 0) / n : 0;
    const mDiff = n > 0 ? bucket!.diffs.reduce((s, v) => s + v, 0) / n : 0;
    const vDiff =
      n > 1 ? bucket!.diffs.reduce((s, v) => s + (v - mDiff) ** 2, 0) / (n - 1) : 0;
    const sd = Math.sqrt(Math.max(0, vDiff));
    const se = n > 0 ? sd / Math.sqrt(n) : 0;
    const tVal = se > 1e-12 ? mDiff / se : 0;
    const df = Math.max(1, n - 1);
    const pVal = n > 1 ? tTestTwoTailedPValue(tVal, df) : 1;
    const dz = sd > 1e-12 ? mDiff / sd : 0;

    rawClusterTests.push({
      clusterId: cid,
      modelName: `群組 ${cid + 1} 模型`,
      clusterLabel: cMeta?.clusterLabel ?? `群組 ${cid + 1}`,
      color: cMeta?.color ?? '#38BDF8',
      n,
      clusterMean: Number(cMean.toFixed(4)),
      gammaMean: Number(gMean.toFixed(4)),
      meanDiff: Number(mDiff.toFixed(4)),
      stdError: Number(se.toFixed(4)),
      tValue: Number(tVal.toFixed(3)),
      df,
      pValue: pVal,
      cohensDz: Number(dz.toFixed(3)),
      sigRaw: classifySignificance(pVal),
    });
  }

  // Holm-Bonferroni step-down adjusted p-values
  const sortedIdx = rawClusterTests
    .map((r, idx) => ({ idx, p: r.pValue }))
    .sort((a, b) => a.p - b.p);
  const holmAdj = new Array<number>(rawClusterTests.length).fill(1);
  let prevMax = 0;
  for (let rank = 0; rank < sortedIdx.length; rank++) {
    const mult = sortedIdx.length - rank;
    const adj = Math.min(1, Math.max(prevMax, sortedIdx[rank].p * mult));
    prevMax = adj;
    holmAdj[sortedIdx[rank].idx] = adj;
  }

  const clusterPairedTests: ClusterPairedH1TestRow[] = rawClusterTests.map((r, idx) => ({
    ...r,
    pAdjustedHolm: holmAdj[idx],
    sigHolm: classifySignificance(holmAdj[idx]),
  }));

  // Guard: need at least 2 clusters or enough observations for factorial ANOVA
  if (J_K === 0 || totalObs <= J_K * J_B * J_C) {
    return {
      metric,
      metricLabel: meta.label,
      unitLabel: meta.unit,
      higherIsBetter: meta.higherIsBetter,
      designType: isThreeWay ? 'three_way_stock' : 'two_way_stock',
      totalObservations: totalObs,
      uniqueStocks: nStocks,
      activeClusterCount: J_K,
      archCount: J_C,
      overallPairedDiff: Number(overallPairedDiff.toFixed(4)),
      overallPairedSE: Number(overallPairedSE.toFixed(4)),
      overallPairedT: Number(overallPairedT.toFixed(3)),
      overallPairedP,
      overallCohensDz: Number(overallCohensDz.toFixed(3)),
      overallPairedSig: classifySignificance(overallPairedP),
      rows: [],
      clusterPairedTests,
    };
  }

  // Build design matrix rows for all populated cells (kIdx, bIdx, cIdx)
  interface TermSlice {
    termId: AnovaEffectRow['termId'];
    label: string;
    factorTag: string;
    start: number;
    width: number;
  }

  const termSlices: TermSlice[] = [];
  let cursor = 1; // index 0 is Intercept

  termSlices.push({
    termId: 'factorB',
    label: '因子 B（有無分群策略：分群獨立訓練模型 vs. 未分群之對照模型）',
    factorTag: '主效應 B',
    start: cursor,
    width: J_B - 1,
  });
  cursor += J_B - 1;

  if (isThreeWay) {
    termSlices.push({
      termId: 'factorC',
      label: '因子 C（強化學習架構）',
      factorTag: '主效應 C',
      start: cursor,
      width: J_C - 1,
    });
    cursor += J_C - 1;
  }

  if (J_K > 1) {
    termSlices.push({
      termId: 'cluster',
      label: '群組分層（群組 1～K）',
      factorTag: '主效應 K',
      start: cursor,
      width: J_K - 1,
    });
    cursor += J_K - 1;
  }

  if (isThreeWay) {
    const wBC = (J_B - 1) * (J_C - 1);
    termSlices.push({
      termId: 'bxC',
      label: '交互作用 B × C（有無分群策略 × 強化學習架構）',
      factorTag: '二階交互',
      start: cursor,
      width: wBC,
    });
    cursor += wBC;
  }

  if (J_K > 1) {
    const wBK = (J_B - 1) * (J_K - 1);
    termSlices.push({
      termId: 'bxCluster',
      label: '交互作用 B × 群組（H₁ 群組異質性）',
      factorTag: '二階交互',
      start: cursor,
      width: wBK,
    });
    cursor += wBK;
  }

  if (isThreeWay && J_K > 1) {
    const wCK = (J_C - 1) * (J_K - 1);
    termSlices.push({
      termId: 'cxCluster',
      label: '交互作用 C × 群組（架構適配差異）',
      factorTag: '二階交互',
      start: cursor,
      width: wCK,
    });
    cursor += wCK;

    const wBCK = (J_B - 1) * (J_C - 1) * (J_K - 1);
    termSlices.push({
      termId: 'bxCxCluster',
      label: '三階交互 B × C × 群組（完整三因子）',
      factorTag: '三階交互',
      start: cursor,
      width: wBCK,
    });
    cursor += wBCK;
  }

  const pParams = cursor;
  const xtx: number[][] = Array.from({ length: pParams }, () => new Array<number>(pParams).fill(0));
  const xty = new Array<number>(pParams).fill(0);

  let ssError = 0;
  let cellCount = 0;

  for (let kIdx = 0; kIdx < J_K; kIdx++) {
    const eK = effectCode(kIdx, J_K);
    for (let bIdx = 0; bIdx < J_B; bIdx++) {
      const eB = effectCode(bIdx, J_B);
      for (let cIdx = 0; cIdx < J_C; cIdx++) {
        const st = cellMap.get(`${kIdx}_${bIdx}_${cIdx}`);
        if (!st || st.n === 0) continue;

        cellCount++;
        const mean = st.sum / st.n;
        const ssw = Math.max(0, st.sumSq - (st.sum * st.sum) / st.n);
        ssError += ssw;

        const eC = isThreeWay ? effectCode(cIdx, J_C) : [];
        const xRow: number[] = [1, ...eB];
        if (isThreeWay) xRow.push(...eC);
        if (J_K > 1) xRow.push(...eK);
        if (isThreeWay) xRow.push(...kronecker(eB, eC));
        if (J_K > 1) xRow.push(...kronecker(eB, eK));
        if (isThreeWay && J_K > 1) {
          xRow.push(...kronecker(eC, eK));
          xRow.push(...kronecker(kronecker(eB, eC), eK));
        }

        for (let i = 0; i < pParams; i++) {
          const wXi = st.n * xRow[i];
          xty[i] += wXi * mean;
          for (let j = i; j < pParams; j++) {
            xtx[i][j] += wXi * xRow[j];
          }
        }
      }
    }
  }

  for (let i = 0; i < pParams; i++) {
    for (let j = 0; j < i; j++) {
      xtx[i][j] = xtx[j][i];
    }
  }

  const covMatrix = invertMatrix(xtx);
  const dfError = Math.max(1, totalObs - cellCount);
  const msError = ssError / dfError;
  const ssTotal = Math.max(0, globalSumSq - (globalSum * globalSum) / Math.max(1, totalObs));
  const dfTotal = Math.max(1, totalObs - 1);

  const rows: AnovaEffectRow[] = [];

  if (covMatrix) {
    const betaHat = covMatrix.map((row) => row.reduce((acc, v, j) => acc + v * xty[j], 0));

    for (const slice of termSlices) {
      if (slice.width <= 0) continue;
      const betaSub = betaHat.slice(slice.start, slice.start + slice.width);
      const covSub = covMatrix
        .slice(slice.start, slice.start + slice.width)
        .map((r) => r.slice(slice.start, slice.start + slice.width));

      const ss = quadraticTypeIII(betaSub, covSub);
      const df = slice.width;
      const ms = ss / df;
      const fVal = msError > 1e-12 ? ms / msError : 0;
      const pVal = fTestPValue(fVal, df, dfError);
      const etaSq = ss + ssError > 1e-12 ? ss / (ss + ssError) : 0;

      rows.push({
        termId: slice.termId,
        label: slice.label,
        factorTag: slice.factorTag,
        sumSquares: Number(ss.toFixed(4)),
        df,
        meanSquare: Number(ms.toFixed(4)),
        fValue: Number(fVal.toFixed(3)),
        pValue: pVal,
        partialEtaSq: Number(etaSq.toFixed(4)),
        sig: classifySignificance(pVal),
      });
    }
  }

  rows.push({
    termId: 'error',
    label: '組內殘差變異（Within-Cell Error）',
    factorTag: '誤差項',
    sumSquares: Number(ssError.toFixed(4)),
    df: dfError,
    meanSquare: Number(msError.toFixed(4)),
    fValue: null,
    pValue: null,
    partialEtaSq: null,
    sig: null,
  });

  rows.push({
    termId: 'total',
    label: '總變異（Corrected Total）',
    factorTag: '總計',
    sumSquares: Number(ssTotal.toFixed(4)),
    df: dfTotal,
    meanSquare: Number((ssTotal / dfTotal).toFixed(4)),
    fValue: null,
    pValue: null,
    partialEtaSq: null,
    sig: null,
  });

  return {
    metric,
    metricLabel: meta.label,
    unitLabel: meta.unit,
    higherIsBetter: meta.higherIsBetter,
    designType: isThreeWay ? 'three_way_stock' : 'two_way_stock',
    totalObservations: totalObs,
    uniqueStocks: nStocks,
    activeClusterCount: J_K,
    archCount: J_C,
    overallPairedDiff: Number(overallPairedDiff.toFixed(4)),
    overallPairedSE: Number(overallPairedSE.toFixed(4)),
    overallPairedT: Number(overallPairedT.toFixed(3)),
    overallPairedP,
    overallCohensDz: Number(overallCohensDz.toFixed(3)),
    overallPairedSig: classifySignificance(overallPairedP),
    rows,
    clusterPairedTests,
  };
}

/**
 * Compute a Two-Way (Factor B x Cluster) stock-level ANOVA report directly from
 * a single-architecture RealExperimentResult.stockResults (available immediately on load).
 */
export function buildSingleArchAnovaFromStockResults(params: {
  stockResults: Array<{
    code: string;
    clusterId: number;
    testClusterReturnPct: number;
    testGammaReturnPct: number;
    testClusterDirAcc: number;
    testGammaDirAcc: number;
    testClusterSharpe?: number;
    testGammaSharpe?: number;
    testClusterRmse?: number;
    testGammaRmse?: number;
  }>;
  clustersMeta: ClusterMetaForAnova[];
}): MultiMetricAnovaReport {
  const { stockResults, clustersMeta } = params;

  const hasSharpe = stockResults.some(
    (s) => typeof s.testClusterSharpe === 'number' && typeof s.testGammaSharpe === 'number'
  );
  const hasRmse = stockResults.some(
    (s) => typeof s.testClusterRmse === 'number' && typeof s.testGammaRmse === 'number'
  );

  const buildObs = (metric: AnovaMetricKey): StockAnovaObs[] =>
    stockResults
      .filter((s) => {
        if (metric === 'sharpe') return hasSharpe;
        if (metric === 'rmsePct') return hasRmse;
        return true;
      })
      .map((s) => ({
        code: s.code,
        clusterId: s.clusterId,
        archIdx: 0,
        clusterVal:
          metric === 'sharpe'
            ? (s.testClusterSharpe ?? 0)
            : metric === 'returnPct'
              ? s.testClusterReturnPct
              : metric === 'dirAcc'
                ? s.testClusterDirAcc
                : (s.testClusterRmse ?? 0),
        gammaVal:
          metric === 'sharpe'
            ? (s.testGammaSharpe ?? 0)
            : metric === 'returnPct'
              ? s.testGammaReturnPct
              : metric === 'dirAcc'
                ? s.testGammaDirAcc
                : (s.testGammaRmse ?? 0),
      }));

  return {
    generatedAt: new Date().toISOString(),
    alphaLevels: [0.01, 0.05, 0.1],
    metrics: {
      sharpe: computeAnovaMetricTable({
        metric: 'sharpe',
        observations: buildObs('sharpe'),
        clustersMeta,
        archCount: 1,
      }),
      returnPct: computeAnovaMetricTable({
        metric: 'returnPct',
        observations: buildObs('returnPct'),
        clustersMeta,
        archCount: 1,
      }),
      dirAcc: computeAnovaMetricTable({
        metric: 'dirAcc',
        observations: buildObs('dirAcc'),
        clustersMeta,
        archCount: 1,
      }),
      rmsePct: computeAnovaMetricTable({
        metric: 'rmsePct',
        observations: buildObs('rmsePct'),
        clustersMeta,
        archCount: 1,
      }),
    },
  };
}

/**
 * Format ANOVA & per-cluster Holm-Bonferroni tables into clean Markdown for research report export.
 */
export function formatAnovaReportMarkdown(
  report: MultiMetricAnovaReport,
  isThreeWay: boolean
): string[] {
  const lines: string[] = [];
  const metricOrder: AnovaMetricKey[] = ['sharpe', 'returnPct', 'dirAcc', 'rmsePct'];

  lines.push(
    `## 五、個股層級 Type-III 變異數分析（${isThreeWay ? '因子 B × 因子 C × 群組 三因子' : '現行架構 因子 B × 群組 雙因子'}）與 α = 0.01 / 0.05 / 0.10 顯著性檢定`
  );
  lines.push(``);

  for (const mKey of metricOrder) {
    const tbl = report.metrics[mKey];
    if (!tbl || tbl.totalObservations === 0) continue;

    lines.push(
      `### 應變數：${tbl.metricLabel}（總觀測 N=${tbl.totalObservations}，獨立個股=${tbl.uniqueStocks}，有效群組=${tbl.activeClusterCount}）`
    );
    lines.push(
      `- 全市場配對 H₁ 平均差（分群獨立訓練模型 − 未分群之對照模型）：${tbl.overallPairedDiff >= 0 ? '+' : ''}${tbl.overallPairedDiff.toFixed(4)}${tbl.unitLabel} · t=${tbl.overallPairedT.toFixed(2)} · p=${formatPValue(tbl.overallPairedP)} (${tbl.overallPairedSig.starLabel}) · Cohen d_z=${tbl.overallCohensDz.toFixed(3)}`
    );
    lines.push(``);
    lines.push(`| 變異來源 | Type-III SS | df | MS | F 值 | p 值 | 偏 η² | α=0.01 | α=0.05 | α=0.10 |`);
    lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |`);
    for (const r of tbl.rows) {
      const fStr = r.fValue !== null ? r.fValue.toFixed(3) : '--';
      const pStr = r.pValue !== null ? formatPValue(r.pValue) : '--';
      const etaStr = r.partialEtaSq !== null ? r.partialEtaSq.toFixed(4) : '--';
      const a01 = r.sig ? (r.sig.at001 ? '顯著' : '--') : '--';
      const a05 = r.sig ? (r.sig.at005 ? '顯著' : '--') : '--';
      const a10 = r.sig ? (r.sig.at010 ? '顯著' : '--') : '--';
      lines.push(
        `| ${r.label} | ${r.sumSquares.toFixed(2)} | ${r.df} | ${r.meanSquare.toFixed(3)} | ${fStr} | ${pStr} | ${etaStr} | ${a01} | ${a05} | ${a10} |`
      );
    }
    lines.push(``);

    if (tbl.clusterPairedTests.length > 0) {
      lines.push(`#### 逐群組 H₁ 個股配對檢定（Holm-Bonferroni 多重校正）`);
      lines.push(
        `| 群組 | 個股數 n | 分群獨立訓練均值 | 未分群對照均值 | 配對差 Δ | t 值 | 原始 p | Holm p_adj | d_z | 校正後門檻 |`
      );
      lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |`);
      for (const c of tbl.clusterPairedTests) {
        const sigTxt = c.sigHolm.at001
          ? 'p<0.01 (***)'
          : c.sigHolm.at005
            ? 'p<0.05 (**)'
            : c.sigHolm.at010
              ? 'p<0.10 (*)'
              : '未達顯著';
        lines.push(
          `| ${c.modelName} (${c.clusterLabel}) | ${c.n} | ${c.clusterMean.toFixed(3)}${tbl.unitLabel} | ${c.gammaMean.toFixed(3)}${tbl.unitLabel} | ${c.meanDiff >= 0 ? '+' : ''}${c.meanDiff.toFixed(3)}${tbl.unitLabel} | ${c.tValue.toFixed(2)} | ${formatPValue(c.pValue)} | ${formatPValue(c.pAdjustedHolm)} | ${c.cohensDz.toFixed(3)} | ${sigTxt} |`
        );
      }
      lines.push(``);
    }
  }

  return lines;
}
