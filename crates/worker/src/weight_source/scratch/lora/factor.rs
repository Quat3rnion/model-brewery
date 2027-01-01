//! Exact sparse-support and SVD low-rank factorization of weight deltas.
use super::Options;
use crate::weight_source::scratch::decode;
use anyhow::{Result, ensure};

/// Tolerance below which singular values are treated as numerical zero.
const ZERO_TOL: f64 = 1e-6;
/// Oversampling width for randomized SVD.
const OVERSAMPLE: usize = 16;
/// Power iteration count for randomized SVD.
const POWER_ITERS: usize = 2;
/// Maximum thin dimension solved by direct Jacobi SVD without sketching.
const EXACT_SVD_LIMIT: usize = 256;

#[derive(Clone, Debug)]
pub struct Factor2d {
    pub rank: usize,
    /// Row-major `[rank, in_features]`.
    pub a: Vec<f32>,
    /// Row-major `[out_features, rank]`.
    pub b: Vec<f32>,
    pub method: &'static str,
    pub exact: bool,
    pub delta_frobenius: f64,
    pub frobenius_error: f64,
    pub relative_frobenius_error: f64,
    pub max_abs_error: f64,
    pub energy_retained: f64,
}

/// Factorize a dense 2D delta matrix `delta` (`rows x cols`, row-major) into `B @ A`.
pub fn factorize_2d(
    delta: &[f64],
    rows: usize,
    cols: usize,
    options: &Options,
) -> Result<Option<Factor2d>> {
    ensure!(
        rows > 0 && cols > 0 && delta.len() == rows * cols,
        "invalid 2D delta matrix dimensions"
    );
    let mut delta_sq = 0.0f64;
    let mut delta_max = 0.0f64;
    let mut col_nz = vec![false; cols];
    let mut row_nz = vec![false; rows];
    for r in 0..rows {
        let row = &delta[r * cols..(r + 1) * cols];
        for (c, &v) in row.iter().enumerate() {
            ensure!(v.is_finite(), "non-finite delta weight");
            if v != 0.0 {
                delta_sq += v * v;
                delta_max = delta_max.max(v.abs());
                col_nz[c] = true;
                row_nz[r] = true;
            }
        }
    }
    if delta_sq == 0.0 {
        return Ok(None);
    }
    let delta_frob = delta_sq.sqrt();
    let active_cols: Vec<usize> = col_nz
        .iter()
        .enumerate()
        .filter_map(|(i, &nz)| nz.then_some(i))
        .collect();
    let active_rows: Vec<usize> = row_nz
        .iter()
        .enumerate()
        .filter_map(|(i, &nz)| nz.then_some(i))
        .collect();

    // Tier 1a: Exact sparse columns (e.g., Rogue 90-degree column rotations) —
    // only when strictly fewer than half the columns are touched (a genuinely sparse edit).
    if active_cols.len() < cols
        && active_cols.len() * 2 <= cols
        && active_cols.len() <= options.max_rank
        && active_cols.len() <= active_rows.len()
    {
        let rank = active_cols.len();
        let mut a = vec![0.0f32; rank * cols];
        let mut b = vec![0.0f32; rows * rank];
        for (t, &c) in active_cols.iter().enumerate() {
            a[t * cols + c] = 1.0;
            for r in 0..rows {
                b[r * rank + t] = delta[r * cols + c] as f32;
            }
        }
        return Ok(Some(measure_2d(
            delta,
            rows,
            cols,
            rank,
            a,
            b,
            "exact_sparse_columns",
            delta_frob,
            delta_max,
        )));
    }

    // Tier 1b: Exact sparse rows (e.g., sparse embedding row edits).
    if active_rows.len() < rows
        && active_rows.len() * 2 <= rows
        && active_rows.len() <= options.max_rank
    {
        let rank = active_rows.len();
        let mut a = vec![0.0f32; rank * cols];
        let mut b = vec![0.0f32; rows * rank];
        for (t, &r) in active_rows.iter().enumerate() {
            b[r * rank + t] = 1.0;
            for c in 0..cols {
                a[t * cols + c] = delta[r * cols + c] as f32;
            }
        }
        return Ok(Some(measure_2d(
            delta,
            rows,
            cols,
            rank,
            a,
            b,
            "exact_sparse_rows",
            delta_frob,
            delta_max,
        )));
    }

    // Tier 2a: Exact thin SVD on compressed active columns when narrow enough.
    if active_cols.len() <= EXACT_SVD_LIMIT && active_cols.len() <= active_rows.len() {
        let m = active_cols.len();
        let mut sub = vec![0.0f64; rows * m];
        for r in 0..rows {
            for (t, &c) in active_cols.iter().enumerate() {
                sub[r * m + t] = delta[r * cols + c];
            }
        }
        let (rank, u, s, vt) = thin_svd_tall(&sub, rows, m, options, delta_sq);
        let (a_sub, b) = balanced_factors(&u, &s, &vt, rows, m, rank);
        let mut a = vec![0.0f32; rank * cols];
        for k in 0..rank {
            for (t, &c) in active_cols.iter().enumerate() {
                a[k * cols + c] = a_sub[k * m + t];
            }
        }
        return Ok(Some(measure_2d(
            delta,
            rows,
            cols,
            rank,
            a,
            b,
            "exact_svd",
            delta_frob,
            delta_max,
        )));
    }

    // Tier 2b: Exact thin SVD on compressed active rows when narrow enough.
    if active_rows.len() <= EXACT_SVD_LIMIT {
        let m = active_rows.len();
        // Transpose compressed rows into a tall `[cols, m]` matrix.
        let mut sub_t = vec![0.0f64; cols * m];
        for (t, &r) in active_rows.iter().enumerate() {
            for c in 0..cols {
                sub_t[c * m + t] = delta[r * cols + c];
            }
        }
        // sub_t = U_t * S * V_t^T => sub = V_t * S * U_t^T.
        let (rank, u_t, s, vt_t) = thin_svd_tall(&sub_t, cols, m, options, delta_sq);
        let mut a = vec![0.0f32; rank * cols];
        let mut b = vec![0.0f32; rows * rank];
        for k in 0..rank {
            let root = s[k].sqrt();
            for c in 0..cols {
                a[k * cols + c] = (u_t[c * rank + k] * root) as f32;
            }
            for (t, &r) in active_rows.iter().enumerate() {
                b[r * rank + k] = (vt_t[k * m + t] * root) as f32;
            }
        }
        return Ok(Some(measure_2d(
            delta,
            rows,
            cols,
            rank,
            a,
            b,
            "exact_svd",
            delta_frob,
            delta_max,
        )));
    }

    // Tier 2c: Deterministic seeded randomized SVD (Halko-Martinsson-Tropp).
    let (rank, a, b) = randomized_svd(delta, rows, cols, options, delta_sq);
    Ok(Some(measure_2d(
        delta,
        rows,
        cols,
        rank,
        a,
        b,
        "randomized_svd",
        delta_frob,
        delta_max,
    )))
}

/// Direct exact factorization for Rogue 90-degree column rotations without materializing
/// a full `[rows, cols]` delta matrix.
///
/// For each pair `(i, j)`: `new[:, i] = -old[:, j]` and `new[:, j] = old[:, i]`, so
/// `delta[:, i] = -old[:, j] - old[:, i]` and `delta[:, j] = old[:, i] - old[:, j]`.
pub fn factorize_rotation_bf16(
    base_bytes: &[u8],
    rows: usize,
    cols: usize,
    pairs: &[(usize, usize)],
    options: &Options,
) -> Result<Option<Factor2d>> {
    ensure!(
        base_bytes.len() == rows * cols * 2,
        "invalid BF16 matrix byte length for rotation export"
    );
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut touched_cols = Vec::with_capacity(pairs.len() * 2);
    for &(i, j) in pairs {
        ensure!(i < cols && j < cols && i != j, "invalid rotation pair");
        touched_cols.push(i);
        touched_cols.push(j);
    }
    let m = touched_cols.len();
    // Build only the `[rows, m]` touched column delta matrix.
    let mut sub = vec![0.0f64; rows * m];
    let mut delta_sq = 0.0f64;
    let mut delta_max = 0.0f64;
    for r in 0..rows {
        let row_base = r * cols * 2;
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let wi = decode("BF16", &base_bytes[row_base + 2 * i..row_base + 2 * i + 2]);
            let wj = decode("BF16", &base_bytes[row_base + 2 * j..row_base + 2 * j + 2]);
            ensure!(wi.is_finite() && wj.is_finite(), "non-finite BF16 weight");
            let di = -wj - wi;
            let dj = wi - wj;
            sub[r * m + 2 * p] = di;
            sub[r * m + 2 * p + 1] = dj;
            delta_sq += di * di + dj * dj;
            delta_max = delta_max.max(di.abs()).max(dj.abs());
        }
    }
    if delta_sq == 0.0 {
        return Ok(None);
    }
    let delta_frob = delta_sq.sqrt();
    if m <= options.max_rank {
        let mut a = vec![0.0f32; m * cols];
        let mut b = vec![0.0f32; rows * m];
        for (t, &c) in touched_cols.iter().enumerate() {
            a[t * cols + c] = 1.0;
            for r in 0..rows {
                b[r * m + t] = sub[r * m + t] as f32;
            }
        }
        return Ok(Some(measure_sparse_cols(
            &sub,
            &touched_cols,
            rows,
            cols,
            m,
            a,
            b,
            "exact_rotation",
            delta_frob,
            delta_max,
        )));
    }

    // Truncated SVD on the compressed `[rows, m]` submatrix.
    let (rank, u, s, vt) = if m <= EXACT_SVD_LIMIT {
        thin_svd_tall(&sub, rows, m, options, delta_sq)
    } else {
        // Randomized SVD on the smaller `[rows, m]` submatrix.
        let (r, a_sub, b_sub) = randomized_svd(&sub, rows, m, options, delta_sq);
        let mut a = vec![0.0f32; r * cols];
        for k in 0..r {
            for (t, &c) in touched_cols.iter().enumerate() {
                a[k * cols + c] = a_sub[k * m + t];
            }
        }
        return Ok(Some(measure_sparse_cols(
            &sub,
            &touched_cols,
            rows,
            cols,
            r,
            a,
            b_sub,
            "randomized_svd",
            delta_frob,
            delta_max,
        )));
    };
    let (a_sub, b) = balanced_factors(&u, &s, &vt, rows, m, rank);
    let mut a = vec![0.0f32; rank * cols];
    for k in 0..rank {
        for (t, &c) in touched_cols.iter().enumerate() {
            a[k * cols + c] = a_sub[k * m + t];
        }
    }
    Ok(Some(measure_sparse_cols(
        &sub,
        &touched_cols,
        rows,
        cols,
        rank,
        a,
        b,
        "exact_svd",
        delta_frob,
        delta_max,
    )))
}

#[allow(clippy::too_many_arguments)]
fn measure_2d(
    delta: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    method: &'static str,
    delta_frob: f64,
    delta_max: f64,
) -> Factor2d {
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for r in 0..rows {
        let b_row = &b[r * rank..(r + 1) * rank];
        let d_row = &delta[r * cols..(r + 1) * cols];
        for (c, &d) in d_row.iter().enumerate() {
            let mut approx = 0.0f64;
            for (k, &bk) in b_row.iter().enumerate() {
                approx += f64::from(bk) * f64::from(a[k * cols + c]);
            }
            let diff = (d - approx).abs();
            err_sq += diff * diff;
            if diff > max_abs {
                max_abs = diff;
            }
        }
    }
    finalize_metrics(rank, a, b, method, delta_frob, delta_max, err_sq, max_abs)
}

#[allow(clippy::too_many_arguments)]
fn measure_sparse_cols(
    sub: &[f64],
    touched_cols: &[usize],
    rows: usize,
    cols: usize,
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    method: &'static str,
    delta_frob: f64,
    delta_max: f64,
) -> Factor2d {
    let m = touched_cols.len();
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for r in 0..rows {
        let b_row = &b[r * rank..(r + 1) * rank];
        for (t, &c) in touched_cols.iter().enumerate() {
            let mut approx = 0.0f64;
            for (k, &bk) in b_row.iter().enumerate() {
                approx += f64::from(bk) * f64::from(a[k * cols + c]);
            }
            let diff = (sub[r * m + t] - approx).abs();
            err_sq += diff * diff;
            if diff > max_abs {
                max_abs = diff;
            }
        }
    }
    finalize_metrics(rank, a, b, method, delta_frob, delta_max, err_sq, max_abs)
}

#[allow(clippy::too_many_arguments)]
fn finalize_metrics(
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    method: &'static str,
    delta_frob: f64,
    delta_max: f64,
    err_sq: f64,
    max_abs: f64,
) -> Factor2d {
    let frob_err = err_sq.sqrt();
    let rel = if delta_frob > 0.0 {
        frob_err / delta_frob
    } else {
        0.0
    };
    let energy_retained = if delta_frob > 0.0 {
        (1.0 - err_sq / (delta_frob * delta_frob)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let exact = matches!(
        method,
        "exact_sparse_columns" | "exact_sparse_rows" | "exact_rotation"
    ) || (rel <= 1e-5 && max_abs <= 1e-4 * delta_max.max(1e-12));
    Factor2d {
        rank,
        a,
        b,
        method,
        exact,
        delta_frobenius: delta_frob,
        frobenius_error: frob_err,
        relative_frobenius_error: rel,
        max_abs_error: max_abs,
        energy_retained,
    }
}

fn balanced_factors(
    u: &[f64],
    s: &[f64],
    vt: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; rank * cols];
    let mut b = vec![0.0f32; rows * rank];
    for k in 0..rank {
        let root = s[k].sqrt();
        for c in 0..cols {
            a[k * cols + c] = (vt[k * cols + c] * root) as f32;
        }
        for r in 0..rows {
            b[r * rank + k] = (u[r * rank + k] * root) as f32;
        }
    }
    (a, b)
}

/// One-sided Jacobi thin SVD for matrix `mat` (`rows x cols`, row-major, small `cols`).
/// Returns `(rank, U [rows x rank], S [rank], Vt [rank x cols])`.
fn thin_svd_tall(
    mat: &[f64],
    rows: usize,
    cols: usize,
    options: &Options,
    total_sq: f64,
) -> (usize, Vec<f64>, Vec<f64>, Vec<f64>) {
    // Store columns contiguously for fast dot products and rotations.
    let mut w: Vec<Vec<f64>> = (0..cols)
        .map(|c| (0..rows).map(|r| mat[r * cols + c]).collect())
        .collect();
    let mut v: Vec<Vec<f64>> = (0..cols)
        .map(|c| {
            let mut col = vec![0.0; cols];
            col[c] = 1.0;
            col
        })
        .collect();

    for _ in 0..40 {
        let mut rotated = false;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
                for (&wp, &wq) in w[p].iter().zip(&w[q]) {
                    a += wp * wp;
                    b += wq * wq;
                    c += wp * wq;
                }
                if c.abs() <= 1e-13 * (a * b).sqrt() {
                    continue;
                }
                let tau = (b - a) / (2.0 * c);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cos = 1.0 / t.hypot(1.0);
                let sin = t * cos;
                let (left_w, right_w) = w.split_at_mut(q);
                for (wp, wq) in left_w[p].iter_mut().zip(&mut right_w[0]) {
                    let (old_p, old_q) = (*wp, *wq);
                    *wp = cos * old_p - sin * old_q;
                    *wq = sin * old_p + cos * old_q;
                }
                let (left_v, right_v) = v.split_at_mut(q);
                for (vp, vq) in left_v[p].iter_mut().zip(&mut right_v[0]) {
                    let (old_p, old_q) = (*vp, *vq);
                    *vp = cos * old_p - sin * old_q;
                    *vq = sin * old_p + cos * old_q;
                }
                rotated = true;
            }
        }
        if !rotated {
            break;
        }
    }

    let mut order: Vec<(usize, f64)> = (0..cols)
        .map(|c| (c, w[c].iter().map(|x| x * x).sum::<f64>().sqrt()))
        .collect();
    order.sort_by(|x, y| y.1.total_cmp(&x.1));
    let rank = select_rank(&order, options, total_sq)
        .min(rows)
        .min(cols)
        .max(1);

    let mut u = vec![0.0f64; rows * rank];
    let mut s = vec![0.0f64; rank];
    let mut vt = vec![0.0f64; rank * cols];
    for (k, &(idx, sigma)) in order.iter().take(rank).enumerate() {
        s[k] = sigma;
        if sigma > 0.0 {
            for r in 0..rows {
                u[r * rank + k] = w[idx][r] / sigma;
            }
        }
        for c in 0..cols {
            vt[k * cols + c] = v[idx][c];
        }
    }
    (rank, u, s, vt)
}

fn select_rank(order: &[(usize, f64)], options: &Options, total_sq: f64) -> usize {
    let Some(&(_, top)) = order.first() else {
        return 1;
    };
    if top <= 0.0 {
        return 1;
    }
    let cutoff = top * ZERO_TOL;
    let limit = options.max_rank.min(order.len());
    let mut kept = 0usize;
    let mut accum = 0.0f64;
    for &(_, sigma) in order.iter().take(limit) {
        if sigma <= cutoff && kept > 0 {
            break;
        }
        kept += 1;
        accum += sigma * sigma;
        if options.energy_threshold < 1.0
            && total_sq > 0.0
            && accum / total_sq >= options.energy_threshold
        {
            break;
        }
    }
    kept.max(1)
}

/// Deterministic seeded randomized SVD (Halko-Martinsson-Tropp).
fn randomized_svd(
    delta: &[f64],
    rows: usize,
    cols: usize,
    options: &Options,
    total_sq: f64,
) -> (usize, Vec<f32>, Vec<f32>) {
    let k_sketch = (options.max_rank + OVERSAMPLE).min(rows).min(cols);
    let mut rng = SplitMix64(options.seed ^ 0x9e37_79b9_7f4a_7c15);

    // Build orthonormal basis Q (`rows x k_sketch`, stored column-major for speed).
    let mut omega = vec![0.0f64; cols * k_sketch];
    for val in &mut omega {
        *val = rng.rademacher();
    }
    let mut q = mat_mul_right(delta, rows, cols, &omega, k_sketch);
    orthonormalize_columns(&mut q, rows);

    for _ in 0..POWER_ITERS {
        let mut z = mat_t_mul_cols(delta, rows, cols, &q);
        orthonormalize_columns(&mut z, cols);
        q = mat_mul_cols(delta, rows, cols, &z);
        orthonormalize_columns(&mut q, rows);
    }

    // Core matrix C = Q^T * delta (`l x cols`), then transpose to `C^T` (`cols x l`) for tall SVD.
    let l = q.len();
    let mut c_t = vec![0.0f64; cols * l];
    for (col_idx, q_col) in q.iter().enumerate() {
        for r in 0..rows {
            let qr = q_col[r];
            if qr == 0.0 {
                continue;
            }
            let d_row = &delta[r * cols..(r + 1) * cols];
            for (c, &dv) in d_row.iter().enumerate() {
                c_t[c * l + col_idx] += qr * dv;
            }
        }
    }

    // C^T = V_c * S * U_c^T  =>  C = U_c * S * V_c^T, U = Q * U_c.
    let (rank, v_c, s, u_c_t) = thin_svd_tall(&c_t, cols, l, options, total_sq);
    let mut a = vec![0.0f32; rank * cols];
    let mut b = vec![0.0f32; rows * rank];
    for k in 0..rank {
        let root = s[k].sqrt();
        for c in 0..cols {
            a[k * cols + c] = (v_c[c * rank + k] * root) as f32;
        }
        for r in 0..rows {
            let mut urk = 0.0f64;
            for (j, q_col) in q.iter().enumerate() {
                urk += q_col[r] * u_c_t[k * l + j];
            }
            b[r * rank + k] = (urk * root) as f32;
        }
    }
    (rank, a, b)
}

fn mat_mul_right(a: &[f64], rows: usize, cols: usize, b: &[f64], k: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0f64; rows]; k];
    for r in 0..rows {
        let a_row = &a[r * cols..(r + 1) * cols];
        for (c, &av) in a_row.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let b_row = &b[c * k..(c + 1) * k];
            for (j, &bv) in b_row.iter().enumerate() {
                out[j][r] += av * bv;
            }
        }
    }
    out
}

fn mat_t_mul_cols(a: &[f64], rows: usize, cols: usize, q: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = q.len();
    let mut out = vec![vec![0.0f64; cols]; k];
    for (j, q_col) in q.iter().enumerate() {
        let dst = &mut out[j];
        for r in 0..rows {
            let qr = q_col[r];
            if qr == 0.0 {
                continue;
            }
            let a_row = &a[r * cols..(r + 1) * cols];
            for (c, &av) in a_row.iter().enumerate() {
                dst[c] += qr * av;
            }
        }
    }
    out
}

fn mat_mul_cols(a: &[f64], rows: usize, cols: usize, z: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = z.len();
    let mut out = vec![vec![0.0f64; rows]; k];
    for (j, z_col) in z.iter().enumerate() {
        let dst = &mut out[j];
        for r in 0..rows {
            let a_row = &a[r * cols..(r + 1) * cols];
            let mut sum = 0.0f64;
            for (c, &av) in a_row.iter().enumerate() {
                sum += av * z_col[c];
            }
            dst[r] = sum;
        }
    }
    out
}

/// Twice-applied modified Gram-Schmidt; drops near-zero dependent columns.
fn orthonormalize_columns(cols: &mut Vec<Vec<f64>>, len: usize) {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for mut v in cols.drain(..) {
        debug_assert_eq!(v.len(), len);
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, &y) in v.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for x in &mut v {
                *x /= norm;
            }
            basis.push(v);
        }
    }
    *cols = basis;
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn rademacher(&mut self) -> f64 {
        if self.next_u64() & 1 == 0 { 1.0 } else { -1.0 }
    }
}
