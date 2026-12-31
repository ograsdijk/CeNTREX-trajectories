//! One Runge-Kutta step in z for a block of particles.

use crate::forces::{each, lanes, Force, L, V};
use crate::pull::Gradient;
use crate::tableau::Tableau;

/// A transverse position no beamline has. Beyond it a fitted field has run away.
const MAX_TRANSVERSE: f64 = 1.0e3;

/// Particles at the start of a step: state, its z derivative and `dt/dz`
#[derive(Clone)]
pub struct Block {
    pub s: [V; 6],
    pub d: [V; 6],
    pub w: V,
    pub rows: [u32; L],
}

/// The end of a step, with the elapsed time
pub struct Outcome {
    pub s: [V; 6],
    pub d: [V; 6],
    pub w: V,
    pub dt: V,
    pub ok: [bool; L],
    pub error: V,
}

pub struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
}

#[inline(always)]
fn derivative(forces: &[&Force], s: &[V; 6], rows: &[u32; L]) -> ([V; 6], V) {
    let mut a = [[0.0; L]; 3];
    for force in forces {
        force.add(s, rows, &mut a);
    }
    let w = lanes(|l| 1.0 / s[5][l]);
    let mut d = [[1.0; L]; 6];
    for i in 0..2 {
        d[i] = lanes(|l| s[3 + i][l] * w[l]);
    }
    for i in 0..3 {
        d[3 + i] = lanes(|l| a[i][l] * w[l]);
    }
    (d, w)
}

/// `base + h * sum(weights[j] * k[j])`
#[inline(always)]
fn combine(base: &V, h: f64, weights: &[f64], k: &[V]) -> V {
    let mut sum = [0.0; L];
    for (&weight, k) in weights.iter().zip(k) {
        if weight != 0.0 {
            for l in 0..L {
                sum[l] += weight * k[l];
            }
        }
    }
    lanes(|l| base[l] + h * sum[l])
}

#[inline(always)]
fn step_inline(
    forces: &[&Force],
    tableau: &Tableau,
    block: &Block,
    h: f64,
    tolerance: Option<&Tolerance>,
    mut stages: Option<&mut Vec<[V; 6]>>,
) -> Outcome {
    let n = tableau.stages;
    // Indexed by component and then stage, as `combine` needs them
    let mut k = [[[0.0; L]; 13]; 6];
    let mut kw = [[0.0; L]; 13];
    let mut ok = [true; L];
    let mut check = |vz: &V| {
        for l in 0..L {
            ok[l] &= (vz[l] > 1e-12) & (vz[l] < f64::INFINITY);
        }
    };
    for i in 0..6 {
        k[i][0] = block.d[i];
    }
    kw[0] = block.w;
    check(&block.s[5]);
    let mut stage = block.s;
    for j in 1..n {
        for i in 0..6 {
            stage[i] = combine(&block.s[i], h, &tableau.a[j][..j], &k[i][..j]);
        }
        check(&stage[5]);
        if let Some(stages) = &mut stages {
            stages.push(stage);
        }
        let (d, w) = derivative(forces, &stage, &block.rows);
        for i in 0..6 {
            k[i][j] = d[i];
        }
        kw[j] = w;
    }
    let mut s = block.s;
    for i in 0..6 {
        s[i] = combine(&block.s[i], h, &tableau.b[..n], &k[i][..n]);
    }
    let dt = combine(&[0.0; L], h, &tableau.b[..n], &kw[..n]);
    check(&s[5]);
    for i in 0..5 {
        let limit = if i < 2 { MAX_TRANSVERSE } else { f64::INFINITY };
        for l in 0..L {
            ok[l] &= s[i][l].abs() < limit;
        }
    }
    let (d, w) = derivative(forces, &s, &block.rows);
    let mut error = [0.0; L];
    if let (Some(tolerance), Some(weights)) = (tolerance, &tableau.error) {
        let (mut primary, mut secondary) = ([0.0; L], [0.0; L]);
        for i in [0, 1, 3, 4, 5] {
            k[i][n] = d[i];
            // The weight of the end derivative is stored last
            let mut own = [0.0; 13];
            let largest = lanes(|l| block.s[i][l].abs().max(s[i][l].abs()));
            for (weights, total) in [
                (Some(weights), &mut primary),
                (tableau.error_secondary.as_ref(), &mut secondary),
            ] {
                let Some(weights) = weights else { continue };
                own[..n].copy_from_slice(&weights[..n]);
                own[n] = weights[12];
                let e = combine(&[0.0; L], h, &own[..=n], &k[i][..=n]);
                for l in 0..L {
                    // A velocity error dv displaces a particle by dv/vz per metre
                    let absolute = if i < 2 {
                        tolerance.atol
                    } else {
                        tolerance.atol * block.s[5][l]
                    };
                    let e = e[l] / (absolute + tolerance.rtol * largest[l]);
                    total[l] += e * e;
                }
            }
        }
        for l in 0..L {
            let mut squared = primary[l];
            if tableau.error_secondary.is_some() {
                let sum = primary[l] + 0.01 * secondary[l];
                squared *= primary[l] / sum.max(f64::MIN_POSITIVE);
            }
            error[l] = (squared / 5.0).sqrt();
        }
    }
    Outcome {
        s,
        d,
        w,
        dt,
        ok,
        error,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn step_avx2(
    forces: &[&Force],
    tableau: &Tableau,
    block: &Block,
    h: f64,
    tolerance: Option<&Tolerance>,
    stages: Option<&mut Vec<[V; 6]>>,
) -> Outcome {
    step_inline(forces, tableau, block, h, tolerance, stages)
}

/// Take a step with the best instructions of this processor. All variants give
/// identical results, because they perform the same operations. `stages` receives
/// the states at which the force was evaluated, except the first and last one.
pub fn step(
    forces: &[&Force],
    tableau: &Tableau,
    block: &Block,
    h: f64,
    tolerance: Option<&Tolerance>,
    stages: Option<&mut Vec<[V; 6]>>,
) -> Outcome {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor supports AVX2
        return unsafe { step_avx2(forces, tableau, block, h, tolerance, stages) };
    }
    step_inline(forces, tableau, block, h, tolerance, stages)
}

/// Derivative at the start of an interval.
pub fn start(forces: &[&Force], s: &[V; 6], rows: &[u32; L]) -> ([V; 6], V) {
    derivative(forces, s, rows)
}

/// Cotangent of the derivative at a state: its components and `dt/dz`
pub type Slope = ([V; 6], V);

/// Add the gradient of `cot . derivative(s)` to `back` and `gradient`. Returns the
/// derivative.
#[inline(always)]
fn pull_derivative(
    forces: &[&Force],
    s: &[V; 6],
    rows: &[u32; L],
    (cot, cot_w): &Slope,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) -> Slope {
    let w = lanes(|l| 1.0 / s[5][l]);
    let on_force = each([3, 4, 5], |i| lanes(|l| cot[i][l] * w[l]));
    let (mut a, mut r) = ([[0.0; L]; 3], [[0.0; L]; 3]);
    for force in forces {
        force.pull(s, rows, &on_force, &mut a, &mut r, gradient);
    }
    for i in 0..3 {
        for l in 0..L {
            back[i][l] += r[i][l];
        }
    }
    for l in 0..L {
        back[3][l] += cot[0][l] * w[l];
        back[4][l] += cot[1][l] * w[l];
        let turned = cot[0][l] * s[3][l]
            + cot[1][l] * s[4][l]
            + cot[3][l] * a[0][l]
            + cot[4][l] * a[1][l]
            + cot[5][l] * a[2][l]
            + cot_w[l];
        back[5][l] -= turned * w[l] * w[l];
    }
    let mut d = [[1.0; L]; 6];
    for i in 0..2 {
        d[i] = lanes(|l| s[3 + i][l] * w[l]);
    }
    for i in 0..3 {
        d[3 + i] = lanes(|l| a[i][l] * w[l]);
    }
    (d, w)
}

/// Gradient by the step size of one stage
#[inline(always)]
fn pull_size(cot: &Slope, d: &[V; 6], w: &V, h: f64, by_size: &mut V) {
    for l in 0..L {
        let mut sum = cot.1[l] * w[l];
        for i in 0..6 {
            sum += cot.0[i][l] * d[i][l];
        }
        by_size[l] += sum / h;
    }
}

/// A step to differentiate
pub struct Taken<'a> {
    pub block: &'a Block,
    pub stages: &'a [[V; 6]],
    pub h: f64,
}

/// Reverse of `step`. `back` holds the gradient by the end state and becomes that
/// by the start state; `time` is the gradient by the end time. Returns the gradient
/// by the derivative at the start and by the step size.
#[inline(always)]
fn pull_inline(
    forces: &[&Force],
    tableau: &Tableau,
    step: &Taken,
    time: &V,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) -> (Slope, V) {
    let (n, h) = (tableau.stages, step.h);
    let mut cot = [([[0.0; L]; 6], [0.0; L]); 12];
    for j in 0..n {
        let weight = h * tableau.b[j];
        for i in 0..6 {
            cot[j].0[i] = lanes(|l| weight * back[i][l]);
        }
        cot[j].1 = lanes(|l| weight * time[l]);
    }
    let mut by_size = [0.0; L];
    for j in (1..n).rev() {
        let mut stage = [[0.0; L]; 6];
        let rows = &step.block.rows;
        let (d, w) = pull_derivative(
            forces,
            &step.stages[j - 1],
            rows,
            &cot[j],
            &mut stage,
            gradient,
        );
        pull_size(&cot[j], &d, &w, h, &mut by_size);
        for (k, &weight) in tableau.a[j][..j].iter().enumerate() {
            if weight != 0.0 {
                for i in 0..6 {
                    for l in 0..L {
                        cot[k].0[i][l] += h * weight * stage[i][l];
                    }
                }
            }
        }
        for i in 0..6 {
            for l in 0..L {
                back[i][l] += stage[i][l];
            }
        }
    }
    pull_size(&cot[0], &step.block.d, &step.block.w, h, &mut by_size);
    (cot[0], by_size)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pull_avx2(
    forces: &[&Force],
    tableau: &Tableau,
    step: &Taken,
    time: &V,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) -> (Slope, V) {
    pull_inline(forces, tableau, step, time, back, gradient)
}

pub fn pull(
    forces: &[&Force],
    tableau: &Tableau,
    step: &Taken,
    time: &V,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) -> (Slope, V) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor supports AVX2
        return unsafe { pull_avx2(forces, tableau, step, time, back, gradient) };
    }
    pull_inline(forces, tableau, step, time, back, gradient)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pull_start_avx2(
    forces: &[&Force],
    s: &[V; 6],
    rows: &[u32; L],
    cot: &Slope,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) {
    pull_derivative(forces, s, rows, cot, back, gradient);
}

/// Reverse of the derivative between two steps.
pub fn pull_start(
    forces: &[&Force],
    s: &[V; 6],
    rows: &[u32; L],
    cot: &Slope,
    back: &mut [V; 6],
    gradient: &mut Gradient,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor supports AVX2
        return unsafe { pull_start_avx2(forces, s, rows, cot, back, gradient) };
    }
    pull_derivative(forces, s, rows, cot, back, gradient);
}
