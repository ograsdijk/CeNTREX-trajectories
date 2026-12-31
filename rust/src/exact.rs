//! First contact under constant acceleration. Mirrors `analytic_collisions.py`.

use crate::geometry::{Shape, State, Volume};

const EPS: f64 = f64::EPSILON;
const TINY: f64 = f64::MIN_POSITIVE;
const NAN: f64 = f64::NAN;

/// Roots of `c0 + c1 t + c2 t²`, NaN where absent.
fn quadratic_roots(c0: f64, c1: f64, c2: f64) -> [f64; 2] {
    if c2.abs() > TINY {
        let disc = c1 * c1 - 4.0 * c2 * c0;
        if disc.is_nan() || disc < 0.0 {
            return [NAN, NAN];
        }
        // Adding terms of equal sign avoids cancellation at small c2
        let half_sum = -0.5 * (c1 + if c1 < 0.0 { -disc.sqrt() } else { disc.sqrt() });
        [
            half_sum / c2,
            if half_sum != 0.0 { c0 / half_sum } else { 0.0 },
        ]
    } else if c1.abs() > TINY {
        [-c0 / c1, NAN]
    } else {
        [NAN, NAN]
    }
}

fn in_window(root: f64, dt: f64) -> f64 {
    let tol = 64.0 * EPS * dt.abs().max(TINY);
    if root.is_finite() && root >= -tol && root <= dt + tol {
        root.max(0.0).min(dt)
    } else {
        NAN
    }
}

fn horner(c: &[f64], t: f64) -> f64 {
    c.iter().rev().fold(0.0, |sum, c| sum * t + c)
}

/// One root for each span between the sorted `cuts`, where the polynomial is monotone.
fn bracketed_roots<const N: usize>(c: &[f64], mut cuts: [f64; N], dt: f64, tol: f64) -> [f64; N] {
    for cut in cuts.iter_mut() {
        if !cut.is_finite() {
            *cut = dt;
        }
    }
    cuts.sort_by(f64::total_cmp);
    let mut roots = [NAN; N];
    let mut left = 0.0;
    for (root, &right) in roots.iter_mut().zip(&cuts) {
        let (fl, fr) = (horner(c, left), horner(c, right));
        *root = if fl.abs() <= tol {
            left
        } else if fr.abs() <= tol {
            right
        } else if (fl < 0.0) != (fr < 0.0) && fl.is_finite() && fr.is_finite() {
            let (mut lo, mut hi) = (left, right);
            for _ in 0..52 {
                let mid = (lo + hi) / 2.0;
                if (horner(c, mid) < 0.0) == (fl < 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo + hi) / 2.0
        } else {
            NAN
        };
        if root.is_finite() {
            // One Newton correction
            let slope = (1..c.len())
                .rev()
                .fold(0.0, |sum, i| sum * *root + i as f64 * c[i]);
            *root -= horner(c, *root) / if slope.abs() > TINY { slope } else { 1.0 };
            *root = in_window(*root, dt);
        }
        left = right;
    }
    roots
}

/// Roundoff of a polynomial on `[0, dt]`
fn roundoff(c: &[f64], dt: f64) -> f64 {
    let scale = c.iter().rev().fold(0.0, |sum, c| sum * dt + c.abs());
    128.0 * EPS * scale.max(TINY)
}

/// Largest and smallest coordinate of a parabolic motion on `[0, dt]`
fn range(x: f64, v: f64, a: f64, dt: f64) -> (f64, f64) {
    let end = x + v * dt + 0.5 * a * dt * dt;
    let (mut low, mut high) = (x.min(end), x.max(end));
    if a.abs() > TINY {
        let t = -v / a;
        if t > 0.0 && t < dt {
            let vertex = x + v * t + 0.5 * a * t * t;
            low = low.min(vertex);
            high = high.max(vertex);
        }
    }
    (low, high)
}

/// Time of the first contact within `dt`, if any.
pub fn first_hit(volume: &Volume, s: &State, a: &[f64; 3], dt: f64) -> Option<f64> {
    let r = volume.frame.local(s);
    let v = volume.frame.turn([s[3], s[4], s[5]]);
    let a = volume.frame.turn(*a);
    let first = match volume.shape {
        Shape::Bore { radius } => bore(r, v, a, volume.start, volume.stop, radius, dt),
        Shape::Plates {
            half_width,
            half_gap,
        } => plates(r, v, a, volume.start, volume.stop, half_width, half_gap, dt),
    };
    first.is_finite().then_some(first)
}

fn bore(r: [f64; 3], v: [f64; 3], a: [f64; 3], start: f64, stop: f64, radius: f64, dt: f64) -> f64 {
    let (xlo, xhi) = range(r[0], v[0], a[0], dt);
    let (ylo, yhi) = range(r[1], v[1], a[1], dt);
    let (zlo, zhi) = range(r[2], v[2], a[2], dt);
    let (xmax, ymax) = (xlo.abs().max(xhi.abs()), ylo.abs().max(yhi.abs()));
    let limit = radius * radius;
    if xmax * xmax + ymax * ymax < limit || zhi < start || zlo > stop {
        return f64::INFINITY;
    }
    // Squared radius minus the squared bore radius, as a quartic in time
    let c = [
        r[0] * r[0] + r[1] * r[1] - limit,
        2.0 * (r[0] * v[0] + r[1] * v[1]),
        v[0] * v[0] + v[1] * v[1] + r[0] * a[0] + r[1] * a[1],
        v[0] * a[0] + v[1] * a[1],
        0.25 * (a[0] * a[0] + a[1] * a[1]),
    ];
    let d = [c[1], 2.0 * c[2], 3.0 * c[3], 4.0 * c[4]];
    let inner = quadratic_roots(d[1], 2.0 * d[2], 3.0 * d[3]).map(|t| in_window(t, dt));
    let critical = bracketed_roots(&d, [inner[0], inner[1], dt], dt, roundoff(&d, dt));
    let zero = roundoff(&c, dt);
    let radial = bracketed_roots(&c, [critical[0], critical[1], critical[2], dt], dt, zero);

    // A particle on the wall that moves inward is not in contact
    let b = [
        c[1] * dt,
        c[2] * dt * dt,
        c[3] * dt.powi(3),
        c[4] * dt.powi(4),
    ];
    let tol = 128.0 * EPS * b.iter().map(|b| b.abs()).sum::<f64>().max(TINY);
    let leaves =
        b[0] < -tol || (b[0].abs() <= tol && (b[1] < -tol || (b[1].abs() <= tol && b[2] < -tol)));
    if r[2] >= start && r[2] <= stop && (c[0] > zero || (c[0] >= -zero && !leaves)) {
        return 0.0;
    }
    let at = |i: usize, t: f64| r[i] + v[i] * t + 0.5 * a[i] * t * t;
    let mut first = f64::INFINITY;
    for t in radial {
        let starts_on_wall = t <= 64.0 * EPS * dt.abs().max(TINY) && leaves;
        if t.is_finite() && !starts_on_wall && at(2, t) >= start && at(2, t) <= stop {
            first = first.min(t);
        }
    }
    for plane in [start, stop] {
        for t in quadratic_roots(r[2] - plane, v[2], 0.5 * a[2]) {
            let t = in_window(t, dt);
            if t.is_finite() && at(0, t).powi(2) + at(1, t).powi(2) >= limit - zero {
                first = first.min(t);
            }
        }
    }
    first
}

#[allow(clippy::too_many_arguments)]
fn plates(
    r: [f64; 3],
    v: [f64; 3],
    a: [f64; 3],
    start: f64,
    stop: f64,
    half_width: f64,
    half_gap: f64,
    dt: f64,
) -> f64 {
    if r[1].abs() <= half_width && r[2] >= start && r[2] <= stop && r[0].abs() >= half_gap {
        return 0.0;
    }
    let tol = |i: usize, size: f64| {
        64.0 * EPS * (r[i].abs() + size + v[i].abs() * dt + 0.5 * a[i].abs() * dt * dt)
    };
    let (tx, ty) = (tol(0, half_gap), tol(1, half_width));
    let tz = tol(2, start.abs() + stop.abs());
    let at = |i: usize, t: f64| r[i] + v[i] * t + 0.5 * a[i] * t * t;
    let mut first = f64::INFINITY;
    for (i, plane) in [
        (0, half_gap),
        (0, -half_gap),
        (1, -half_width),
        (1, half_width),
        (2, start),
        (2, stop),
    ] {
        for t in quadratic_roots(r[i] - plane, v[i], 0.5 * a[i]) {
            let t = in_window(t, dt);
            if t.is_finite()
                && at(1, t).abs() <= half_width + ty
                && at(2, t) >= start - tz
                && at(2, t) <= stop + tz
                && at(0, t).abs() >= half_gap - tx
            {
                first = first.min(t);
            }
        }
    }
    first
}

/// How a time within a step depends on the parameters
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Moment {
    Start,
    /// A share of the duration
    Share(f64),
    /// Where a local coordinate passes a plane at `sign` times a parameter, which
    /// is counted from the start of the volume's parameters
    Plane {
        axis: usize,
        parameter: usize,
        sign: f64,
    },
    /// Where the radius is stationary, so that its gradient does not matter
    Extremum,
}

/// Smallest clearance along a step under constant acceleration
#[derive(Clone, Copy, Debug)]
pub struct Closest {
    pub margin: f64,
    pub time: f64,
    /// The time is the mean of these two
    pub from: [(Moment, f64); 2],
}

/// Parameters of a volume, after its frame
pub const START: usize = 12;
const STOP: usize = 13;
const WIDTH: usize = 14;
const GAP: usize = 15;

pub fn closest(volume: &Volume, s: &State, a: &[f64; 3], dt: f64) -> Closest {
    let r = volume.frame.local(s);
    let v = volume.frame.turn([s[3], s[4], s[5]]);
    let a = volume.frame.turn(*a);
    let at = |i: usize, t: f64| r[i] + v[i] * t + 0.5 * a[i] * t * t;
    let mut best = Closest {
        margin: 1.0e6,
        time: 0.0,
        from: [(Moment::Start, 0.0); 2],
    };
    let plane = |axis: usize, value: f64| {
        quadratic_roots(r[axis] - value, v[axis], 0.5 * a[axis]).map(|t| in_window(t, dt))
    };
    match volume.shape {
        Shape::Bore { radius } => {
            let mut largest = f64::NEG_INFINITY;
            let mut offer = |t: f64, on_boundary: bool, moment: Moment| {
                let z = at(2, t);
                if t.is_finite() && (on_boundary || (z >= volume.start && z <= volume.stop)) {
                    let squared = at(0, t).powi(2) + at(1, t).powi(2);
                    if squared > largest {
                        largest = squared;
                        best = Closest {
                            margin: radius - squared.sqrt(),
                            time: t,
                            from: [(moment, t); 2],
                        };
                    }
                }
            };
            offer(0.0, false, Moment::Start);
            offer(dt, false, Moment::Share(1.0));
            let d = [
                2.0 * (r[0] * v[0] + r[1] * v[1]),
                2.0 * (v[0] * v[0] + v[1] * v[1] + r[0] * a[0] + r[1] * a[1]),
                3.0 * (v[0] * a[0] + v[1] * a[1]),
                a[0] * a[0] + a[1] * a[1],
            ];
            let inner = quadratic_roots(d[1], 2.0 * d[2], 3.0 * d[3]).map(|t| in_window(t, dt));
            for t in bracketed_roots(&d, [inner[0], inner[1], dt], dt, roundoff(&d, dt)) {
                offer(t, false, Moment::Extremum);
            }
            for (parameter, value) in [(START, volume.start), (STOP, volume.stop)] {
                for t in plane(2, value) {
                    // On the span by construction, whatever the rounding of z
                    offer(
                        t,
                        true,
                        Moment::Plane {
                            axis: 2,
                            parameter,
                            sign: 1.0,
                        },
                    );
                }
            }
            if [v[0], v[1], a[0], a[1]] == [0.0; 4] {
                // The radius does not change, whatever the time
                best.time = 0.0;
                best.from = [(Moment::Start, 0.0); 2];
            }
        }
        Shape::Plates {
            half_width,
            half_gap,
        } => {
            let mut times = [(Moment::Share(1.0), dt); 14];
            times[0] = (Moment::Start, 0.0);
            let planes = [
                (0, GAP, 1.0, half_gap),
                (0, GAP, -1.0, half_gap),
                (1, WIDTH, -1.0, half_width),
                (1, WIDTH, 1.0, half_width),
                (2, START, 1.0, volume.start),
                (2, STOP, 1.0, volume.stop),
            ];
            for (i, (axis, parameter, sign, value)) in planes.into_iter().enumerate() {
                for (j, t) in plane(axis, sign * value).into_iter().enumerate() {
                    if t.is_finite() {
                        let moment = Moment::Plane {
                            axis,
                            parameter,
                            sign,
                        };
                        times[2 + 2 * i + j] = (moment, t);
                    }
                }
            }
            times.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut offer = |from: [(Moment, f64); 2]| {
                let time = 0.5 * (from[0].1 + from[1].1);
                let margin = volume.margin_local([at(0, time), at(1, time), at(2, time)]);
                if margin < best.margin {
                    best = Closest { margin, time, from };
                }
            };
            for time in times {
                offer([time; 2]);
            }
            for pair in times.windows(2) {
                offer([pair[0], pair[1]]);
            }
            for i in 0..17 {
                let share = i as f64 / 16.0;
                offer([(Moment::Share(share), share * dt); 2]);
            }
        }
    }
    best
}
