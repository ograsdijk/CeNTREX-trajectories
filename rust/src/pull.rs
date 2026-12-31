//! Derivatives of the forces, in reverse mode.
//!
//! For an acceleration `a(position, parameters)` and a given `w`, these
//! functions add the derivatives of `w . a` to the position's and the
//! parameters' gradients. A force's parameters lie behind each other from
//! `Force::base` on, in the order of `LAYOUT` in `_rust_backend.py`.

use crate::forces::{each, lanes, Force, Kind, Model, Polynomial, Richards, L, V};
use crate::geometry::Frame;

const O: V = [0.0; L];

/// Gradients that a block of particles collects
pub struct Gradient<'a> {
    /// By global parameter, summed over particles
    pub shared: &'a mut [f64],
    /// By per-particle parameter
    pub own: &'a mut [V],
    /// Which global parameters matter
    pub needed: &'a [bool],
}

impl Gradient<'_> {
    #[inline(always)]
    pub fn add(&mut self, index: usize, value: &V) {
        self.shared[index] += value.iter().sum::<f64>();
    }

    fn wants(&self, from: usize, count: usize) -> bool {
        self.needed[from..from + count].contains(&true)
    }
}

/// Number of parameters of a frame
pub const FRAME: usize = 12;

impl Richards {
    /// Profile with three derivatives
    #[inline(always)]
    fn eval3(&self, z: &V) -> [V; 4] {
        let (first, second) = (
            self.end(&lanes(|l| z[l] - self.c1)),
            self.end(&lanes(|l| self.c2 - z[l])),
        );
        let rate = self.dy * self.b / self.nu;
        let b = self.b;
        [
            lanes(|l| self.y0 + self.dy * (first[1][l] + second[1][l] - 1.0)),
            lanes(|l| rate * (first[2][l] - second[2][l])),
            lanes(|l| rate * b * (first[3][l] + second[3][l])),
            lanes(|l| rate * b * b * (first[4][l] - second[4][l])),
        ]
    }

    /// `u` at one end, the level and its successive derivatives by `-log u`,
    /// without the factor `1 / nu`
    #[inline(always)]
    fn end(&self, distance: &V) -> [V; 5] {
        let nu = self.nu;
        let u = lanes(|l| self.q * crate::forces::exp(-self.b * distance[l]));
        let level = if nu == 1.0 {
            lanes(|l| 1.0 / (1.0 + u[l]))
        } else {
            lanes(|l| (1.0 + u[l]).powf(-1.0 / nu))
        };
        let part = lanes(|l| u[l] / (1.0 + u[l]));
        let slope = lanes(|l| level[l] * part[l]);
        let g = lanes(|l| (u[l] / nu - 1.0) / (1.0 + u[l]));
        let third = lanes(|l| slope[l] * (g[l] * g[l] - (1.0 / nu + 1.0) * part[l] / (1.0 + u[l])));
        [u, level, slope, lanes(|l| slope[l] * g[l]), third]
    }

    /// Gradient of `b . (value, first, second derivative)` by the parameters
    /// c1, c2, y0, dy, q, b and nu
    #[inline(always)]
    fn pull(&self, z: &V, cot: &[V; 3], by_nu: bool) -> [V; 7] {
        let (dy, q, b, nu) = (self.dy, self.q, self.b, self.nu);
        let rate = dy * b / nu;
        let mut g = [O; 7];
        g[2] = cot[0];
        for (sign, center) in [(1.0, self.c1), (-1.0, self.c2)] {
            let s = lanes(|l| sign * (z[l] - center));
            let [u, level, slope, curvature, third] = self.end(&s);
            for l in 0..L {
                let (cl, cs, cc) = (
                    cot[0][l] * dy,
                    cot[1][l] * sign * rate,
                    cot[2][l] * rate * b,
                );
                let by_log_u = -(cl * slope[l] / nu + cs * curvature[l] + cc * third[l]);
                let center = if sign > 0.0 { 0 } else { 1 };
                g[center][l] += sign * b * by_log_u;
                g[3][l] += cot[0][l] * (level[l] - 0.5)
                    + b / nu * (cot[1][l] * sign * slope[l] + cot[2][l] * b * curvature[l]);
                g[4][l] += by_log_u / q;
                g[5][l] += -s[l] * by_log_u
                    + dy / nu * (cot[1][l] * sign * slope[l] + 2.0 * b * cot[2][l] * curvature[l]);
            }
            if !by_nu {
                continue;
            }
            for l in 0..L {
                let (cl, cs, cc) = (
                    cot[0][l] * dy,
                    cot[1][l] * sign * rate,
                    cot[2][l] * rate * b,
                );
                let log = u[l].ln_1p() / (nu * nu);
                g[6][l] += log * (cl * level[l] + cs * slope[l] + cc * curvature[l])
                    - cc * slope[l] * u[l] / (1.0 + u[l]) / (nu * nu)
                    - (cs * slope[l] + cc * curvature[l]) / nu;
            }
        }
        g
    }
}

impl Polynomial {
    /// `out[a][b]` is the derivative `a` times by x and `b` times by y, a + b < 4
    #[inline(always)]
    fn eval3(&self, x: &V, y: &V) -> [[V; 4]; 4] {
        let mut o = [[O; 4]; 4];
        for i in (0..self.nx).rev() {
            let mut p = [O; 4];
            for &c in self.c[i * self.ny..(i + 1) * self.ny].iter().rev() {
                for b in (1..4).rev() {
                    for l in 0..L {
                        p[b][l] = p[b][l] * y[l] + p[b - 1][l];
                    }
                }
                for l in 0..L {
                    p[0][l] = p[0][l] * y[l] + c;
                }
            }
            for b in 0..4 {
                for a in (1..4 - b).rev() {
                    for l in 0..L {
                        o[a][b][l] = o[a][b][l] * x[l] + o[a - 1][b][l];
                    }
                }
                for l in 0..L {
                    o[0][b][l] = o[0][b][l] * x[l] + p[b][l];
                }
            }
        }
        const FACTORIAL: [f64; 4] = [1.0, 1.0, 2.0, 6.0];
        for a in 0..4 {
            for b in 0..4 - a {
                for l in 0..L {
                    o[a][b][l] *= FACTORIAL[a] * FACTORIAL[b];
                }
            }
        }
        o
    }

    /// Gradient by the coefficients, given cotangents of the value and the
    /// derivatives x, y, xx, xy, yy
    #[inline(always)]
    fn pull(&self, x: &V, y: &V, cot: &[V; 6], base: usize, gradient: &mut Gradient) {
        // Powers with their first and second derivatives
        let powers = |v: &V, n: usize| -> Vec<[V; 3]> {
            let mut p = vec![[1.0; L]; n];
            for i in 1..n {
                p[i] = lanes(|l| p[i - 1][l] * v[l]);
            }
            (0..n)
                .map(|i| {
                    let f = i as f64;
                    let first = if i > 0 { lanes(|l| f * p[i - 1][l]) } else { O };
                    let second = if i > 1 {
                        lanes(|l| f * (f - 1.0) * p[i - 2][l])
                    } else {
                        O
                    };
                    [p[i], first, second]
                })
                .collect()
        };
        let (px, py) = (powers(x, self.nx), powers(y, self.ny));
        for (i, [x0, x1, x2]) in px.iter().enumerate() {
            let by_y = [
                lanes(|l| cot[0][l] * x0[l] + cot[1][l] * x1[l] + cot[3][l] * x2[l]),
                lanes(|l| cot[2][l] * x0[l] + cot[4][l] * x1[l]),
                lanes(|l| cot[5][l] * x0[l]),
            ];
            for (j, [y0, y1, y2]) in py.iter().enumerate() {
                let term = lanes(|l| by_y[0][l] * y0[l] + by_y[1][l] * y1[l] + by_y[2][l] * y2[l]);
                gradient.add(base + i * self.ny + j, &term);
            }
        }
    }
}

impl Frame {
    #[inline(always)]
    pub fn turn_block(&self, v: &[V; 3]) -> [V; 3] {
        let m = &self.m;
        let row = |r: usize| lanes(|l| m[r][0] * v[0][l] + m[r][1] * v[1][l] + m[r][2] * v[2][l]);
        [row(0), row(1), row(2)]
    }
}

impl Force {
    /// Add `w . da` to `r` (by position) and `gradient`, and the acceleration to `a`.
    #[inline(always)]
    pub fn pull(
        &self,
        s: &[V; 6],
        rows: &[u32; L],
        w: &[V; 3],
        a: &mut [V; 3],
        r: &mut [V; 3],
        gradient: &mut Gradient,
    ) {
        let base = self.base;
        match &self.kind {
            Kind::Constant(value) => {
                for i in 0..3 {
                    for l in 0..L {
                        a[i][l] += value[i];
                    }
                    gradient.add(base + i, &w[i]);
                }
            }
            Kind::Harmonic { omega2, center } => {
                for i in 0..3 {
                    let x = lanes(|l| s[i][l] - center[i]);
                    for l in 0..L {
                        a[i][l] -= omega2[i] * x[l];
                        r[i][l] -= omega2[i] * w[i][l];
                    }
                    gradient.add(base + i, &lanes(|l| -w[i][l] * x[l]));
                    gradient.add(base + 3 + i, &lanes(|l| omega2[i] * w[i][l]));
                }
            }
            Kind::Linear { matrix: m, center } => {
                let p = each([0, 1], |i| lanes(|l| s[i][l] - center[i]));
                for i in 0..2 {
                    for j in 0..2 {
                        let c = m[2 * i + j];
                        for l in 0..L {
                            a[i][l] += c * p[j][l];
                            r[j][l] += c * w[i][l];
                        }
                        gradient.add(base + 2 * i + j, &lanes(|l| w[i][l] * p[j][l]));
                        gradient.add(base + 4 + j, &lanes(|l| -c * w[i][l]));
                    }
                }
            }
            Kind::Multipole {
                gradient: strength,
                power,
                center,
            } => {
                let p = each([0, 1], |i| lanes(|l| s[i][l] - center[i]));
                let squared = lanes(|l| p[0][l] * p[0][l] + p[1][l] * p[1][l]);
                let unit = lanes(|l| {
                    if squared[l] > 0.0 {
                        squared[l].powf(*power)
                    } else {
                        0.0
                    }
                });
                let wp = lanes(|l| w[0][l] * p[0][l] + w[1][l] * p[1][l]);
                for i in 0..2 {
                    let own = lanes(|l| {
                        let radial = if squared[l] > 0.0 {
                            2.0 * power * unit[l] / squared[l]
                        } else {
                            0.0
                        };
                        strength * (unit[l] * w[i][l] + wp[l] * radial * p[i][l])
                    });
                    for l in 0..L {
                        a[i][l] += strength * unit[l] * p[i][l];
                        r[i][l] += own[l];
                    }
                    gradient.add(base + 1 + i, &lanes(|l| -own[l]));
                }
                gradient.add(base, &lanes(|l| wp[l] * unit[l]));
            }
            Kind::Quadrupole { .. } | Kind::Polynomial(_) => {
                self.pull_electric(s, rows, w, a, r, gradient)
            }
        }
    }

    /// dU/dE / m and its derivative by the field
    #[inline(always)]
    fn slope2(&self, field: &V) -> (V, V) {
        let (mut value, mut first) = (O, O);
        for &c in self.slopes.iter().rev() {
            for l in 0..L {
                first[l] = first[l] * field[l] + value[l];
                value[l] = value[l] * field[l] + c;
            }
        }
        (value, first)
    }

    /// Gradient by the Stark coefficients, given the cotangent of the slope
    #[inline(always)]
    fn pull_slopes(&self, field: &V, cot: &V, base: usize, gradient: &mut Gradient) {
        if gradient.wants(base, self.slopes.len()) {
            let mut term = *cot;
            for i in 0..self.slopes.len() {
                gradient.add(base + i, &term);
                term = lanes(|l| term[l] * field[l]);
            }
        }
    }

    #[inline(always)]
    fn pull_electric(
        &self,
        s: &[V; 6],
        rows: &[u32; L],
        w: &[V; 3],
        a: &mut [V; 3],
        r: &mut [V; 3],
        gradient: &mut Gradient,
    ) {
        let inside = match &self.region {
            Some(region) => region.inside_block(s),
            None => [true; L],
        };
        // Outside its region the field may be out of range. Use the axis there.
        let keep = |v: V, other: f64| lanes(|l| if inside[l] { v[l] } else { other });
        let p = each(self.frame.local_block(s), |v| keep(v, 0.0));
        let turned = each(self.frame.turn_block(w), |v| keep(v, 0.0));
        let volts = self.volts(rows);
        let base = self.base + FRAME;
        let (own, back, by_voltage, after);
        match &self.kind {
            Kind::Polynomial(lens) => {
                let slopes = base + lens.c.len() + if lens.profile.is_some() { 7 } else { 0 };
                (own, back, by_voltage) =
                    self.pull_polynomial(lens, &p, &turned, &volts, base, slopes, gradient);
                after = slopes + self.slopes.len();
            }
            Kind::Quadrupole { scale } => {
                (own, back, by_voltage) =
                    self.pull_quadrupole(*scale, &p, &turned, &volts, base, gradient);
                after = base + 1 + self.slopes.len();
            }
            _ => unreachable!(),
        }
        match self.own_voltage {
            Some(slot) => {
                for l in 0..L {
                    gradient.own[slot][l] += by_voltage[l];
                }
            }
            None => gradient.add(after, &by_voltage),
        }
        let own = each(own, |v| keep(v, 0.0));
        let (lab, position) = (self.frame.lab_block(&own), self.frame.lab_block(&back));
        for i in 0..3 {
            for l in 0..L {
                a[i][l] += lab[i][l];
                r[i][l] += position[i][l];
            }
        }
        if gradient.wants(self.base, FRAME) {
            for j in 0..3 {
                for i in 0..3 {
                    let term = lanes(|l| {
                        back[i][l] * (s[j][l] - self.frame.origin[j])
                            + if inside[l] { w[j][l] } else { 0.0 } * own[i][l]
                    });
                    gradient.add(self.base + 3 * i + j, &term);
                }
                gradient.add(self.base + 9 + j, &lanes(|l| -position[j][l]));
            }
        }
    }

    #[inline(always)]
    fn pull_quadrupole(
        &self,
        scale: f64,
        [x, y, _]: &[V; 3],
        w: &[V; 3],
        volts: &V,
        base: usize,
        gradient: &mut Gradient,
    ) -> ([V; 3], [V; 3], V) {
        let g = lanes(|l| scale * volts[l].abs());
        let radius = lanes(|l| (x[l] * x[l] + y[l] * y[l]).sqrt());
        let inverse = lanes(|l| {
            if radius[l] > 0.0 {
                1.0 / radius[l]
            } else {
                1.0
            }
        });
        let field = lanes(|l| g[l] * radius[l]);
        let (slope, second) = self.slope2(&field);
        let factor = lanes(|l| -slope[l] * g[l] * inverse[l]);
        let wp = lanes(|l| w[0][l] * x[l] + w[1][l] * y[l]);
        // d(factor)/d(radius) / radius
        let radial = lanes(|l| {
            if radius[l] > 0.0 {
                -g[l] * (second[l] * g[l] - slope[l] * inverse[l]) * inverse[l] * inverse[l]
            } else {
                0.0
            }
        });
        let by_g = lanes(|l| -wp[l] * (second[l] * g[l] + slope[l] * inverse[l]));
        gradient.add(base, &lanes(|l| by_g[l] * volts[l].abs()));
        let by_slope = lanes(|l| -wp[l] * g[l] * inverse[l]);
        self.pull_slopes(&field, &by_slope, base + 1, gradient);
        (
            [lanes(|l| factor[l] * x[l]), lanes(|l| factor[l] * y[l]), O],
            [
                lanes(|l| factor[l] * w[0][l] + wp[l] * radial[l] * x[l]),
                lanes(|l| factor[l] * w[1][l] + wp[l] * radial[l] * y[l]),
                O,
            ],
            lanes(|l| by_g[l] * if volts[l] < 0.0 { -scale } else { scale }),
        )
    }

    /// The acceleration is `-k H g` with the gradient `g` and Hessian `H` of the
    /// potential `V P(x, y) Z(z)`, and `k = U'(|g|) / (m |g|)`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pull_polynomial(
        &self,
        lens: &Polynomial,
        [x, y, z]: &[V; 3],
        w: &[V; 3],
        v: &V,
        base: usize,
        slopes: usize,
        gradient: &mut Gradient,
    ) -> ([V; 3], [V; 3], V) {
        let p = lens.eval3(x, y);
        let pz = match &lens.profile {
            Some(profile) => profile.eval3(z),
            None => [[1.0; L], O, O, O],
        };
        let axial = if lens.model == Model::Fast { 0.0 } else { 1.0 };
        let curved = if lens.model == Model::FullPotential {
            1.0
        } else {
            0.0
        };
        let (z0, z1, z2) = (
            lanes(|l| v[l] * pz[0][l]),
            lanes(|l| axial * v[l] * pz[1][l]),
            lanes(|l| curved * v[l] * pz[2][l]),
        );
        let times = |a: &V, b: &V| lanes(|l| a[l] * b[l]);
        let g = [
            times(&z0, &p[1][0]),
            times(&z0, &p[0][1]),
            times(&z1, &p[0][0]),
        ];
        let (xx, xy, yy) = (
            times(&z0, &p[2][0]),
            times(&z0, &p[1][1]),
            times(&z0, &p[0][2]),
        );
        let (xz, yz, zz) = (
            times(&z1, &p[1][0]),
            times(&z1, &p[0][1]),
            times(&z2, &p[0][0]),
        );
        let h = [[&xx, &xy, &xz], [&xy, &yy, &yz], [&xz, &yz, &zz]];
        let dot = |a: [&V; 3], b: &[V; 3]| {
            lanes(|l| a[0][l] * b[0][l] + a[1][l] * b[1][l] + a[2][l] * b[2][l])
        };
        let q = [dot(h[0], &g), dot(h[1], &g), dot(h[2], &g)];
        let u = [dot(h[0], w), dot(h[1], w), dot(h[2], w)];
        let wq = dot([&w[0], &w[1], &w[2]], &q);
        let field = lanes(|l| (g[0][l] * g[0][l] + g[1][l] * g[1][l] + g[2][l] * g[2][l]).sqrt());
        let (slope, second) = self.slope2(&field);
        let inverse = lanes(|l| {
            if field[l] > 1e-15 {
                1.0 / field[l]
            } else {
                1.0
            }
        });
        let k = lanes(|l| slope[l] * inverse[l]);
        // dk/dE / E
        let radial = lanes(|l| {
            if field[l] > 1e-15 {
                (second[l] - k[l]) * inverse[l] * inverse[l]
            } else {
                0.0
            }
        });
        let by_g = each([0, 1, 2], |i| {
            lanes(|l| -k[l] * u[i][l] - radial[l] * wq[l] * g[i][l])
        });
        let by_h = |i: usize, j: usize| {
            lanes(|l| {
                if i == j {
                    -k[l] * w[i][l] * g[i][l]
                } else {
                    -k[l] * (w[i][l] * g[j][l] + w[j][l] * g[i][l])
                }
            })
        };
        let (hxx, hxy, hyy) = (by_h(0, 0), by_h(0, 1), by_h(1, 1));
        let (hxz, hyz, hzz) = (by_h(0, 2), by_h(1, 2), by_h(2, 2));
        // Cotangents of the polynomial and its derivatives x, y, xx, xy, yy
        let cp = [
            lanes(|l| z1[l] * by_g[2][l] + z2[l] * hzz[l]),
            lanes(|l| z0[l] * by_g[0][l] + z1[l] * hxz[l]),
            lanes(|l| z0[l] * by_g[1][l] + z1[l] * hyz[l]),
            times(&z0, &hxx),
            times(&z0, &hxy),
            times(&z0, &hyy),
        ];
        // Cotangents of the voltage times the profile and its derivatives
        let cz = [
            lanes(|l| {
                p[1][0][l] * by_g[0][l]
                    + p[0][1][l] * by_g[1][l]
                    + p[2][0][l] * hxx[l]
                    + p[1][1][l] * hxy[l]
                    + p[0][2][l] * hyy[l]
            }),
            lanes(|l| {
                axial * (p[0][0][l] * by_g[2][l] + p[1][0][l] * hxz[l] + p[0][1][l] * hyz[l])
            }),
            lanes(|l| curved * p[0][0][l] * hzz[l]),
        ];
        let back = [
            lanes(|l| {
                cp[0][l] * p[1][0][l]
                    + cp[1][l] * p[2][0][l]
                    + cp[2][l] * p[1][1][l]
                    + cp[3][l] * p[3][0][l]
                    + cp[4][l] * p[2][1][l]
                    + cp[5][l] * p[1][2][l]
            }),
            lanes(|l| {
                cp[0][l] * p[0][1][l]
                    + cp[1][l] * p[1][1][l]
                    + cp[2][l] * p[0][2][l]
                    + cp[3][l] * p[2][1][l]
                    + cp[4][l] * p[1][2][l]
                    + cp[5][l] * p[0][3][l]
            }),
            lanes(|l| v[l] * (cz[0][l] * pz[1][l] + cz[1][l] * pz[2][l] + cz[2][l] * pz[3][l])),
        ];
        let by_voltage = lanes(|l| cz[0][l] * pz[0][l] + cz[1][l] * pz[1][l] + cz[2][l] * pz[2][l]);
        if gradient.wants(base, lens.c.len()) {
            lens.pull(x, y, &cp, base, gradient);
        }
        if let Some(profile) = &lens.profile {
            let from = base + lens.c.len();
            if gradient.wants(from, 7) {
                let terms =
                    profile.pull(z, &each(cz, |c| times(&c, v)), gradient.wants(from + 6, 1));
                for (i, term) in terms.iter().enumerate() {
                    gradient.add(from + i, term);
                }
            }
        }
        self.pull_slopes(&field, &lanes(|l| -wq[l] * inverse[l]), slopes, gradient);
        (each(q, |q| lanes(|l| -k[l] * q[l])), back, by_voltage)
    }
}
