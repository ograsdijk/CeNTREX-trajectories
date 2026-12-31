//! Built-in forces, evaluated for `L` particles at a time.

use crate::geometry::{Frame, Volume};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Particles per block. The compiler turns loops over a block into SIMD code.
pub const L: usize = 8;
pub type V = [f64; L];

#[inline(always)]
pub fn lanes(f: impl Fn(usize) -> f64) -> V {
    let mut out = [0.0; L];
    for l in 0..L {
        out[l] = f(l);
    }
    out
}

/// `exp` with an error of about one unit in the last place. Written without
/// calls or branches, so that a block is evaluated with SIMD instructions.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const SHIFT: f64 = 6755399441055744.0; // 1.5 * 2^52
    let x = x.clamp(-708.0, 709.0);
    let shifted = x * std::f64::consts::LOG2_E + SHIFT;
    let k = shifted - SHIFT;
    let r = (x - k * 6.931_471_803_691_238e-1) - k * 1.908_214_929_270_587_7e-10;
    let mut p = 1.0 / 6227020800.0;
    for c in [
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    // The low bits of `shifted` hold k
    p * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

pub struct Richards {
    pub c1: f64,
    pub c2: f64,
    pub y0: f64,
    pub dy: f64,
    pub q: f64,
    pub b: f64,
    pub nu: f64,
}

/// `v.map(f)` that is always inlined, so that `f` uses the caller's instructions
#[inline(always)]
pub fn each<T: Copy, U: Copy + Default, const N: usize>(v: [T; N], f: impl Fn(T) -> U) -> [U; N] {
    let mut out = [U::default(); N];
    for i in 0..N {
        out[i] = f(v[i]);
    }
    out
}

impl Richards {
    /// Level, slope and curvature at a distance from one end
    #[inline(always)]
    fn edge(&self, distance: V) -> (V, V, V) {
        let mut u = lanes(|l| exp(-self.b * distance[l]));
        for l in 0..L {
            u[l] *= self.q;
        }
        let level = if self.nu == 1.0 {
            lanes(|l| 1.0 / (1.0 + u[l]))
        } else {
            lanes(|l| (1.0 + u[l]).powf(-1.0 / self.nu))
        };
        let slope = lanes(|l| u[l] * level[l] / (1.0 + u[l]));
        let curvature = lanes(|l| slope[l] / (1.0 + u[l]) * (u[l] / self.nu - 1.0));
        (level, slope, curvature)
    }

    /// Profile with its first and second derivatives.
    #[inline(always)]
    fn eval(&self, z: &V) -> (V, V, V) {
        let first = self.edge(lanes(|l| z[l] - self.c1));
        let second = self.edge(lanes(|l| self.c2 - z[l]));
        let rate = self.dy * self.b / self.nu;
        (
            lanes(|l| self.y0 + self.dy * (first.0[l] + second.0[l] - 1.0)),
            lanes(|l| rate * (first.1[l] - second.1[l])),
            lanes(|l| rate * self.b * (first.2[l] + second.2[l])),
        )
    }
}

#[derive(PartialEq, Clone, Copy)]
pub enum Model {
    Fast,
    Full,
    FullPotential,
}

pub struct Polynomial {
    pub nx: usize,
    pub ny: usize,
    pub c: Vec<f64>,
    pub profile: Option<Richards>,
    pub model: Model,
}

pub enum Kind {
    Constant([f64; 3]),
    Harmonic {
        omega2: [f64; 3],
        center: [f64; 3],
    },
    /// Transverse force `matrix * (r - center)`
    Linear {
        matrix: [f64; 4],
        center: [f64; 2],
    },
    /// `gradient * |r|^(order - 3) * r`
    Multipole {
        gradient: f64,
        power: f64,
        center: [f64; 2],
    },
    /// Ideal quadrupole; `scale` times the voltage is the field gradient
    Quadrupole {
        scale: f64,
    },
    Polynomial(Polynomial),
}

pub struct Force {
    pub kind: Kind,
    pub frame: Frame,
    /// Derivative of the Stark energy over the mass, by power of the field
    pub slopes: Vec<f64>,
    /// One value, or one per source particle
    voltage: Vec<f64>,
    /// The force acts only inside this volume
    pub region: Option<Volume>,
    /// Index of its first parameter, for gradients
    pub base: usize,
    /// Index among the per-particle parameters if every particle has a voltage
    pub own_voltage: Option<usize>,
}

impl Polynomial {
    /// Value and derivatives x, y, xx, xy, yy, by Horner's scheme.
    #[inline(always)]
    fn eval(&self, x: &V, y: &V) -> [V; 6] {
        let mut o = [[0.0; L]; 6];
        for i in (0..self.nx).rev() {
            let row = &self.c[i * self.ny..(i + 1) * self.ny];
            let (mut p, mut p1, mut p2) = ([0.0; L], [0.0; L], [0.0; L]);
            for &c in row.iter().rev() {
                for l in 0..L {
                    p2[l] = p2[l] * y[l] + p1[l];
                    p1[l] = p1[l] * y[l] + p[l];
                    p[l] = p[l] * y[l] + c;
                }
            }
            for l in 0..L {
                o[3][l] = o[3][l] * x[l] + o[1][l];
                o[1][l] = o[1][l] * x[l] + o[0][l];
                o[0][l] = o[0][l] * x[l] + p[l];
                o[4][l] = o[4][l] * x[l] + o[2][l];
                o[2][l] = o[2][l] * x[l] + p1[l];
                o[5][l] = o[5][l] * x[l] + p2[l];
            }
        }
        for l in 0..L {
            o[3][l] *= 2.0;
            o[5][l] *= 2.0;
        }
        o
    }
}

impl Force {
    #[inline(always)]
    pub fn volts(&self, rows: &[u32; L]) -> V {
        if self.voltage.len() == 1 {
            [self.voltage[0]; L]
        } else {
            lanes(|l| self.voltage[rows[l] as usize])
        }
    }

    #[inline(always)]
    fn slope(&self, field: &V) -> V {
        let mut out = [0.0; L];
        for &c in self.slopes.iter().rev() {
            for l in 0..L {
                out[l] = out[l] * field[l] + c;
            }
        }
        out
    }

    /// Add the acceleration of a block to `a`.
    #[inline(always)]
    pub fn add(&self, s: &[V; 6], rows: &[u32; L], a: &mut [V; 3]) {
        let mut own = [[0.0; L]; 3];
        match &self.kind {
            Kind::Constant(value) => own = [[value[0]; L], [value[1]; L], [value[2]; L]],
            Kind::Harmonic { omega2, center } => {
                for i in 0..3 {
                    own[i] = lanes(|l| -omega2[i] * (s[i][l] - center[i]));
                }
            }
            Kind::Linear { matrix: m, center } => {
                own[0] = lanes(|l| m[0] * (s[0][l] - center[0]) + m[1] * (s[1][l] - center[1]));
                own[1] = lanes(|l| m[2] * (s[0][l] - center[0]) + m[3] * (s[1][l] - center[1]));
            }
            Kind::Multipole {
                gradient,
                power,
                center,
            } => {
                let g = lanes(|l| {
                    let (x, y) = (s[0][l] - center[0], s[1][l] - center[1]);
                    let squared = x * x + y * y;
                    if squared > 0.0 {
                        gradient * squared.powf(*power)
                    } else {
                        0.0
                    }
                });
                own[0] = lanes(|l| g[l] * (s[0][l] - center[0]));
                own[1] = lanes(|l| g[l] * (s[1][l] - center[1]));
            }
            Kind::Quadrupole { scale } => {
                let [x, y, _] = self.frame.local_block(s);
                let volts = self.volts(rows);
                let gradient = lanes(|l| scale * volts[l].abs());
                let radius = lanes(|l| (x[l] * x[l] + y[l] * y[l]).sqrt());
                let slope = self.slope(&lanes(|l| gradient[l] * radius[l]));
                let factor = lanes(|l| {
                    -slope[l] * gradient[l] / if radius[l] > 0.0 { radius[l] } else { 1.0 }
                });
                own = self.frame.lab_block(&[
                    lanes(|l| factor[l] * x[l]),
                    lanes(|l| factor[l] * y[l]),
                    [0.0; L],
                ]);
            }
            Kind::Polynomial(lens) => {
                let [x, y, z] = self.frame.local_block(s);
                let volts = self.volts(rows);
                let p = lens.eval(&x, &y);
                let (pz, pz1, pz2) = match &lens.profile {
                    Some(profile) => profile.eval(&z),
                    None => ([1.0; L], [0.0; L], [0.0; L]),
                };
                // Gradient of the potential, and field times its derivatives
                let (mut field, mut force) = ([0.0; L], [[0.0; L]; 3]);
                let axial = if lens.model == Model::Fast { 0.0 } else { 1.0 };
                let second = if lens.model == Model::FullPotential {
                    1.0
                } else {
                    0.0
                };
                for l in 0..L {
                    let v = volts[l];
                    let (gx, gy) = (v * pz[l] * p[1][l], v * pz[l] * p[2][l]);
                    let slope_z = axial * v * pz1[l];
                    let (gz, gzx, gzy) = (slope_z * p[0][l], slope_z * p[1][l], slope_z * p[2][l]);
                    let (gxx, gxy, gyy) = (
                        v * pz[l] * p[3][l],
                        v * pz[l] * p[4][l],
                        v * pz[l] * p[5][l],
                    );
                    let gzz = second * v * pz2[l] * p[0][l];
                    field[l] = (gx * gx + gy * gy + gz * gz).sqrt();
                    force[0][l] = gx * gxx + gy * gxy + gz * gzx;
                    force[1][l] = gx * gxy + gy * gyy + gz * gzy;
                    force[2][l] = gx * gzx + gy * gzy + gz * gzz;
                }
                let slope = self.slope(&field);
                let factor = lanes(|l| -slope[l] / if field[l] > 1e-15 { field[l] } else { 1.0 });
                for axis in &mut force {
                    for l in 0..L {
                        axis[l] *= factor[l];
                    }
                }
                own = self.frame.lab_block(&force);
            }
        }
        if let Some(region) = &self.region {
            let inside = region.inside_block(s);
            for axis in 0..3 {
                for l in 0..L {
                    a[axis][l] += if inside[l] { own[axis][l] } else { 0.0 };
                }
            }
        } else {
            for axis in 0..3 {
                for l in 0..L {
                    a[axis][l] += own[axis][l];
                }
            }
        }
    }

    pub fn constant(&self) -> Option<[f64; 3]> {
        match (&self.kind, &self.region) {
            (Kind::Constant(value), None) => Some(*value),
            _ => None,
        }
    }
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing {key}")))?
        .extract::<T>()
        .map_err(Into::into)
}

/// A value that only runs with gradients have
pub fn optional<'py, T: FromPyObjectOwned<'py>>(
    d: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    d.get_item(key)?
        .map(|value| value.extract::<T>().map_err(Into::into))
        .transpose()
}

pub fn parse_force(d: &Bound<'_, PyDict>, particles: usize) -> PyResult<Force> {
    let kind: String = get(d, "kind")?;
    let kind = match kind.as_str() {
        "constant" => Kind::Constant(get(d, "vector")?),
        "harmonic" => Kind::Harmonic {
            omega2: get(d, "omega2")?,
            center: get(d, "center")?,
        },
        "linear" => Kind::Linear {
            matrix: get(d, "matrix")?,
            center: get(d, "center")?,
        },
        "multipole" => Kind::Multipole {
            gradient: get(d, "gradient")?,
            power: get(d, "power")?,
            center: get(d, "center")?,
        },
        "quadrupole" => Kind::Quadrupole {
            scale: get(d, "scale")?,
        },
        "polynomial" => {
            let (nx, ny): (usize, usize) = get(d, "shape")?;
            let c: Vec<f64> = get(d, "coefficients")?;
            if c.len() != nx * ny || nx == 0 || ny == 0 {
                return Err(PyValueError::new_err(
                    "wrong number of polynomial coefficients",
                ));
            }
            let profile: Option<[f64; 7]> = get(d, "profile")?;
            let model: String = get(d, "model")?;
            Kind::Polynomial(Polynomial {
                nx,
                ny,
                c,
                profile: profile.map(|[c1, c2, y0, dy, q, b, nu]| Richards {
                    c1,
                    c2,
                    y0,
                    dy,
                    q,
                    b,
                    nu,
                }),
                model: match model.as_str() {
                    "fast" => Model::Fast,
                    "full" => Model::Full,
                    "full_potential" => Model::FullPotential,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown force model {other}"
                        )))
                    }
                },
            })
        }
        other => return Err(PyValueError::new_err(format!("unknown force {other}"))),
    };
    let electric = matches!(kind, Kind::Quadrupole { .. } | Kind::Polynomial(_));
    let (frame, slopes, voltage) = if electric {
        (
            get(d, "frame")?,
            get(d, "slopes")?,
            get::<Vec<f64>>(d, "voltage")?,
        )
    } else {
        (Frame::default(), vec![], vec![0.0])
    };
    if voltage.len() != 1 && voltage.len() != particles {
        return Err(PyValueError::new_err(
            "voltage must have one value or one per particle",
        ));
    }
    let region = match d.get_item("region")? {
        Some(value) => Some(Volume::parse(&value.cast_into::<PyDict>()?)?),
        None => None,
    };
    Ok(Force {
        kind,
        frame,
        slopes,
        voltage,
        region,
        base: optional(d, "base")?.unwrap_or(0),
        own_voltage: optional(d, "own_voltage")?,
    })
}

#[cfg(test)]
mod tests {
    use super::exp;

    #[test]
    fn exp_matches_the_standard_library() {
        for i in -70_000..70_000 {
            let x = i as f64 * 0.01 + 0.001234;
            assert!((exp(x) / x.exp() - 1.0).abs() < 4.5e-16, "{x}");
        }
        assert!(exp(-1e4) < 1e-300 && exp(1e4).is_finite());
    }
}
