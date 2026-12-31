//! Volumes and apertures. Mirrors `volume_geometry.py` and `assembly.py`.

use crate::forces::{lanes, optional, L, V};
use crate::pull::FRAME;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Position and velocity `[x, y, z, vx, vy, vz]`
pub type State = [f64; 6];
/// Margin where a volume has no wall
const CLEAR: f64 = 1.0e6;

fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing {key}")))
}

/// `local = m * (position - origin)`, with an orthogonal matrix
#[derive(Clone, Copy)]
pub struct Frame {
    pub m: [[f64; 3]; 3],
    pub origin: [f64; 3],
}

impl Default for Frame {
    fn default() -> Self {
        Frame {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            origin: [0.0; 3],
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Frame {
    type Error = PyErr;
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let (m, origin) = value.extract()?;
        Ok(Frame { m, origin })
    }
}

impl Frame {
    #[inline(always)]
    pub fn turn(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    #[inline(always)]
    pub fn local(&self, s: &State) -> [f64; 3] {
        let o = &self.origin;
        self.turn([s[0] - o[0], s[1] - o[1], s[2] - o[2]])
    }

    /// Turn a gradient by the local position into that by the lab position, and add
    /// that by the matrix and origin, which start at index `base`.
    pub fn pull(&self, s: &State, local: [f64; 3], base: usize, shared: &mut [f64]) -> [f64; 3] {
        let m = &self.m;
        std::array::from_fn(|j| {
            let lab = local[0] * m[0][j] + local[1] * m[1][j] + local[2] * m[2][j];
            for i in 0..3 {
                shared[base + 3 * i + j] += local[i] * (s[j] - self.origin[j]);
            }
            shared[base + 9 + j] -= lab;
            lab
        })
    }

    #[inline(always)]
    pub fn local_block(&self, s: &[V; 6]) -> [V; 3] {
        let (m, o) = (&self.m, &self.origin);
        let row = |r: usize| {
            lanes(|l| {
                m[r][0] * (s[0][l] - o[0]) + m[r][1] * (s[1][l] - o[1]) + m[r][2] * (s[2][l] - o[2])
            })
        };
        [row(0), row(1), row(2)]
    }

    #[inline(always)]
    pub fn lab_block(&self, v: &[V; 3]) -> [V; 3] {
        let m = &self.m;
        let row = |r: usize| lanes(|l| m[0][r] * v[0][l] + m[1][r] * v[1][l] + m[2][r] * v[2][l]);
        [row(0), row(1), row(2)]
    }
}

/// The sign, or zero at zero
fn sign(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x.signum()
    }
}

/// Share of `a` in the gradient of the larger of two numbers
fn share(a: f64, b: f64) -> f64 {
    if a > b {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

pub enum Shape {
    Bore {
        radius: f64,
    },
    /// Plates on both sides of the first local axis
    Plates {
        half_width: f64,
        half_gap: f64,
    },
}

pub struct Volume {
    pub frame: Frame,
    pub start: f64,
    pub stop: f64,
    pub shape: Shape,
    /// Whether to probe where a path crosses the edge planes
    pub edges: bool,
    /// Index of its first parameter, for gradients
    pub base: usize,
}

impl Volume {
    pub fn parse(d: &Bound<'_, PyDict>) -> PyResult<Volume> {
        let sizes: Vec<f64> = item(d, "sizes")?.extract()?;
        let shape = match sizes[..] {
            [radius] => Shape::Bore { radius },
            [half_width, half_gap] => Shape::Plates {
                half_width,
                half_gap,
            },
            _ => return Err(PyValueError::new_err("wrong number of volume sizes")),
        };
        Ok(Volume {
            frame: item(d, "frame")?.extract()?,
            start: item(d, "start")?.extract()?,
            stop: item(d, "stop")?.extract()?,
            shape,
            edges: item(d, "edges")?.extract()?,
            base: optional(d, "base")?.unwrap_or(0),
        })
    }

    /// Clearance in m, negative inside a wall.
    #[inline(always)]
    pub fn margin(&self, s: &State) -> f64 {
        self.margin_local(self.frame.local(s))
    }

    #[inline(always)]
    pub fn margin_local(&self, [x, y, z]: [f64; 3]) -> f64 {
        match self.shape {
            Shape::Bore { radius } => {
                if z >= self.start && z <= self.stop {
                    radius - (x * x + y * y).sqrt()
                } else {
                    CLEAR
                }
            }
            Shape::Plates {
                half_width,
                half_gap,
            } => {
                // Signed distance to the union of two boxes that are open outwards
                let dy = y.abs() - half_width;
                let dz =
                    (z - (self.start + self.stop) / 2.0).abs() - (self.stop - self.start) / 2.0;
                let plate = |qx: f64| {
                    let (a, b, c) = (qx.max(0.0), dy.max(0.0), dz.max(0.0));
                    (a * a + b * b + c * c).sqrt() + qx.max(dy).max(dz).min(0.0)
                };
                plate(half_gap - x).min(plate(x + half_gap))
            }
        }
    }

    /// Clearances of a block
    #[inline(always)]
    pub fn margin_block(&self, s: &[V; 6]) -> V {
        let [x, y, z] = self.frame.local_block(s);
        match self.shape {
            Shape::Bore { radius } => {
                let distance = lanes(|l| (x[l] * x[l] + y[l] * y[l]).sqrt());
                lanes(|l| {
                    if (z[l] >= self.start) & (z[l] <= self.stop) {
                        radius - distance[l]
                    } else {
                        CLEAR
                    }
                })
            }
            _ => lanes(|l| self.margin_local([x[l], y[l], z[l]])),
        }
    }

    /// Gradient of `weight * margin` by the position. Adds that by the volume's
    /// parameters: frame, start, stop and sizes. The point must be next to a wall;
    /// where a bore ends, rounding may put it just outside.
    pub fn pull_margin(&self, s: &State, weight: f64, shared: &mut [f64]) -> [f64; 3] {
        let [x, y, z] = self.frame.local(s);
        let sizes = &mut shared[self.base + FRAME..];
        let local = match self.shape {
            Shape::Bore { .. } => {
                sizes[2] += weight;
                let distance = (x * x + y * y).sqrt();
                let factor = if distance > 0.0 {
                    -weight / distance
                } else {
                    0.0
                };
                [factor * x, factor * y, 0.0]
            }
            Shape::Plates {
                half_width,
                half_gap,
            } => {
                let along = z - (self.start + self.stop) / 2.0;
                let dy = y.abs() - half_width;
                let dz = along.abs() - (self.stop - self.start) / 2.0;
                let plate = |qx: f64| {
                    let q = [qx, dy, dz];
                    let norm = q.iter().map(|q| q.max(0.0).powi(2)).sum::<f64>().sqrt();
                    let deepest = qx.max(dy).max(dz);
                    let ties = q.iter().filter(|&&q| q == deepest).count() as f64;
                    let inside = share(-deepest, 0.0) / ties;
                    let slope = q.map(|q| {
                        (if q > 0.0 { q / norm } else { 0.0 })
                            + if q == deepest { inside } else { 0.0 }
                    });
                    (norm + deepest.min(0.0), slope)
                };
                let (near, far) = (plate(half_gap - x), plate(x + half_gap));
                let near_share = weight * share(far.0, near.0);
                let far_share = weight - near_share;
                let q: [f64; 3] =
                    std::array::from_fn(|i| near_share * near.1[i] + far_share * far.1[i]);
                sizes[2] -= q[1];
                sizes[3] += q[0];
                let side = sign(along);
                sizes[0] += q[2] * (1.0 - side) / 2.0;
                sizes[1] -= q[2] * (1.0 + side) / 2.0;
                [
                    far_share * far.1[0] - near_share * near.1[0],
                    q[1] * sign(y),
                    q[2] * side,
                ]
            }
        };
        self.frame.pull(s, local, self.base, shared)
    }

    /// Gradient of `weight` times a distance of `edge_distances`, as above
    pub fn pull_edge(&self, s: &State, plane: usize, weight: f64, shared: &mut [f64]) -> [f64; 3] {
        let sizes = &mut shared[self.base + FRAME..];
        let local = match plane {
            0 => {
                sizes[0] -= weight;
                [0.0, 0.0, weight]
            }
            1 => {
                sizes[1] += weight;
                [0.0, 0.0, -weight]
            }
            _ => {
                sizes[2] += weight;
                [0.0, if plane == 2 { -weight } else { weight }, 0.0]
            }
        };
        self.frame.pull(s, local, self.base, shared)
    }

    /// Bits of the convex regions without walls that hold the point.
    #[inline(always)]
    pub fn regions(&self, s: &State) -> u8 {
        let [x, y, z] = self.frame.local(s);
        let ends = (z < self.start) as u8 | ((z > self.stop) as u8) << 1;
        match self.shape {
            Shape::Bore { radius } => ends | ((x * x + y * y < radius * radius) as u8) << 2,
            Shape::Plates {
                half_width,
                half_gap,
            } => {
                ends | ((x.abs() < half_gap) as u8) << 2
                    | ((y > half_width) as u8) << 3
                    | ((y < -half_width) as u8) << 4
            }
        }
    }

    /// Distances to the end and side planes, positive on the inner side.
    pub fn edge_distances(&self, s: &State) -> [f64; 4] {
        let [_, y, z] = self.frame.local(s);
        match self.shape {
            Shape::Bore { .. } => [z - self.start, self.stop - z, 1.0, 1.0],
            Shape::Plates { half_width, .. } => [
                z - self.start,
                self.stop - z,
                half_width - y,
                half_width + y,
            ],
        }
    }

    /// Whether the particles of a block are inside a bore, ends included.
    #[inline(always)]
    pub fn inside_block(&self, s: &[V; 6]) -> [bool; L] {
        let radius = match self.shape {
            Shape::Bore { radius } => radius,
            _ => f64::INFINITY,
        };
        let [x, y, z] = self.frame.local_block(s);
        let mut out = [false; L];
        for l in 0..L {
            out[l] = (z[l] >= self.start)
                & (z[l] <= self.stop)
                & (x[l] * x[l] + y[l] * y[l] <= radius * radius);
        }
        out
    }
}

pub struct Aperture {
    /// The opening lies in the plane `z = 0` of this frame. Axial apertures
    /// are only checked on their plane and ignore it.
    pub frame: Frame,
    pub center: [f64; 2],
    pub sizes: Vec<f64>,
    /// Index of its first parameter, for gradients
    pub base: usize,
}

impl Aperture {
    pub fn parse(d: &Bound<'_, PyDict>) -> PyResult<Aperture> {
        let sizes: Vec<f64> = item(d, "sizes")?.extract()?;
        if ![1, 2, 4].contains(&sizes.len()) {
            return Err(PyValueError::new_err("wrong number of aperture sizes"));
        }
        Ok(Aperture {
            frame: item(d, "frame")?.extract()?,
            center: item(d, "center")?.extract()?,
            sizes,
            base: optional(d, "base")?.unwrap_or(0),
        })
    }

    #[inline(always)]
    pub fn distance(&self, s: &State) -> f64 {
        self.frame.local(s)[2]
    }

    pub fn accepts(&self, s: &State) -> bool {
        self.margin(s) >= 0.0
    }

    /// Clearance of the opening in m, negative where it is blocked
    pub fn margin(&self, s: &State) -> f64 {
        let [x, y, _] = self.frame.local(s);
        let (x, y) = (x - self.center[0], y - self.center[1]);
        match self.sizes[..] {
            [radius] => radius - (x * x + y * y).sqrt(),
            [wx, wy] => (wx / 2.0 - x.abs()).min(wy / 2.0 - y.abs()),
            [wx, wy, px, py] => (wx / 2.0 - x.abs())
                .min(wy / 2.0 - y.abs())
                .max((x.abs() - px / 2.0).max(y.abs() - py / 2.0)),
            _ => unreachable!(),
        }
    }

    /// Gradient of `weight * margin` by the position. Adds that by the aperture's
    /// parameters: frame, center and sizes.
    pub fn pull_margin(&self, s: &State, weight: f64, shared: &mut [f64]) -> [f64; 3] {
        let [x, y, _] = self.frame.local(s);
        let (x, y) = (x - self.center[0], y - self.center[1]);
        let own = &mut shared[self.base + FRAME..];
        let (gx, gy);
        if self.sizes.len() == 1 {
            let distance = (x * x + y * y).sqrt();
            let factor = if distance > 0.0 {
                -weight / distance
            } else {
                0.0
            };
            (gx, gy) = (factor * x, factor * y);
            own[2] += weight;
        } else {
            let half = |i: usize| self.sizes[i] / 2.0;
            let (mx, my) = (half(0) - x.abs(), half(1) - y.abs());
            let mut hole = weight;
            let mut by = [0.0; 2];
            if self.sizes.len() == 4 {
                let (ax, ay) = (x.abs() - half(2), y.abs() - half(3));
                let around = weight * share(ax.max(ay), mx.min(my));
                hole -= around;
                by[0] = around * share(ax, ay);
                by[1] = around - by[0];
                own[4] -= by[0] / 2.0;
                own[5] -= by[1] / 2.0;
            }
            let through = hole * share(my, mx);
            own[2] += through / 2.0;
            own[3] += (hole - through) / 2.0;
            (gx, gy) = (
                (by[0] - through) * sign(x),
                (by[1] - (hole - through)) * sign(y),
            );
        }
        own[0] -= gx;
        own[1] -= gy;
        self.frame.pull(s, [gx, gy, 0.0], self.base, shared)
    }

    /// Gradient of `weight` times the distance from the plane, as above
    pub fn pull_distance(&self, s: &State, weight: f64, shared: &mut [f64]) -> [f64; 3] {
        self.frame.pull(s, [0.0, 0.0, weight], self.base, shared)
    }
}
