//! Contacts within a numerical step, on its cubic Hermite interpolant.

use crate::geometry::{Aperture, State, Volume};

/// One particle's step: end points, z derivatives and `dt/dz`
pub struct Path {
    pub s0: State,
    pub s1: State,
    pub d0: State,
    pub d1: State,
    pub t0: f64,
    pub t1: f64,
    pub w0: f64,
    pub w1: f64,
    pub h: f64,
}

pub struct Contact {
    pub kind: i8,
    pub index: i64,
    pub state: State,
    pub time: f64,
}

impl Path {
    pub fn at(&self, f: f64) -> (State, f64) {
        let (f2, f3) = (f * f, f * f * f);
        let (h00, h10) = (2.0 * f3 - 3.0 * f2 + 1.0, (f3 - 2.0 * f2 + f) * self.h);
        let (h01, h11) = (-2.0 * f3 + 3.0 * f2, (f3 - f2) * self.h);
        let state = std::array::from_fn(|i| {
            h00 * self.s0[i] + h10 * self.d0[i] + h01 * self.s1[i] + h11 * self.d1[i]
        });
        (
            state,
            h00 * self.t0 + h10 * self.w0 + h01 * self.t1 + h11 * self.w1,
        )
    }

    /// Whether the path can touch a volume. It stays inside the hull of its four
    /// Bezier points, so it is clear if one convex region holds all of them.
    #[inline(always)]
    fn may_touch(&self, volume: &Volume) -> bool {
        let third = self.h / 3.0;
        let mut inner = [[0.0; 6]; 2];
        for i in 0..3 {
            inner[0][i] = self.s0[i] + third * self.d0[i];
            inner[1][i] = self.s1[i] - third * self.d1[i];
        }
        volume.regions(&self.s0)
            & volume.regions(&inner[0])
            & volume.regions(&inner[1])
            & volume.regions(&self.s1)
            == 0
    }

    /// Points just inside the edge planes that the path crosses. A path can
    /// clip an edge for less than one probe spacing.
    fn edge_probes(&self, volume: &Volume, probes: &mut Vec<f64>) {
        let (d0, d1) = (
            volume.edge_distances(&self.s0),
            volume.edge_distances(&self.s1),
        );
        for plane in 0..4 {
            if (d0[plane] <= 0.0) == (d1[plane] <= 0.0) {
                continue;
            }
            probes.push(self.edge_fraction(volume, plane).1);
        }
    }

    /// Where the path crosses an edge plane of a volume. Returns the last but one
    /// iterate, the probe next to the crossing and the slope of the iteration.
    pub fn edge_fraction(&self, volume: &Volume, plane: usize) -> (f64, f64, f64) {
        let distance = |s: &State| volume.edge_distances(s)[plane];
        let start = distance(&self.s0);
        // The path is almost straight, so secant steps converge at once
        let slope = distance(&self.s1) - start;
        let mut f = -start / slope;
        for _ in 0..3 {
            f -= distance(&self.at(f).0) / slope;
        }
        let end = f - distance(&self.at(f).0) / slope;
        (f, (end + 1e-9 * slope.signum()).clamp(0.0, 1.0), slope)
    }

    /// Derivative of the position by the fraction
    pub fn velocity(&self, f: f64) -> [f64; 3] {
        let f2 = f * f;
        std::array::from_fn(|i| {
            6.0 * (f2 - f) * (self.s0[i] - self.s1[i])
                + self.h
                    * ((3.0 * f2 - 4.0 * f + 1.0) * self.d0[i] + (3.0 * f2 - 2.0 * f) * self.d1[i])
        })
    }

    /// First change from clear to wall among the volumes. `probes` is scratch space.
    pub fn volume_contact(
        &self,
        volumes: &[(i64, &Volume)],
        substeps: usize,
        probes: &mut Vec<f64>,
    ) -> Option<Contact> {
        if !volumes.iter().any(|(_, volume)| self.may_touch(volume)) {
            return None;
        }
        probes.clear();
        probes.extend((1..=substeps).map(|i| i as f64 / substeps as f64));
        for (_, volume) in volumes.iter().filter(|(_, volume)| volume.edges) {
            self.edge_probes(volume, probes);
        }
        if probes.len() > substeps {
            probes.sort_by(f64::total_cmp);
        }
        let mut first: Option<(f64, i64)> = None;
        for (index, volume) in volumes {
            let clear = |f: f64| volume.margin(&self.at(f).0) >= 0.0;
            let (mut before, mut was_clear) = (0.0, volume.margin(&self.s0) >= 0.0);
            for &probe in probes.iter() {
                if first.is_some_and(|(f, _)| before >= f) {
                    break; // another volume was hit earlier
                }
                let is_clear = clear(probe);
                if was_clear && !is_clear {
                    let (mut low, mut high) = (before, probe);
                    for _ in 0..32 {
                        let middle = (low + high) / 2.0;
                        if clear(middle) {
                            low = middle;
                        } else {
                            high = middle;
                        }
                    }
                    let root = (low + high) / 2.0;
                    if first.is_none_or(|(f, _)| root < f) {
                        first = Some((root, *index));
                    }
                    break;
                }
                (before, was_clear) = (probe, is_clear);
            }
        }
        first.map(|(f, index)| {
            let (state, time) = self.at(f);
            Contact {
                kind: 2,
                index,
                state,
                time,
            }
        })
    }

    /// Fraction at which the path crosses the plane of a tilted aperture.
    pub fn crossing(&self, aperture: &Aperture, substeps: usize) -> Option<f64> {
        let (d0, d1) = (aperture.distance(&self.s0), aperture.distance(&self.s1));
        let shifted = |s: &State, d: &State| std::array::from_fn(|i| s[i] + d[i]);
        let slope0 = aperture.distance(&shifted(&self.s0, &self.d0)) - d0;
        let slope1 = aperture.distance(&shifted(&self.s1, &self.d1)) - d1;
        let (c0, c1) = (d0 + self.h * slope0 / 3.0, d1 - self.h * slope1 / 3.0);
        if d0.min(d1).min(c0).min(c1) > 0.0 || d0.max(d1).max(c0).max(c1) < 0.0 {
            return None;
        }
        let distance = |f: f64| aperture.distance(&self.at(f).0);
        let subdivisions = substeps.max(8);
        let mut side = d0 >= 0.0;
        for probe in 1..=subdivisions {
            let high = probe as f64 / subdivisions as f64;
            let next = if probe == subdivisions {
                d1
            } else {
                distance(high)
            } >= 0.0;
            if next != side {
                let (mut low, mut high) = ((probe - 1) as f64 / subdivisions as f64, high);
                for _ in 0..32 {
                    let middle = (low + high) / 2.0;
                    if (distance(middle) >= 0.0) == side {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let mut f = (low + high) / 2.0;
                for _ in 0..3 {
                    let (up, down) = ((f + 1e-4).clamp(0.0, 1.0), (f - 1e-4).clamp(0.0, 1.0));
                    let slope = (distance(up) - distance(down)) / (up - down);
                    let slope = if slope.abs() > f64::EPSILON {
                        slope
                    } else {
                        1.0
                    };
                    f = (f - distance(f) / slope).clamp(0.0, 1.0);
                }
                return Some(f);
            }
            side = next;
        }
        None
    }

    /// State and time after `elapsed` seconds of constant acceleration.
    pub fn ballistic(&self, a: &[f64; 3], elapsed: f64) -> (State, f64) {
        (ballistic(&self.s0, a, elapsed), self.t0 + elapsed)
    }

    /// Time from the start of the step to the exact plane crossing under constant
    /// acceleration.
    pub fn exact_crossing(&self, aperture: &Aperture, accel: &[f64; 3]) -> Option<f64> {
        let duration = self.t1 - self.t0;
        let (d0, d1) = (aperture.distance(&self.s0), aperture.distance(&self.s1));
        let middle = aperture.distance(&self.ballistic(accel, duration / 2.0).0);
        let a = 2.0 * (d1 + d0 - 2.0 * middle);
        let (b, c) = (d1 - d0 - a, d0);
        let changed = (d0 >= 0.0) != (d1 >= 0.0);
        if !changed {
            // The turning point may still lie across the plane
            let vertex = -b / (2.0 * a);
            let across = ((a * vertex + b) * vertex + c >= 0.0) != (d0 >= 0.0);
            if a == 0.0 || !(vertex > 0.0 && vertex < 1.0) || !across {
                return None;
            }
        }
        let root = (b * b - 4.0 * a * c).max(0.0).sqrt();
        let q = -(b + if b >= 0.0 { root } else { -root }) / 2.0;
        let first = if q != 0.0 { c / q } else { 0.0 };
        let second = if a != 0.0 { q / a } else { first };
        let outside = |f: f64| (f - f.clamp(0.0, 1.0)).abs();
        let f = if !changed {
            first.min(second)
        } else if outside(first) <= outside(second) {
            first
        } else {
            second
        };
        Some(duration * f.clamp(0.0, 1.0))
    }
}

#[inline(always)]
pub fn ballistic(s: &State, a: &[f64; 3], t: f64) -> State {
    let mut out = *s;
    for i in 0..3 {
        out[i] = s[i] + s[3 + i] * t + 0.5 * a[i] * t * t;
        out[3 + i] = s[3 + i] + a[i] * t;
    }
    out
}
