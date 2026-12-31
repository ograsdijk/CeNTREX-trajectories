//! Compiled counterpart of `propagate_z`: smooth survival weights and their
//! gradients.
//!
//! No particle is removed, so a block keeps its particles. The forward pass keeps
//! only the outputs. The reverse pass propagates a block again, this time with a
//! record of its steps, and goes through that record backwards. Its memory
//! therefore does not grow with the number of particles.

use crate::contact::{ballistic, Path};
use crate::exact::{self, Closest, Moment};
use crate::forces::{lanes, Force, L, V};
use crate::geometry::State;
use crate::pull::Gradient;
use crate::step::{self, Block, Slope, Taken};
use crate::{get, parse_plan, thread_pool, Check, Interval, Plan};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const O: V = [0.0; L];
/// Step at which a particle diverged if it did not
const NEVER: u32 = u32::MAX;

#[inline(always)]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn lane(s: &[V; 6], l: usize) -> State {
    std::array::from_fn(|c| s[c][l])
}

/// Values of a block at an output plane
struct Sample {
    s: [V; 6],
    t: V,
    hard: [bool; L],
    weight: V,
}

/// Where a clearance was evaluated
#[derive(Clone, Copy)]
enum Place {
    /// At the current state
    Node,
    /// At a fraction of the last step. A probe next to an edge plane of a volume
    /// moves with it.
    Fraction(f64, Option<(u32, u8)>),
    /// At a time after the start of the last step
    Elapsed(f64, [(Moment, f64); 2]),
}

/// Something that changed the weight of a particle
enum Event {
    /// A new smallest clearance of a volume
    Volume { index: u32, place: Place },
    /// An aperture, with the weight before it
    Aperture {
        index: u32,
        place: Place,
        before: f64,
        margin: f64,
    },
}

struct Record {
    interval: usize,
    h: f64,
    /// Derivative of `h` by the length of the interval
    share: f64,
    /// Whether the step ends on the interval's end plane
    last: bool,
    first: bool,
    diverged: [bool; L],
    from: Block,
    to: Block,
    /// z before it was set to the end plane
    z: V,
    elapsed: V,
    /// Index of its first stage
    stages: usize,
}

enum Item {
    Step(Box<Record>),
    Event(u8, Event),
    /// Number, weight of the apertures, and smallest clearances
    Sample(usize, V, Vec<V>),
}

/// What the reverse pass needs, in order
#[derive(Default)]
struct Tape {
    items: Vec<Item>,
    stages: Vec<[V; 6]>,
}

/// Eight particles on their way through the beamline
struct Walker {
    count: usize,
    now: Block,
    t: V,
    hard: [bool; L],
    /// Product of the aperture weights
    weight: V,
    /// Smallest clearance of each volume
    margins: Vec<V>,
    diverged: [bool; L],
    /// Step at which each particle diverged
    diverged_at: [u32; L],
    /// Particles that were not lost before they diverged
    warned: usize,
    steps: u32,
    /// Lanes that start on the plane of a tilted aperture
    on_plane: Vec<[bool; L]>,
    samples: Vec<Sample>,
    sampled: usize,
    /// The step being tried
    end: Option<step::Outcome>,
}

/// Steps of one interval that was crossed adaptively, else empty
type Sizes = Vec<f64>;

struct Smooth {
    plan: Plan,
    width: f64,
    record_path: bool,
}

impl Walker {
    fn new(run: &Smooth, first: usize, states: &[State], times: &[f64]) -> Walker {
        let count = times.len();
        // The last particle fills up an incomplete block
        let pick = |l: usize| l.min(count - 1);
        Walker {
            count,
            now: Block {
                s: std::array::from_fn(|c| lanes(|l| states[pick(l)][c])),
                d: [O; 6],
                w: O,
                rows: std::array::from_fn(|l| (first + pick(l)) as u32),
            },
            t: lanes(|l| times[pick(l)]),
            hard: [true; L],
            weight: [1.0; L],
            margins: vec![[f64::INFINITY; L]; run.plan.volumes.len()],
            diverged: [false; L],
            diverged_at: [NEVER; L],
            warned: 0,
            steps: 0,
            on_plane: vec![],
            samples: vec![],
            sampled: 0,
            end: None,
        }
    }

    fn alive(&self, l: usize) -> bool {
        self.hard[l] && !self.diverged[l] && self.margins.iter().all(|m| m[l] >= 0.0)
    }

    fn survival(&self, run: &Smooth) -> V {
        let mut weight = self.weight;
        for margin in &self.margins {
            for l in 0..L {
                weight[l] *= sigmoid(margin[l] / run.width);
            }
        }
        lanes(|l| if self.diverged[l] { 0.0 } else { weight[l] })
    }

    /// Mark particles for which the force made no sense.
    fn diverge(&mut self, l: usize) {
        self.warned += (l < self.count && self.alive(l)) as usize;
        self.diverged[l] = true;
        self.diverged_at[l] = self.steps;
    }

    fn include(
        &mut self,
        index: usize,
        margin: &V,
        place: impl Fn(usize) -> Place,
        tape: &mut Option<&mut Tape>,
    ) {
        for l in 0..L {
            if margin[l] < self.margins[index][l] {
                self.margins[index][l] = margin[l];
                if let Some(tape) = tape {
                    let (index, place) = (index as u32, place(l));
                    tape.items
                        .push(Item::Event(l as u8, Event::Volume { index, place }));
                }
            }
        }
    }

    fn pass(
        &mut self,
        run: &Smooth,
        index: usize,
        l: usize,
        s: &State,
        place: Place,
        tape: &mut Option<&mut Tape>,
    ) {
        let margin = run.plan.apertures[index].margin(s);
        self.hard[l] &= margin >= 0.0;
        if let Some(tape) = tape {
            let event = Event::Aperture {
                index: index as u32,
                place,
                before: self.weight[l],
                margin,
            };
            tape.items.push(Item::Event(l as u8, event));
        }
        self.weight[l] *= sigmoid(margin / run.width);
    }

    fn check_plane(
        &mut self,
        run: &Smooth,
        volumes: &[usize],
        apertures: &[usize],
        tape: &mut Option<&mut Tape>,
    ) {
        for &index in volumes {
            let margin = run.plan.volumes[index].margin_block(&self.now.s);
            self.include(index, &margin, |_| Place::Node, tape);
        }
        for &index in apertures {
            for l in 0..L {
                self.pass(run, index, l, &lane(&self.now.s, l), Place::Node, tape);
            }
        }
    }

    fn sample(&mut self, run: &Smooth, tape: &mut Option<&mut Tape>) {
        if let Some(tape) = tape {
            tape.items.push(Item::Sample(
                self.sampled,
                self.weight,
                self.margins.clone(),
            ));
        } else {
            self.samples.push(Sample {
                s: self.now.s,
                t: self.t,
                hard: std::array::from_fn(|l| self.alive(l)),
                weight: self.survival(run),
            });
        }
        self.sampled += 1;
    }

    fn start(&mut self, run: &Smooth, tape: &mut Option<&mut Tape>) {
        let plan = &run.plan;
        self.check_plane(run, &plan.start_volumes, &plan.start_apertures, tape);
        for &index in &plan.tilted {
            let mut on_plane = [false; L];
            for l in 0..L {
                let s = lane(&self.now.s, l);
                on_plane[l] = plan.apertures[index].distance(&s).abs() <= 1e-12;
                if on_plane[l] {
                    self.pass(run, index, l, &s, Place::Node, tape);
                }
            }
            self.on_plane.push(on_plane);
        }
        self.sample(run, tape);
    }

    /// The current states, with harmless ones for diverged particles
    fn stand_in(&self) -> Block {
        let mut block = self.now.clone();
        for l in 0..L {
            if self.diverged[l] {
                for c in [0, 1, 3, 4] {
                    block.s[c][l] = 0.0;
                }
                block.s[5][l] = 200.0;
            }
        }
        block
    }

    /// Evaluate the derivative that the first numerical step needs.
    fn prepare(&mut self, forces: &[&Force]) {
        (self.now.d, self.now.w) = step::start(forces, &self.stand_in().s, &self.now.rows);
    }

    /// Compute a numerical step without moving. Returns whether it is valid for
    /// all particles and the largest error of those that matter.
    fn try_step(
        &mut self,
        run: &Smooth,
        forces: &[&Force],
        h: f64,
        stages: Option<&mut Vec<[V; 6]>>,
    ) -> (bool, f64) {
        let plan = &run.plan;
        let end = step::step(
            forces,
            plan.tableau,
            &self.stand_in(),
            h,
            plan.tolerance.as_ref(),
            stages,
        );
        let (mut all_ok, mut largest) = (true, 0.0);
        let weight = match plan.tolerance {
            Some(_) => self.survival(run),
            None => O,
        };
        for l in 0..self.count {
            if self.diverged[l] {
                continue;
            }
            all_ok &= end.ok[l];
            // Lost particles do not set the step size, unless they still have a
            // noticeable weight
            if plan.tolerance.is_some() && end.ok[l] && (self.alive(l) || weight[l] > 1e-2) {
                largest = if end.error[l] <= largest {
                    largest
                } else {
                    end.error[l]
                };
            }
        }
        self.end = Some(end);
        (all_ok, largest)
    }

    /// Mark the particles for which the computed step is not valid.
    fn drop_invalid(&mut self) {
        let ok = self.end.as_ref().map_or([true; L], |end| end.ok);
        for l in 0..L {
            if !ok[l] && !self.diverged[l] {
                self.diverge(l);
            }
        }
    }

    /// Move to the end of the computed step and check what lies on the way.
    #[allow(clippy::too_many_arguments)]
    fn finish_step(
        &mut self,
        run: &Smooth,
        number: usize,
        h: f64,
        share: f64,
        (first, last): (bool, bool),
        stages: usize,
        tape: &mut Option<&mut Tape>,
    ) {
        let plan = &run.plan;
        let interval = &plan.intervals[number];
        let mut from = self.now.clone();
        let mut elapsed;
        let acceleration = interval.constant.unwrap_or_default();
        if interval.constant.is_some() {
            elapsed = O;
            for l in 0..L {
                let mut a = acceleration;
                let s = lane(&from.s, l);
                let duration = |a: &[f64; 3]| {
                    let discriminant = s[5] * s[5] + 2.0 * a[2] * h;
                    let t = 2.0 * h / (s[5] + discriminant.max(0.0).sqrt());
                    (discriminant > 0.0 && t.is_finite() && t >= 0.0).then_some(t)
                };
                let valid = duration(&a).filter(|t| {
                    let end = s[5] + a[2] * t;
                    end > 0.0 && end.is_finite()
                });
                if valid.is_none() && !self.diverged[l] {
                    self.diverge(l);
                }
                let t = if self.diverged[l] {
                    a = [0.0; 3];
                    h / s[5]
                } else {
                    valid.unwrap()
                };
                let end = ballistic(&s, &a, t);
                for c in 0..6 {
                    self.now.s[c][l] = end[c];
                }
                elapsed[l] = t;
            }
        } else {
            let end = self.end.take().unwrap();
            (self.now.s, self.now.d, self.now.w) = (end.s, end.d, end.w);
            elapsed = end.dt;
            for l in 0..L {
                if self.diverged[l] {
                    // Continue in a straight line
                    let s = lane(&from.s, l);
                    let w = 1.0 / s[5];
                    let d = [s[3] * w, s[4] * w, 1.0, 0.0, 0.0, 0.0];
                    for c in 0..6 {
                        self.now.s[c][l] = s[c] + h * d[c];
                        self.now.d[c][l] = d[c];
                        from.d[c][l] = d[c];
                    }
                    (self.now.w[l], from.w[l]) = (w, w);
                    elapsed[l] = h * w;
                }
            }
        }
        let (z, start_time) = (self.now.s[2], self.t);
        if last {
            self.now.s[2] = [interval.target; L];
        }
        for l in 0..L {
            self.t[l] += elapsed[l];
        }
        self.steps += 1;
        if let Some(tape) = tape {
            tape.items.push(Item::Step(Box::new(Record {
                interval: number,
                h,
                share,
                last,
                first,
                diverged: self.diverged,
                from: from.clone(),
                to: self.now.clone(),
                z,
                elapsed,
                stages,
            })));
        }

        let path = |l: usize| Path {
            s0: lane(&from.s, l),
            s1: lane(&self.now.s, l),
            d0: lane(&from.d, l),
            d1: lane(&self.now.d, l),
            t0: start_time[l],
            t1: self.t[l],
            w0: from.w[l],
            w1: self.now.w[l],
            h,
        };
        let motion = self
            .diverged
            .map(|diverged| if diverged { [0.0; 3] } else { acceleration });
        if !plan.tilted.is_empty() {
            let paths: [Path; L] = std::array::from_fn(path);
            for (i, &index) in plan.tilted.iter().enumerate() {
                let aperture = &plan.apertures[index];
                // The aperture was already applied to particles starting on it
                let skip = std::mem::replace(&mut self.on_plane[i], [false; L]);
                for l in 0..L {
                    if skip[l] {
                        continue;
                    }
                    if interval.constant.is_some() {
                        if let Some(t) = paths[l].exact_crossing(aperture, &motion[l]) {
                            let place = Place::Elapsed(t, [(Moment::Extremum, t); 2]);
                            let s = ballistic(&paths[l].s0, &motion[l], t);
                            self.pass(run, index, l, &s, place, tape);
                        }
                    } else if let Some(f) = paths[l].crossing(aperture, plan.substeps) {
                        let place = Place::Fraction(f, None);
                        self.pass(run, index, l, &paths[l].at(f).0, place, tape);
                    }
                }
            }
        }
        match interval.check {
            Check::Nothing => {}
            Check::Nodes => {
                for &index in &interval.volumes {
                    let margin = plan.volumes[index].margin_block(&self.now.s);
                    self.include(index, &margin, |_| Place::Node, tape);
                }
            }
            Check::Exact => {
                for &index in &interval.volumes {
                    let volume = &plan.volumes[index];
                    let closest: [Closest; L] = std::array::from_fn(|l| {
                        let s = lane(&from.s, l);
                        self.hard[l] &=
                            exact::first_hit(volume, &s, &motion[l], elapsed[l]).is_none();
                        exact::closest(volume, &s, &motion[l], elapsed[l])
                    });
                    let margin = lanes(|l| closest[l].margin);
                    let place = |l: usize| Place::Elapsed(closest[l].time, closest[l].from);
                    self.include(index, &margin, place, tape);
                }
            }
            Check::Probes => self.probe(run, interval, &from, h, tape),
        }
        if run.record_path && !last {
            self.sample(run, tape);
        }
    }

    /// Find the smallest clearances at the probes of a numerical step.
    fn probe(
        &mut self,
        run: &Smooth,
        interval: &Interval,
        from: &Block,
        h: f64,
        tape: &mut Option<&mut Tape>,
    ) {
        let plan = &run.plan;
        let to = self.now.clone();
        let mut best = vec![([f64::INFINITY; L], [(1.0, None); L]); interval.volumes.len()];
        let mut look = |f: &V, edge: Option<(u32, u8)>, used: &[bool; L]| {
            let s = position_block(from, &to, h, f);
            for (best, &index) in best.iter_mut().zip(&interval.volumes) {
                let margin = plan.volumes[index].margin_block(&s);
                for l in 0..L {
                    if used[l] && margin[l] < best.0[l] {
                        best.0[l] = margin[l];
                        best.1[l] = (f[l], edge);
                    }
                }
            }
        };
        for i in 1..=plan.substeps {
            look(&[i as f64 / plan.substeps as f64; L], None, &[true; L]);
        }
        for &index in &interval.volumes {
            let volume = &plan.volumes[index];
            if !volume.edges {
                continue;
            }
            let ends: [_; L] = std::array::from_fn(|l| {
                (
                    volume.edge_distances(&lane(&from.s, l)),
                    volume.edge_distances(&lane(&to.s, l)),
                )
            });
            for plane in 0..4 {
                let used = ends.map(|(d0, d1)| (d0[plane] <= 0.0) != (d1[plane] <= 0.0));
                if used.contains(&true) {
                    let f = lanes(|l| {
                        if !used[l] {
                            return 1.0;
                        }
                        path_of(from, &to, h, l).edge_fraction(volume, plane).1
                    });
                    look(&f, Some((index as u32, plane as u8)), &used);
                }
            }
        }
        for ((margin, places), &index) in best.iter().zip(&interval.volumes) {
            let place = |l: usize| Place::Fraction(places[l].0, places[l].1);
            self.include(index, margin, place, tape);
        }
    }

    fn end_interval(&mut self, run: &Smooth, number: usize, tape: &mut Option<&mut Tape>) {
        let interval = &run.plan.intervals[number];
        self.check_plane(run, &interval.end_volumes, &interval.end_apertures, tape);
        if run.record_path || interval.sample {
            self.sample(run, tape);
        }
    }

    /// Cross an interval with exact steps, fixed steps or the given `sizes`.
    fn cross(
        &mut self,
        run: &Smooth,
        number: usize,
        sizes: &[f64],
        known: Option<&[u32]>,
        tape: &mut Option<&mut Tape>,
    ) {
        let plan = &run.plan;
        let interval = &plan.intervals[number];
        let forces = plan.active_forces(interval);
        let count = if sizes.is_empty() {
            interval.steps
        } else {
            sizes.len()
        };
        if interval.constant.is_none() {
            self.prepare(&forces);
        }
        for i in 0..count {
            let last = i + 1 == count;
            let (h, share) = if sizes.is_empty() {
                (
                    (interval.target - interval.start) / count as f64,
                    1.0 / count as f64,
                )
            } else {
                // Only the last step depends on where the interval ends
                (sizes[i], if last { 1.0 } else { 0.0 })
            };
            if let Some(known) = known {
                // Particles that diverged in the forward pass
                for l in 0..L {
                    let row = l.min(self.count - 1);
                    if known[row] == self.steps && !self.diverged[l] {
                        self.diverge(l);
                    }
                }
            }
            let stages = tape.as_ref().map_or(0, |tape| tape.stages.len());
            if interval.constant.is_none() {
                self.try_step(
                    run,
                    &forces,
                    h,
                    tape.as_deref_mut().map(|tape| &mut tape.stages),
                );
                self.drop_invalid();
                if let Some(tape) = tape {
                    self.calm(&mut tape.stages[stages..]);
                }
            }
            self.finish_step(run, number, h, share, (i == 0, last), stages, tape);
        }
        self.end_interval(run, number, tape);
    }

    /// Replace the stages of diverged particles, which may not be finite.
    fn calm(&self, stages: &mut [[V; 6]]) {
        for l in 0..L {
            if self.diverged[l] {
                for stage in stages.iter_mut() {
                    for (c, value) in [0.0, 0.0, self.now.s[2][l], 0.0, 0.0, 200.0]
                        .into_iter()
                        .enumerate()
                    {
                        stage[c][l] = value;
                    }
                }
            }
        }
    }
}

fn path_of(from: &Block, to: &Block, h: f64, l: usize) -> Path {
    Path {
        s0: lane(&from.s, l),
        s1: lane(&to.s, l),
        d0: lane(&from.d, l),
        d1: lane(&to.d, l),
        t0: 0.0,
        t1: 0.0,
        w0: 0.0,
        w1: 0.0,
        h,
    }
}

/// Positions of a block at fractions of a step. The velocities are zero.
#[inline(always)]
fn position_block(from: &Block, to: &Block, h: f64, f: &V) -> [V; 6] {
    let mut s = [O; 6];
    for c in 0..3 {
        s[c] = lanes(|l| {
            let (f, f2, f3) = (f[l], f[l] * f[l], f[l] * f[l] * f[l]);
            (2.0 * f3 - 3.0 * f2 + 1.0) * from.s[c][l]
                + (f3 - 2.0 * f2 + f) * h * from.d[c][l]
                + (-2.0 * f3 + 3.0 * f2) * to.s[c][l]
                + (f3 - f2) * h * to.d[c][l]
        });
    }
    s
}

/// Gradient of one block. Everything here is the derivative of the loss by the
/// quantity of that name.
struct Back {
    s: [V; 6],
    t: V,
    weight: V,
    margins: Vec<V>,
    /// By the derivative at the current state
    slope: Slope,
    /// By the derivative and state at the start of the last step, its size, its
    /// duration and the constant acceleration
    from_slope: [V; 3],
    from: [V; 6],
    h: V,
    elapsed: V,
    acceleration: [V; 3],
}

impl Back {
    /// Gradient by a position at fraction `f` of the last step. Returns that by `f`.
    fn on_path(&mut self, path: &Path, f: f64, by: [f64; 3], l: usize) -> f64 {
        let (f2, f3, h) = (f * f, f * f * f, path.h);
        let (h00, h10) = (2.0 * f3 - 3.0 * f2 + 1.0, f3 - 2.0 * f2 + f);
        let (h01, h11) = (-2.0 * f3 + 3.0 * f2, f3 - f2);
        for c in 0..3 {
            self.from[c][l] += h00 * by[c];
            self.from_slope[c][l] += h10 * h * by[c];
            self.s[c][l] += h01 * by[c];
            self.slope.0[c][l] += h11 * h * by[c];
            self.h[l] += (h10 * path.d0[c] + h11 * path.d1[c]) * by[c];
        }
        let along = path.velocity(f);
        by[0] * along[0] + by[1] * along[1] + by[2] * along[2]
    }

    /// The same at `t` after the start of an exact step
    fn on_flight(&mut self, s: &State, a: &[f64; 3], t: f64, by: [f64; 3], l: usize) -> f64 {
        let mut by_time = 0.0;
        for c in 0..3 {
            self.from[c][l] += by[c];
            self.from[3 + c][l] += by[c] * t;
            self.acceleration[c][l] += 0.5 * t * t * by[c];
            by_time += by[c] * (s[3 + c] + a[c] * t);
        }
        by_time
    }
}

impl Smooth {
    /// Add the gradient of an event to that of the last step.
    #[allow(clippy::too_many_arguments)]
    fn pull_event(
        &self,
        event: &Event,
        l: usize,
        record: Option<&Record>,
        now: &[V; 6],
        back: &mut Back,
        shared: &mut [f64],
    ) {
        let plan = &self.plan;
        let (weight, place) = match event {
            Event::Volume { index, place } => (
                std::mem::replace(&mut back.margins[*index as usize][l], 0.0),
                place,
            ),
            Event::Aperture {
                place,
                before,
                margin,
                ..
            } => {
                let pass = sigmoid(margin / self.width);
                let by = back.weight[l];
                back.weight[l] = by * pass;
                (by * before * pass * (1.0 - pass) / self.width, place)
            }
        };
        if weight == 0.0 {
            return;
        }
        let by_position = |s: &State, shared: &mut [f64]| match event {
            Event::Volume { index, .. } => {
                plan.volumes[*index as usize].pull_margin(s, weight, shared)
            }
            Event::Aperture { index, .. } => {
                plan.apertures[*index as usize].pull_margin(s, weight, shared)
            }
        };
        match place {
            Place::Node => {
                let by = by_position(&lane(now, l), shared);
                for c in 0..3 {
                    back.s[c][l] += by[c];
                }
            }
            Place::Fraction(f, edge) => {
                let record = record.unwrap();
                let path = path_of(&record.from, &record.to, record.h, l);
                let s = path.at(*f).0;
                let by = by_position(&s, shared);
                let by_fraction = back.on_path(&path, *f, by, l);
                if by_fraction == 0.0 {
                    return;
                }
                if let Event::Aperture { index, .. } = event {
                    // The fraction keeps the distance from the plane at zero
                    let aperture = &plan.apertures[*index as usize];
                    let along = aperture.frame.turn(path.velocity(*f))[2];
                    let by = aperture.pull_distance(&s, -by_fraction / along, shared);
                    back.on_path(&path, *f, by, l);
                } else if let Some((index, plane)) = edge {
                    let volume = &plan.volumes[*index as usize];
                    let (f, end, slope) = path.edge_fraction(volume, *plane as usize);
                    if end > 0.0 && end < 1.0 {
                        let s = path.at(f).0;
                        let by =
                            volume.pull_edge(&s, *plane as usize, -by_fraction / slope, shared);
                        back.on_path(&path, f, by, l);
                    }
                }
            }
            Place::Elapsed(t, from) => {
                let record = record.unwrap();
                let start = lane(&record.from.s, l);
                let a = if record.diverged[l] {
                    [0.0; 3]
                } else {
                    plan.intervals[record.interval].constant.unwrap()
                };
                let s = ballistic(&start, &a, *t);
                let by = by_position(&s, shared);
                let by_time = back.on_flight(&start, &a, *t, by, l);
                if let Event::Aperture { index, .. } = event {
                    let aperture = &plan.apertures[*index as usize];
                    let along = aperture.frame.turn([s[3], s[4], s[5]])[2];
                    let by = aperture.pull_distance(&s, -by_time / along, shared);
                    back.on_flight(&start, &a, *t, by, l);
                } else if let Event::Volume { index, .. } = event {
                    let volume = &plan.volumes[*index as usize];
                    for (moment, t) in from {
                        match moment {
                            Moment::Start | Moment::Extremum => {}
                            Moment::Share(share) => back.elapsed[l] += 0.5 * share * by_time,
                            Moment::Plane {
                                axis,
                                parameter,
                                sign,
                            } => {
                                let s = ballistic(&start, &a, *t);
                                let along = volume.frame.turn([s[3], s[4], s[5]])[*axis];
                                if along == 0.0 {
                                    continue;
                                }
                                let by = -0.5 * by_time / along;
                                let mut local = [0.0; 3];
                                local[*axis] = by;
                                shared[volume.base + parameter] -= sign * by;
                                let by = volume.frame.pull(&s, local, volume.base, shared);
                                back.on_flight(&start, &a, *t, by, l);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Reverse of a step, with all events on it already added.
    fn pull_step(&self, record: &Record, tape: &Tape, back: &mut Back, gradient: &mut Gradient) {
        let plan = &self.plan;
        let interval = &plan.intervals[record.interval];
        if record.last {
            // The end state was put on the plane
            gradient.add(interval.base + 1, &back.s[2]);
            back.s[2] = O;
        }
        let mut by_size = std::mem::replace(&mut back.h, O);
        let from = std::mem::replace(&mut back.from, [O; 6]);
        let from_slope = std::mem::replace(&mut back.from_slope, [O; 3]);
        let slope = std::mem::replace(&mut back.slope, ([O; 6], O));
        let s = &record.from.s;
        if let Some(constant) = &interval.constant {
            let by_elapsed = std::mem::replace(&mut back.elapsed, O);
            let mut by_a = std::mem::replace(&mut back.acceleration, [O; 3]);
            for l in 0..L {
                let a = if record.diverged[l] {
                    [0.0; 3]
                } else {
                    *constant
                };
                let t = record.elapsed[l];
                let mut by_time = by_elapsed[l] + back.t[l];
                for c in 0..3 {
                    let (r, v) = (back.s[c][l], back.s[3 + c][l]);
                    by_time += r * (s[3 + c][l] + a[c] * t) + v * a[c];
                    back.s[3 + c][l] += r * t;
                    by_a[c][l] += 0.5 * t * t * r + t * v;
                }
                // The duration follows from the distance `h` along z
                let by = by_time / (s[5][l] + a[2] * t);
                by_size[l] += by;
                back.s[5][l] -= by * t;
                by_a[2][l] -= 0.5 * t * t * by;
                if record.diverged[l] {
                    for by_a in &mut by_a {
                        by_a[l] = 0.0;
                    }
                }
            }
            for &force in &interval.forces {
                for c in 0..3 {
                    gradient.add(plan.forces[force].base + c, &by_a[c]);
                }
            }
        } else {
            let forces = plan.active_forces(interval);
            let mut straight = None;
            let (mut slope, mut time) = (slope, back.t);
            if record.diverged.contains(&true) {
                straight = Some((back.s, slope.0));
                for l in 0..L {
                    if record.diverged[l] {
                        for c in 0..6 {
                            back.s[c][l] = 0.0;
                            slope.0[c][l] = 0.0;
                        }
                        (slope.1[l], time[l]) = (0.0, 0.0);
                    }
                }
            }
            let rows = &record.from.rows;
            if slope.0.iter().chain([&slope.1]).any(|v| *v != O) {
                let mut end = record.to.s;
                end[2] = record.z;
                for l in 0..L {
                    if record.diverged[l] {
                        for (c, value) in [0.0, 0.0, s[2][l], 0.0, 0.0, 200.0].iter().enumerate() {
                            end[c][l] = *value;
                        }
                    }
                }
                step::pull_start(&forces, &end, rows, &slope, &mut back.s, gradient);
            }
            let count = plan.tableau.stages - 1;
            let taken = Taken {
                block: &record.from,
                stages: &tape.stages[record.stages..record.stages + count],
                h: record.h,
            };
            let (mut start, by_h) =
                step::pull(&forces, plan.tableau, &taken, &time, &mut back.s, gradient);
            for l in 0..L {
                by_size[l] += by_h[l];
                if !record.diverged[l] {
                    for c in 0..3 {
                        start.0[c][l] += from_slope[c][l];
                    }
                }
            }
            if let Some((end, end_slope)) = straight {
                for l in 0..L {
                    if !record.diverged[l] {
                        continue;
                    }
                    let w = 1.0 / s[5][l];
                    let mut by = [0.0; 2]; // by dx/dz and dy/dz
                    for c in 0..6 {
                        back.s[c][l] = end[c][l];
                        start.0[c][l] = 0.0;
                    }
                    start.1[l] = 0.0;
                    for c in 0..2 {
                        by[c] = record.h * end[c][l] + end_slope[c][l] + from_slope[c][l];
                        by_size[l] += end[c][l] * s[3 + c][l] * w;
                        back.s[3 + c][l] += by[c] * w;
                    }
                    by_size[l] += end[2][l] + back.t[l] * w;
                    let turned = by[0] * s[3][l] + by[1] * s[4][l] + back.t[l] * record.h;
                    back.s[5][l] -= turned * w * w;
                }
            }
            if record.first {
                let mut state = record.from.s;
                for l in 0..L {
                    if record.diverged[l] {
                        for (c, value) in [0.0, 0.0, s[2][l], 0.0, 0.0, 200.0].iter().enumerate() {
                            state[c][l] = *value;
                        }
                    }
                }
                step::pull_start(&forces, &state, rows, &start, &mut back.s, gradient);
            } else {
                back.slope = start;
            }
        }
        for c in 0..6 {
            for l in 0..L {
                back.s[c][l] += from[c][l];
            }
        }
        let by_length = lanes(|l| record.share * by_size[l]);
        gradient.add(interval.base + 1, &by_length);
        gradient.add(interval.base, &by_length.map(|by| -by));
    }

    /// Gradient of a block by its initial states and times.
    fn pull_block(
        &self,
        tape: &Tape,
        initial: &[V; 6],
        loss: &impl Fn(usize) -> ([V; 6], V, V),
        gradient: &mut Gradient,
    ) -> ([V; 6], V) {
        let volumes = self.plan.volumes.len();
        let mut back = Back {
            s: [O; 6],
            t: O,
            weight: O,
            margins: vec![O; volumes],
            slope: ([O; 6], O),
            from_slope: [O; 3],
            from: [O; 6],
            h: O,
            elapsed: O,
            acceleration: [O; 3],
        };
        // The step before each item
        let mut steps = tape.items.iter().rev().filter_map(|item| match item {
            Item::Step(record) => Some(&**record),
            _ => None,
        });
        let mut last = steps.next();
        for item in tape.items.iter().rev() {
            match item {
                Item::Step(record) => {
                    self.pull_step(record, tape, &mut back, gradient);
                    last = steps.next();
                }
                Item::Event(l, event) => {
                    let now = last.map_or(initial, |record| &record.to.s);
                    self.pull_event(event, *l as usize, last, now, &mut back, gradient.shared);
                }
                Item::Sample(number, weight, margins) => {
                    let (s, t, by) = loss(*number);
                    let diverged = last.map_or([false; L], |record| record.diverged);
                    let by = lanes(|l| if diverged[l] { 0.0 } else { by[l] });
                    for l in 0..L {
                        for c in 0..6 {
                            back.s[c][l] += s[c][l];
                        }
                        back.t[l] += t[l];
                        if by[l] == 0.0 {
                            continue;
                        }
                        let pass = |v: usize| sigmoid(margins[v][l] / self.width);
                        back.weight[l] += by[l] * (0..volumes).map(pass).product::<f64>();
                        for v in 0..volumes {
                            let own = pass(v);
                            let slope = own * (1.0 - own) / self.width;
                            if slope != 0.0 {
                                let others = (0..volumes).filter(|&u| u != v).map(pass);
                                back.margins[v][l] +=
                                    by[l] * weight[l] * others.product::<f64>() * slope;
                            }
                        }
                    }
                }
            }
        }
        (back.s, back.t)
    }

    /// Cross an interval with steps whose size follows from the largest error.
    /// Returns the sizes.
    fn adapt(&self, chunks: &mut [Vec<Walker>], number: usize) -> Result<Sizes, String> {
        let plan = &self.plan;
        let interval = &plan.intervals[number];
        let forces = plan.active_forces(interval);
        let length = interval.target - interval.start;
        let (mut h, mut z) = (plan.first_step.min(length), interval.start);
        chunks
            .par_iter_mut()
            .flatten_iter()
            .for_each(|walker| walker.prepare(&forces));
        let (mut trials, mut sizes) = (0, vec![]);
        loop {
            let remaining = interval.target - z;
            // Stretch the final step a little rather than leave a sliver behind
            let last = h >= remaining * (1.0 - 1e-9);
            if last {
                h = remaining;
            }
            trials += 1;
            if trials > 100_000 {
                return Err("adaptive integration needed more than 100000 steps".into());
            }
            let (all_ok, error) = chunks
                .par_iter_mut()
                .flatten_iter()
                .map(|walker| walker.try_step(self, &forces, h, None))
                .reduce(
                    || (true, 0.0),
                    |a, b| (a.0 && b.0, if a.1 >= b.1 { a.1 } else { b.1 }),
                );
            // Retry with a shorter step before giving up on a trajectory
            if !all_ok && h > length / 1024.0 {
                h *= 0.2;
                continue;
            }
            let (taken, accepted) = (h, error <= 1.0);
            if !accepted && h <= 1e-9 {
                return Err("the requested tolerance cannot be met with steps of 1 nm; \
                            increase rtol or atol"
                    .into());
            }
            h *= plan.growth(error);
            let first = sizes.is_empty();
            chunks.par_iter_mut().flatten_iter().for_each(|walker| {
                walker.drop_invalid();
                if accepted {
                    walker.finish_step(self, number, taken, 0.0, (first, last), 0, &mut None);
                }
            });
            if accepted {
                z += taken;
                sizes.push(taken);
                if last {
                    break;
                }
            }
        }
        chunks
            .par_iter_mut()
            .flatten_iter()
            .for_each(|walker| walker.end_interval(self, number, &mut None));
        Ok(sizes)
    }

    /// Propagate all particles. Returns the walkers and the adaptive step sizes.
    fn run(&self, states: &[State], times: &[f64]) -> Result<(Vec<Walker>, Vec<Sizes>), String> {
        let intervals = self.plan.intervals.len();
        let size = share_size(times.len());
        let mut chunks: Vec<Vec<Walker>> = states
            .par_chunks(size)
            .zip(times.par_chunks(size))
            .enumerate()
            .map(|(i, (states, times))| {
                states
                    .chunks(L)
                    .zip(times.chunks(L))
                    .enumerate()
                    .map(|(j, (states, times))| {
                        let mut walker = Walker::new(self, i * size + j * L, states, times);
                        walker.start(self, &mut None);
                        walker
                    })
                    .collect()
            })
            .collect();
        let mut sizes = vec![vec![]; intervals];
        let adaptive =
            |i: usize| self.plan.tolerance.is_some() && self.plan.intervals[i].constant.is_none();
        let mut next = 0;
        while next < intervals {
            if adaptive(next) {
                sizes[next] = self.adapt(&mut chunks, next)?;
                next += 1;
                continue;
            }
            // The next steps do not depend on other particles
            let end = (next..intervals)
                .find(|&i| adaptive(i))
                .unwrap_or(intervals);
            chunks.par_iter_mut().flatten_iter().for_each(|walker| {
                for number in next..end {
                    walker.cross(self, number, &[], None, &mut None);
                }
            });
            next = end;
        }
        Ok((chunks.into_iter().flatten().collect(), sizes))
    }
}

/// Particles per task: enough tasks to share the work. This does not depend on the
/// number of threads, so that sums over particles do not either.
fn share_size(n: usize) -> usize {
    (n / 128).clamp(8, 1024).next_multiple_of(L)
}

fn parse(plan: &Bound<'_, PyDict>, n: usize) -> PyResult<Smooth> {
    Ok(Smooth {
        plan: parse_plan(plan, n)?,
        width: get(plan, "smooth_width")?,
        record_path: get(plan, "record_path")?,
    })
}

fn rows(states: &[f64], n: usize) -> PyResult<&[State]> {
    if states.len() != 6 * n || n == 0 || n > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "states must have shape [N, 6] and times [N]",
        ));
    }
    Ok(states.as_chunks::<6>().0)
}

/// Propagate particles; see `centrex_trajectories/_rust_backend.py`.
#[pyfunction]
pub fn propagate_smooth<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
    plan: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let times = times.as_slice()?;
    let n = times.len();
    let states = rows(states.as_slice()?, n)?;
    let run = parse(&plan, n)?;
    let pool = thread_pool(get(&plan, "threads")?).map_err(PyRuntimeError::new_err)?;
    type Output = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>);
    let solve = || -> Result<(Vec<Walker>, Vec<Sizes>, usize, Output), String> {
        let (walkers, sizes) = run.run(states, times)?;
        let count = walkers[0].samples.len();
        let mut s = vec![0.0; 6 * n * count];
        let mut t = vec![0.0; n * count];
        let mut weight = vec![0.0; n * count];
        let mut hard = vec![false; n * count];
        s.par_chunks_mut(6 * n)
            .zip(t.par_chunks_mut(n))
            .zip(weight.par_chunks_mut(n))
            .zip(hard.par_chunks_mut(n))
            .enumerate()
            .for_each(|(k, (((s, t), weight), hard))| {
                for (i, walker) in walkers.iter().enumerate() {
                    let sample = &walker.samples[k];
                    for l in 0..walker.count {
                        let row = i * L + l;
                        s[6 * row..6 * row + 6].copy_from_slice(&lane(&sample.s, l));
                        t[row] = sample.t[l];
                        weight[row] = sample.weight[l];
                        hard[row] = sample.hard[l];
                    }
                }
            });
        Ok((walkers, sizes, count, (s, t, weight, hard)))
    };
    let (walkers, sizes, count, (s, t, weight, hard)) = py
        .detach(|| pool.install(solve))
        .map_err(PyRuntimeError::new_err)?;
    let diverged_at: Vec<u32> = walkers
        .iter()
        .flat_map(|walker| &walker.diverged_at[..walker.count])
        .copied()
        .collect();
    let steps: Vec<usize> = run
        .plan
        .intervals
        .iter()
        .zip(&sizes)
        .map(|(interval, sizes)| {
            if sizes.is_empty() {
                interval.steps
            } else {
                sizes.len()
            }
        })
        .collect();
    let result = PyDict::new(py);
    result.set_item("states", s.into_pyarray(py).reshape([count, n, 6])?)?;
    result.set_item("times", t.into_pyarray(py).reshape([count, n])?)?;
    result.set_item("weights", weight.into_pyarray(py).reshape([count, n])?)?;
    result.set_item("hard", hard.into_pyarray(py).reshape([count, n])?)?;
    result.set_item("diverged_at", diverged_at.into_pyarray(py))?;
    let warned: usize = walkers.iter().map(|walker| walker.warned).sum();
    result.set_item("warned", warned)?;
    result.set_item("steps", steps)?;
    result.set_item("sizes", sizes)?;
    Ok(result)
}

type Gradients<'py> = (
    Bound<'py, numpy::PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, numpy::PyArray2<f64>>,
);

/// Gradient of a loss, given its gradient `by_states` `[K, 6 N]`, `by_times` and
/// `by_weights` `[K, N]` by the outputs of `propagate_smooth`. Returns that by the
/// initial states and times, the shared parameters and those of every particle.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn pull_smooth<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
    plan: Bound<'py, PyDict>,
    needed: Vec<bool>,
    sizes: Vec<Sizes>,
    diverged_at: PyReadonlyArray1<'py, u32>,
    by_states: PyReadonlyArray2<'py, f64>,
    by_times: PyReadonlyArray2<'py, f64>,
    by_weights: PyReadonlyArray2<'py, f64>,
) -> PyResult<Gradients<'py>> {
    let times = times.as_slice()?;
    let n = times.len();
    let states = rows(states.as_slice()?, n)?;
    let run = parse(&plan, n)?;
    let pool = thread_pool(get(&plan, "threads")?).map_err(PyRuntimeError::new_err)?;
    let slots: usize = get(&plan, "own_parameters")?;
    let (by_states, by_times) = (by_states.as_slice()?, by_times.as_slice()?);
    let by_weights = by_weights.as_slice()?;
    let diverged_at = diverged_at.as_slice()?;
    let samples = by_times.len() / n;
    let expected = 1 + if run.record_path {
        let steps = |(interval, sizes): (&Interval, &Sizes)| match sizes.len() {
            0 => interval.steps,
            count => count,
        };
        run.plan.intervals.iter().zip(&sizes).map(steps).sum()
    } else {
        run.plan.intervals.iter().filter(|i| i.sample).count()
    };
    if sizes.len() != run.plan.intervals.len()
        || diverged_at.len() != n
        || by_states.len() != 6 * by_times.len()
        || by_weights.len() != by_times.len()
        || samples != expected
    {
        return Err(PyValueError::new_err("inputs do not fit the propagation"));
    }
    let size = share_size(n);
    let solve = || {
        let mut on_states = vec![0.0; 6 * n];
        let mut on_times = vec![0.0; n];
        let mut own = vec![0.0; n * slots];
        let tasks: Vec<Vec<f64>> = on_states
            .par_chunks_mut(6 * size)
            .zip(on_times.par_chunks_mut(size))
            .zip(
                own.par_chunks_mut((size * slots).max(1)).chain(
                    // Without own parameters there are no chunks of them
                    rayon::iter::repeat_n((), if slots == 0 { n.div_ceil(size) } else { 0 })
                        .map(|_| &mut [][..]),
                ),
            )
            .enumerate()
            .map_init(
                Tape::default,
                |tape, (task, ((on_states, on_times), own))| {
                    let mut shared = vec![0.0; needed.len()];
                    let count = on_times.len();
                    for from in (0..count).step_by(L) {
                        let first = task * size + from;
                        let here = first..first + L.min(count - from);
                        let mut walker =
                            Walker::new(&run, first, &states[here.clone()], &times[here.clone()]);
                        let initial = walker.now.s;
                        tape.items.clear();
                        tape.stages.clear();
                        let mut record = Some(&mut *tape);
                        walker.start(&run, &mut record);
                        for (number, sizes) in sizes.iter().enumerate() {
                            let known = Some(&diverged_at[here.clone()]);
                            walker.cross(&run, number, sizes, known, &mut record);
                        }
                        let lanes = here.len();
                        let used = |f: &dyn Fn(usize) -> f64| -> V {
                            std::array::from_fn(|l| if l < lanes { f(first + l) } else { 0.0 })
                        };
                        let loss = |k: usize| {
                            let states = std::array::from_fn(|c| {
                                used(&|row| by_states[6 * (k * n + row) + c])
                            });
                            (
                                states,
                                used(&|row| by_times[k * n + row]),
                                used(&|row| by_weights[k * n + row]),
                            )
                        };
                        let mut own_block = vec![O; slots];
                        let mut gradient = Gradient {
                            shared: &mut shared,
                            own: &mut own_block,
                            needed: &needed,
                        };
                        let (s, t) = run.pull_block(tape, &initial, &loss, &mut gradient);
                        for l in 0..lanes {
                            on_states[6 * (from + l)..][..6].copy_from_slice(&lane(&s, l));
                            on_times[from + l] = t[l];
                            for slot in 0..slots {
                                own[(from + l) * slots + slot] = own_block[slot][l];
                            }
                        }
                    }
                    shared
                },
            )
            .collect();
        let mut shared = vec![0.0; needed.len()];
        for task in &tasks {
            for (total, value) in shared.iter_mut().zip(task) {
                *total += value;
            }
        }
        (on_states, on_times, shared, own)
    };
    let (on_states, on_times, shared, own) = py.detach(|| pool.install(solve));
    Ok((
        on_states.into_pyarray(py).reshape([n, 6])?,
        on_times.into_pyarray(py),
        shared.into_pyarray(py),
        own.into_pyarray(py).reshape([n, slots])?,
    ))
}
