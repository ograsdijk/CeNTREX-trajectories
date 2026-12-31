//! Compiled counterpart of `propagate_z_hard` for the built-in elements.
//!
//! Python validates the input and plans the intervals; see `_rust_backend.py`.
//! Particles are independent, so chunks of them run in parallel. Only adaptive
//! steps, whose size is shared by all particles, make the chunks wait for each other.

#![allow(clippy::needless_range_loop)] // loops over lanes and components are clearer

mod contact;
mod exact;
mod forces;
mod geometry;
mod pull;
mod smooth;
mod step;
mod tableau;

use contact::{ballistic, Contact, Path};
use forces::{optional, parse_force, Force, L, V};
use geometry::{Aperture, State, Volume};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use step::{Block, Tolerance};
use tableau::Tableau;

/// Threads of this process, with its ID and their number
static POOL: Mutex<Option<(u32, usize, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

/// Get `threads` worker threads. They do not exist in a forked copy of a process
/// that already started them, and waiting for them would hang, so it starts its own.
fn thread_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let id = std::process::id();
    let mut current = POOL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((owner, count, pool)) = &*current {
        if (*owner, *count) == (id, threads) {
            return Ok(pool.clone());
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| error.to_string())?;
    let pool = Arc::new(pool);
    if let Some((owner, _, old)) = current.replace((id, threads, pool.clone())) {
        if owner != id {
            std::mem::forget(old);
        }
    }
    Ok(pool)
}

/// Number of processors that this process may use.
#[pyfunction]
fn processors() -> usize {
    std::thread::available_parallelism().map_or(1, |count| count.get())
}

const NO_PARTICLE: State = [f64::NAN; 6];

/// How the volumes of an interval are checked
#[derive(PartialEq, Clone, Copy)]
enum Check {
    Nothing,
    Exact,
    Probes,
    Nodes,
}

struct Interval {
    start: f64,
    target: f64,
    steps: usize,
    forces: Vec<usize>,
    volumes: Vec<usize>,
    check: Check,
    /// Elements that hold a point of the end plane
    end_volumes: Vec<usize>,
    end_apertures: Vec<usize>,
    sample: bool,
    /// Total acceleration if it is constant
    constant: Option<[f64; 3]>,
    /// Index of the parameters `start` and `target`, for gradients
    base: usize,
}

struct Plan {
    forces: Vec<Force>,
    volumes: Vec<Volume>,
    apertures: Vec<Aperture>,
    tilted: Vec<usize>,
    /// Elements that hold a point of the start plane
    start_volumes: Vec<usize>,
    start_apertures: Vec<usize>,
    intervals: Vec<Interval>,
    tableau: &'static Tableau,
    tolerance: Option<Tolerance>,
    first_step: f64,
    substeps: usize,
}

/// Particles alive after the checks of an output plane
#[derive(Default)]
struct Sample {
    rows: Vec<u32>,
    states: Vec<State>,
    times: Vec<f64>,
}

/// Consecutive source particles, propagated by one thread at a time
struct Chunk {
    rows: Vec<u32>,
    s: Vec<State>,
    t: Vec<f64>,
    /// Derivative at the current states, for numerical steps
    d: Vec<State>,
    w: Vec<f64>,
    /// The step being taken
    next: Vec<Path>,
    ok: Vec<bool>,
    lost: Vec<(u32, Contact)>,
    samples: Vec<Sample>,
    /// Particles at the start and steps taken, for each interval
    progress: Vec<(usize, usize)>,
    probes: Vec<f64>,
}

impl Chunk {
    fn new(first: usize, states: &[f64], times: &[f64]) -> Chunk {
        let n = times.len();
        Chunk {
            rows: (first as u32..(first + n) as u32).collect(),
            s: states.as_chunks::<6>().0.to_vec(),
            t: times.to_vec(),
            d: vec![[0.0; 6]; n],
            w: vec![0.0; n],
            next: Vec::with_capacity(n),
            ok: Vec::with_capacity(n),
            lost: vec![],
            samples: vec![],
            progress: vec![],
            probes: vec![],
        }
    }

    /// Remove every particle for which `find` returns a contact.
    fn reject(&mut self, mut find: impl FnMut(&Chunk, usize) -> Option<Contact>) {
        let mut kept = 0;
        for i in 0..self.rows.len() {
            if let Some(contact) = find(self, i) {
                self.lost.push((self.rows[i], contact));
                continue;
            }
            if kept != i {
                self.rows[kept] = self.rows[i];
                self.s[kept] = self.s[i];
                self.t[kept] = self.t[i];
                self.d[kept] = self.d[i];
                self.w[kept] = self.w[i];
            }
            kept += 1;
        }
        self.rows.truncate(kept);
        self.s.truncate(kept);
        self.t.truncate(kept);
        self.d.truncate(kept);
        self.w.truncate(kept);
    }

    /// Check the elements on a plane, volumes first.
    fn check_plane(&mut self, plan: &Plan, volumes: &[usize], apertures: &[usize]) {
        if volumes.is_empty() && apertures.is_empty() {
            return;
        }
        self.reject(|chunk, i| {
            let state = chunk.s[i];
            let (kind, index) = volumes
                .iter()
                .find(|&&v| plan.volumes[v].margin(&state) < 0.0)
                .map(|&v| (2, v))
                .or_else(|| {
                    let blocked = |a: &&usize| !plan.apertures[**a].accepts(&state);
                    apertures.iter().find(blocked).map(|&a| (1, a))
                })?;
            Some(Contact {
                kind,
                index: index as i64,
                state,
                time: chunk.t[i],
            })
        });
    }

    fn check_start(&mut self, plan: &Plan, volumes: &[usize], apertures: &[usize]) {
        self.check_plane(plan, volumes, apertures);
        let on_plane = |a: &Aperture, s: &State| a.distance(s).abs() <= 1e-12 && !a.accepts(s);
        self.reject(|chunk, i| {
            let state = chunk.s[i];
            let hit = plan
                .tilted
                .iter()
                .find(|&&a| on_plane(&plan.apertures[a], &state))?;
            Some(Contact {
                kind: 1,
                index: *hit as i64,
                state,
                time: chunk.t[i],
            })
        });
        self.save();
    }

    fn save(&mut self) {
        self.samples.push(Sample {
            rows: self.rows.clone(),
            states: self.s.clone(),
            times: self.t.clone(),
        });
    }

    fn block(&self, from: usize) -> Block {
        let mut block = Block {
            s: [[0.0; L]; 6],
            d: [[0.0; L]; 6],
            w: [0.0; L],
            rows: [0; L],
        };
        for l in 0..L {
            // The last particle fills up an incomplete block
            let i = (from + l).min(self.rows.len() - 1);
            for c in 0..6 {
                block.s[c][l] = self.s[i][c];
                block.d[c][l] = self.d[i][c];
            }
            block.w[l] = self.w[i];
            block.rows[l] = self.rows[i];
        }
        block
    }

    /// Evaluate the derivative that the first numerical step needs.
    fn prepare(&mut self, forces: &[&Force]) {
        for from in (0..self.rows.len()).step_by(L) {
            let block = self.block(from);
            let (d, w): ([V; 6], V) = step::start(forces, &block.s, &block.rows);
            for l in 0..L.min(self.rows.len() - from) {
                self.d[from + l] = std::array::from_fn(|c| d[c][l]);
                self.w[from + l] = w[l];
            }
        }
    }

    /// Compute a numerical step for all particles without moving them. Returns
    /// whether all are valid and the largest error among the valid ones.
    fn try_step(&mut self, plan: &Plan, forces: &[&Force], h: f64) -> (bool, f64) {
        self.next.clear();
        self.ok.clear();
        let (mut all_ok, mut largest) = (true, 0.0_f64);
        for from in (0..self.rows.len()).step_by(L) {
            let block = self.block(from);
            let end = step::step(
                forces,
                plan.tableau,
                &block,
                h,
                plan.tolerance.as_ref(),
                None,
            );
            for l in 0..L.min(self.rows.len() - from) {
                let i = from + l;
                self.next.push(Path {
                    s0: self.s[i],
                    s1: std::array::from_fn(|c| end.s[c][l]),
                    d0: self.d[i],
                    d1: std::array::from_fn(|c| end.d[c][l]),
                    t0: self.t[i],
                    t1: self.t[i] + end.dt[l],
                    w0: self.w[i],
                    w1: end.w[l],
                    h,
                });
                self.ok.push(end.ok[l]);
                all_ok &= end.ok[l];
                if end.ok[l] {
                    largest = if end.error[l] <= largest {
                        largest
                    } else {
                        end.error[l]
                    };
                }
            }
        }
        (all_ok, largest)
    }

    /// Compute an exact step under constant acceleration.
    fn exact_step(&mut self, a: &[f64; 3], h: f64) {
        self.next.clear();
        self.ok.clear();
        for (s, &t) in self.s.iter().zip(&self.t) {
            let discriminant = s[5] * s[5] + 2.0 * a[2] * h;
            let elapsed = 2.0 * h / (s[5] + discriminant.max(0.0).sqrt());
            let end = ballistic(s, a, elapsed);
            let slope = |s: &State| {
                let w = 1.0 / s[5];
                ([s[3] * w, s[4] * w, 1.0, a[0] * w, a[1] * w, a[2] * w], w)
            };
            let ((d0, w0), (d1, w1)) = (slope(s), slope(&end));
            self.next.push(Path {
                s0: *s,
                s1: end,
                d0,
                d1,
                t0: t,
                t1: t + elapsed,
                w0,
                w1,
                h,
            });
            self.ok.push(
                discriminant > 0.0
                    && discriminant.is_finite()
                    && elapsed.is_finite()
                    && elapsed >= 0.0
                    && end[5].is_finite()
                    && end[5] > 0.0,
            );
        }
    }

    /// Move the particles to the end of the computed step and remove those that
    /// left the force's range or touched something, by their first contact.
    fn finish_step(
        &mut self,
        plan: &Plan,
        interval: &Interval,
        volumes: &[(i64, &Volume)],
        last: bool,
    ) {
        let mut next = std::mem::take(&mut self.next);
        let ok = std::mem::take(&mut self.ok);
        let mut probes = std::mem::take(&mut self.probes);
        for (i, path) in next.iter_mut().enumerate() {
            if last {
                path.s1[2] = interval.target;
            }
            self.s[i] = path.s1;
            self.t[i] = path.t1;
            self.d[i] = path.d1;
            self.w[i] = path.w1;
        }
        let checks = !plan.tilted.is_empty() || interval.check != Check::Nothing;
        if checks || !ok.iter().all(|&ok| ok) {
            self.reject(|chunk, i| {
                let path = &next[i];
                if !ok[i] {
                    return Some(Contact {
                        kind: 3,
                        index: -1,
                        state: path.s0,
                        time: path.t0,
                    });
                }
                let mut first: Option<Contact> = None;
                let mut offer = |contact: Contact| {
                    if first.as_ref().is_none_or(|first| contact.time < first.time) {
                        first = Some(contact);
                    }
                };
                for &index in &plan.tilted {
                    let aperture = &plan.apertures[index];
                    let crossing = match &interval.constant {
                        Some(a) => path
                            .exact_crossing(aperture, a)
                            .map(|elapsed| path.ballistic(a, elapsed)),
                        None => path
                            .crossing(aperture, plan.substeps)
                            .map(|fraction| path.at(fraction)),
                    };
                    if let Some((state, time)) = crossing {
                        if !aperture.accepts(&state) {
                            offer(Contact {
                                kind: 1,
                                index: index as i64,
                                state,
                                time,
                            });
                        }
                    }
                }
                match interval.check {
                    Check::Nothing => {}
                    Check::Exact => {
                        let a = interval.constant.unwrap_or_default();
                        for &(index, volume) in volumes {
                            let duration = path.t1 - path.t0;
                            if let Some(tau) = exact::first_hit(volume, &path.s0, &a, duration) {
                                let (state, time) = path.ballistic(&a, tau);
                                offer(Contact {
                                    kind: 2,
                                    index,
                                    state,
                                    time,
                                });
                            }
                        }
                    }
                    Check::Probes => {
                        if let Some(contact) =
                            path.volume_contact(volumes, plan.substeps, &mut probes)
                        {
                            offer(contact);
                        }
                    }
                    Check::Nodes => {
                        let state = chunk.s[i];
                        if let Some(&(index, _)) = volumes
                            .iter()
                            .find(|(_, volume)| volume.margin(&state) < 0.0)
                        {
                            offer(Contact {
                                kind: 2,
                                index,
                                state,
                                time: chunk.t[i],
                            });
                        }
                    }
                }
                first
            });
        }
        (self.next, self.ok, self.probes) = (next, ok, probes);
    }

    fn end_interval(&mut self, plan: &Plan, interval: &Interval) {
        self.check_plane(plan, &interval.end_volumes, &interval.end_apertures);
        if interval.sample {
            self.save();
        }
    }

    /// Cross an interval with exact or fixed steps.
    fn run_fixed(&mut self, plan: &Plan, interval: &Interval) {
        self.progress.push((self.rows.len(), 0));
        let forces = plan.active_forces(interval);
        let volumes = plan.active_volumes(interval);
        let h = (interval.target - interval.start) / interval.steps as f64;
        if interval.constant.is_none() {
            self.prepare(&forces);
        }
        for number in 1..=interval.steps {
            if self.rows.is_empty() {
                break;
            }
            match &interval.constant {
                Some(a) => self.exact_step(a, h),
                None => {
                    self.try_step(plan, &forces, h);
                }
            }
            self.finish_step(plan, interval, &volumes, number == interval.steps);
            self.progress.last_mut().unwrap().1 = number;
        }
        self.end_interval(plan, interval);
    }
}

impl Plan {
    /// Factor for the next adaptive step size, given the error of this one
    fn growth(&self, error: f64) -> f64 {
        if error == 0.0 {
            return 5.0;
        }
        (0.9 * error.powf(-1.0 / (self.tableau.order + 1) as f64)).clamp(0.2, 5.0)
    }

    fn active_forces(&self, interval: &Interval) -> Vec<&Force> {
        interval.forces.iter().map(|&i| &self.forces[i]).collect()
    }

    fn active_volumes(&self, interval: &Interval) -> Vec<(i64, &Volume)> {
        interval
            .volumes
            .iter()
            .map(|&i| (i as i64, &self.volumes[i]))
            .collect()
    }

    /// Cross an interval with steps whose size follows from the largest error.
    fn run_adaptive(&self, chunks: &mut [Chunk], interval: &Interval) -> Result<(), String> {
        let (forces, volumes) = (self.active_forces(interval), self.active_volumes(interval));
        let length = interval.target - interval.start;
        let (mut h, mut z) = (self.first_step.min(length), interval.start);
        chunks.par_iter_mut().for_each(|chunk| {
            chunk.progress.push((chunk.rows.len(), 0));
            chunk.prepare(&forces);
        });
        let (mut trials, mut last) = (0, false);
        while !last && chunks.iter().any(|chunk| !chunk.rows.is_empty()) {
            let remaining = interval.target - z;
            // Stretch the final step a little rather than leave a sliver behind
            last = h >= remaining * (1.0 - 1e-9);
            if last {
                h = remaining;
            }
            trials += 1;
            if trials > 100_000 {
                return Err("adaptive integration needed more than 100000 steps".into());
            }
            let (all_ok, error) = chunks
                .par_iter_mut()
                .map(|chunk| chunk.try_step(self, &forces, h))
                .reduce(
                    || (true, 0.0),
                    |a, b| (a.0 && b.0, if a.1 >= b.1 { a.1 } else { b.1 }),
                );
            // Retry with a shorter step before giving up on a trajectory
            if !all_ok && h > length / 1024.0 {
                h *= 0.2;
                last = false;
                continue;
            }
            let (taken, accepted) = (h, error <= 1.0);
            if !accepted && h <= 1e-9 {
                return Err("the requested tolerance cannot be met with steps of 1 nm; \
                            increase rtol or atol"
                    .into());
            }
            h *= self.growth(error);
            if !accepted {
                last = false;
                continue;
            }
            z += taken;
            chunks.par_iter_mut().for_each(|chunk| {
                chunk.progress.last_mut().unwrap().1 += 1;
                chunk.finish_step(self, interval, &volumes, last);
            });
        }
        chunks
            .par_iter_mut()
            .for_each(|chunk| chunk.end_interval(self, interval));
        Ok(())
    }
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing {key}")))?
        .extract::<T>()
        .map_err(Into::into)
}

fn parse_interval(d: &Bound<'_, PyDict>, plan: &Plan) -> PyResult<Interval> {
    let within = |items: Vec<usize>, count: usize| {
        if items.iter().all(|&i| i < count) {
            Ok(items)
        } else {
            Err(PyValueError::new_err("element index out of range"))
        }
    };
    let forces: Vec<usize> = within(get(d, "forces")?, plan.forces.len())?;
    let check: String = get(d, "check")?;
    let constant = forces.iter().try_fold([0.0; 3], |sum: [f64; 3], &i| {
        plan.forces[i]
            .constant()
            .map(|a| std::array::from_fn(|c| sum[c] + a[c]))
    });
    Ok(Interval {
        start: get(d, "start")?,
        target: get(d, "target")?,
        steps: get::<usize>(d, "steps")?.max(1),
        forces,
        volumes: within(get(d, "volumes")?, plan.volumes.len())?,
        check: match check.as_str() {
            "none" => Check::Nothing,
            "exact" => Check::Exact,
            "probes" => Check::Probes,
            "nodes" => Check::Nodes,
            other => return Err(PyValueError::new_err(format!("unknown check {other}"))),
        },
        end_volumes: within(get(d, "end_volumes")?, plan.volumes.len())?,
        end_apertures: within(get(d, "end_apertures")?, plan.apertures.len())?,
        sample: get(d, "sample")?,
        constant,
        base: optional(d, "base")?.unwrap_or(0),
    })
}

fn parse_plan(plan: &Bound<'_, PyDict>, n: usize) -> PyResult<Plan> {
    let dicts = |key: &str| get::<Vec<Bound<'_, PyDict>>>(plan, key);
    let integrator: String = get(plan, "integrator")?;
    let tolerance: Option<(f64, f64)> = get(plan, "tolerance")?;
    let mut run = Plan {
        forces: dicts("forces")?
            .iter()
            .map(|d| parse_force(d, n))
            .collect::<PyResult<_>>()?,
        volumes: dicts("volumes")?
            .iter()
            .map(Volume::parse)
            .collect::<PyResult<_>>()?,
        apertures: dicts("apertures")?
            .iter()
            .map(Aperture::parse)
            .collect::<PyResult<_>>()?,
        tilted: get(plan, "tilted_apertures")?,
        start_volumes: get(plan, "start_volumes")?,
        start_apertures: get(plan, "start_apertures")?,
        intervals: vec![],
        tableau: match integrator.as_str() {
            "rk4" => &tableau::RK4,
            "rk45" => &tableau::RK45,
            "dop853" => &tableau::DOP853,
            other => return Err(PyValueError::new_err(format!("unknown integrator {other}"))),
        },
        tolerance: tolerance.map(|(rtol, atol)| Tolerance { rtol, atol }),
        first_step: get(plan, "first_step")?,
        substeps: get(plan, "substeps")?,
    };
    run.intervals = dicts("intervals")?
        .iter()
        .map(|d| parse_interval(d, &run))
        .collect::<PyResult<Vec<_>>>()?;
    if run.start_volumes.iter().any(|&i| i >= run.volumes.len())
        || run
            .start_apertures
            .iter()
            .chain(&run.tilted)
            .any(|&i| i >= run.apertures.len())
    {
        return Err(PyValueError::new_err("element index out of range"));
    }
    Ok(run)
}

type SampleArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Propagate particles; see `centrex_trajectories/_rust_backend.py`.
#[pyfunction]
fn propagate<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
    plan: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let (states, times) = (states.as_slice()?, times.as_slice()?);
    let n = times.len();
    if states.len() != 6 * n || n > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "states must have shape [N, 6] and times [N]",
        ));
    }
    let run = parse_plan(&plan, n)?;
    let threads: usize = get(&plan, "threads")?;
    let solve = || -> Result<Vec<Chunk>, String> {
        // Small enough to share the work, large enough to keep blocks full
        let size = (n / (4 * rayon::current_num_threads()))
            .clamp(64, 1024)
            .next_multiple_of(L);
        let mut chunks: Vec<Chunk> = states
            .par_chunks(6 * size)
            .zip(times.par_chunks(size))
            .enumerate()
            .map(|(i, (states, times))| Chunk::new(i * size, states, times))
            .collect();
        let start =
            |chunk: &mut Chunk| chunk.check_start(&run, &run.start_volumes, &run.start_apertures);
        if run.tolerance.is_none() {
            chunks.par_iter_mut().for_each(|chunk| {
                start(chunk);
                for interval in &run.intervals {
                    chunk.run_fixed(&run, interval);
                }
                // Only the results are still needed. The next chunk reuses the memory.
                chunk.rows = vec![];
                chunk.s = vec![];
                chunk.t = vec![];
                chunk.d = vec![];
                chunk.w = vec![];
                chunk.next = vec![];
                chunk.ok = vec![];
                chunk.probes = vec![];
            });
        } else {
            chunks.par_iter_mut().for_each(start);
            for interval in &run.intervals {
                if interval.constant.is_some() {
                    chunks
                        .par_iter_mut()
                        .for_each(|chunk| chunk.run_fixed(&run, interval));
                } else {
                    run.run_adaptive(&mut chunks, interval)?;
                }
            }
        }
        Ok(chunks)
    };
    let chunks = py.detach(|| thread_pool(threads)?.install(solve));
    let chunks = chunks.map_err(PyRuntimeError::new_err)?;

    let mut kind = vec![0_i8; n];
    let mut index = vec![-1_i64; n];
    let mut lost_states = vec![NO_PARTICLE; n];
    let mut lost_times = vec![f64::NAN; n];
    for (row, contact) in chunks.iter().flat_map(|chunk| &chunk.lost) {
        let row = *row as usize;
        kind[row] = contact.kind;
        index[row] = contact.index;
        lost_states[row] = contact.state;
        lost_times[row] = contact.time;
    }
    let progress: Vec<(usize, usize)> = (0..run.intervals.len())
        .map(|i| {
            chunks.iter().fold((0, 0), |sum, chunk| {
                let (alive, steps) = chunk.progress[i];
                (sum.0 + alive, sum.1.max(steps))
            })
        })
        .collect();
    let count = 1 + run
        .intervals
        .iter()
        .filter(|interval| interval.sample)
        .count();
    let samples = (0..count)
        .map(|i| -> PyResult<SampleArrays<'py>> {
            let parts = || chunks.iter().map(move |chunk| &chunk.samples[i]);
            let rows: Vec<i64> = parts()
                .flat_map(|part| &part.rows)
                .map(|&r| r as i64)
                .collect();
            let states: Vec<f64> = parts()
                .flat_map(|part| part.states.as_flattened())
                .copied()
                .collect();
            let times: Vec<f64> = parts().flat_map(|part| &part.times).copied().collect();
            let shape = [rows.len(), 6];
            Ok((
                rows.into_pyarray(py),
                states.into_pyarray(py).reshape(shape)?,
                times.into_pyarray(py),
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;

    let result = PyDict::new(py);
    result.set_item("kind", kind.into_pyarray(py))?;
    result.set_item("index", index.into_pyarray(py))?;
    result.set_item(
        "lost_states",
        lost_states
            .into_flattened()
            .into_pyarray(py)
            .reshape([n, 6])?,
    )?;
    result.set_item("lost_times", lost_times.into_pyarray(py))?;
    result.set_item("progress", progress)?;
    result.set_item("samples", samples)?;
    Ok(result)
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(propagate, m)?)?;
    m.add_function(wrap_pyfunction!(processors, m)?)?;
    m.add_function(wrap_pyfunction!(smooth::propagate_smooth, m)?)?;
    m.add_function(wrap_pyfunction!(smooth::pull_smooth, m)?)?;
    Ok(())
}
