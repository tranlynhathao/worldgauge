//! Draws a street made of 3D Gaussians as the car's camera would film it, and fits them to what it did film.

use crate::camera::{Camera, Vec2, Vec3};
use std::sync::{Mutex, PoisonError};
use std::{array, thread};

/// Soft ellipsoids. All slices are of the same length.
#[derive(Clone, Copy, Debug)]
pub struct Gaussians<'a> {
    /// What each belongs to: a place in the list of poses.
    pub thing: &'a [u16],
    /// Their centres, in metres, in the frame of that thing.
    pub place: &'a [[f32; 3]],
    /// Unit quaternions w, x, y, z.
    pub turn: &'a [[f32; 4]],
    /// The standard deviation along each of their own axes, in metres.
    pub size: &'a [[f32; 3]],
    pub opacity: &'a [f32],
    pub colour: &'a [[f32; 3]],
}

/// Red, green and blue times the share of the pixel that is covered, that share, and the distance times that share.
pub type Pixel = [f32; 5];

/// 3 x 4, from a thing to the camera, in metres.
pub type Pose = [[f64; 4]; 3];

type Matrix = [Vec3; 3];

const TILE: usize = 32;
/// Standard deviations after which a Gaussian ends.
const END: f32 = 3.0;
/// Metres. What is closer is not drawn.
const NEAR: f64 = 0.2;
/// What is fainter is not drawn.
const FAINT: f32 = 1.0 / 255.0;

fn workers() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

fn matrix([w, x, y, z]: [f64; 4]) -> Matrix {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// How a Gaussian lands in the picture.
struct Flat {
    centre: Vec2,
    /// How far the centre moves for every metre along each axis of the thing's frame.
    slopes: [Vec3; 2],
    /// The Gaussian's own axes, as columns in the thing's frame.
    axes: Matrix,
    sizes: Vec3,
    /// The same axes in the picture, as long as the Gaussian is wide.
    arrows: [Vec2; 3],
    distance: f64,
}

impl Flat {
    fn of(gaussians: &Gaussians, index: usize, camera: &Camera, pose: &Pose) -> Option<Self> {
        let own = gaussians.place[index].map(f64::from);
        let place: Vec3 = array::from_fn(|r| (0..3).map(|k| pose[r][k] * own[k]).sum::<f64>() + pose[r][3]);
        let distance = libm::sqrt(place.iter().map(|v| v * v).sum());
        if distance < NEAR {
            return None;
        }
        let (centre, slopes) = camera.project_with_slopes(&place)?;
        let slopes = slopes.map(|s| array::from_fn(|c| (0..3).map(|r| s[r] * pose[r][c]).sum()));
        let axes = matrix(gaussians.turn[index].map(f64::from));
        let sizes = gaussians.size[index].map(f64::from);
        let arrows = array::from_fn(|a| {
            slopes.map(|slope: Vec3| (0..3).map(|k| slope[k] * axes[k][a]).sum::<f64>() * sizes[a])
        });
        Some(Self { centre, slopes, axes, sizes, arrows, distance })
    }
}

/// A Gaussian in the picture, ready to be drawn.
struct Ellipse {
    centre: [f32; 2],
    /// xx, xy and yy of the inverse of its covariance.
    inverse: [f32; 3],
    /// Half the width and the height of the rectangle around it.
    reach: [f32; 2],
    distance: f32,
    index: usize,
}

impl Ellipse {
    /// `blur` is added to the variances, in square pixels.
    fn of(gaussians: &Gaussians, index: usize, camera: &Camera, pose: &Pose, blur: f64) -> Option<Self> {
        if gaussians.opacity[index] < FAINT {
            return None;
        }
        let Flat { centre, arrows, distance, .. } = Flat::of(gaussians, index, camera, pose)?;
        let product = |p: usize, q: usize| arrows.iter().map(|a| a[p] * a[q]).sum::<f64>();
        let (xx, xy, yy) = (product(0, 0) + blur, product(0, 1), product(1, 1) + blur);
        let determinant = xx * yy - xy * xy;
        let reach = [xx, yy].map(|v| f64::from(END) * libm::sqrt(v));
        let inside = |i: usize| centre[i] + reach[i] > 0.0 && centre[i] - reach[i] < f64::from(camera.size()[i]);
        (determinant > 0.0 && inside(0) && inside(1)).then(|| Self {
            centre: centre.map(|v| v as f32),
            inverse: [yy / determinant, -xy / determinant, xx / determinant].map(|v| v as f32),
            reach: reach.map(|v| v as f32),
            distance: distance as f32,
            index,
        })
    }

    /// The pixels from `start` on, of `count`, that it touches along an axis.
    fn range(&self, axis: usize, start: usize, count: usize) -> std::ops::Range<usize> {
        let from = (self.centre[axis] - self.reach[axis] - start as f32).max(0.0) as usize;
        let to = (self.centre[axis] + self.reach[axis] - start as f32).max(0.0) as usize + 1;
        from.min(count)..to.min(count)
    }

    /// Calls `at(pixel of the tile, across, down, share of the opacity)` for every pixel inside.
    fn visit(&self, tile: &Tile, mut at: impl FnMut(usize, f32, f32, f32)) {
        let [xx, xy, yy] = self.inverse;
        let columns = self.range(0, tile.left, tile.across);
        // From one pixel to the next the share changes by a factor, and that factor always by the same one.
        let bend = (-xx).exp();
        for y in self.range(1, tile.top, tile.down) {
            let v = (tile.top + y) as f32 + 0.5 - self.centre[1];
            let u = (tile.left + columns.start) as f32 + 0.5 - self.centre[0];
            let mut share = (-0.5 * (xx * u * u + 2.0 * xy * u * v + yy * v * v)).exp();
            let mut step = (-0.5 * (xx * (2.0 * u + 1.0) + 2.0 * xy * v)).exp();
            for x in columns.clone() {
                if share > 0.011_109 {
                    at(y * TILE + x, (tile.left + x) as f32 + 0.5 - self.centre[0], v, share);
                }
                share *= step;
                step *= bend;
            }
        }
    }
}

/// A square of the picture, and the ellipses in it from the closest to the furthest.
struct Tile {
    left: usize,
    top: usize,
    across: usize,
    down: usize,
    ellipses: Vec<u32>,
}

/// What of the picture is covered by what.
struct Layout {
    ellipses: Vec<Ellipse>,
    tiles: Vec<Tile>,
}

impl Layout {
    fn of(gaussians: &Gaussians, camera: &Camera, poses: &[Option<Pose>], blur: f64) -> Self {
        let count = gaussians.place.len();
        let others = [
            gaussians.thing.len(),
            gaussians.turn.len(),
            gaussians.size.len(),
            gaussians.opacity.len(),
            gaussians.colour.len(),
        ];
        assert_eq!(others, [count; 5], "every Gaussian needs all of its properties");
        let share = count.div_ceil(workers()).max(1);
        let mut ellipses: Vec<Ellipse> = thread::scope(|scope| {
            let part = |first: usize| {
                let one = move |i| {
                    let pose = poses.get(usize::from(gaussians.thing[i]))?.as_ref()?;
                    Ellipse::of(gaussians, i, camera, pose, blur)
                };
                scope.spawn(move || (first..count.min(first + share)).filter_map(one).collect::<Vec<_>>())
            };
            let parts: Vec<_> = (0..count).step_by(share).map(part).collect();
            parts.into_iter().flat_map(|part| part.join().expect("no Gaussian makes this fail")).collect()
        });
        ellipses.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.index.cmp(&b.index)));

        let [width, height] = camera.size().map(|n| n as usize);
        let (across, down) = (width.div_ceil(TILE), height.div_ceil(TILE));
        let place = |i: usize| (i % across * TILE, i / across * TILE);
        let empty = |i: usize| {
            let (left, top) = place(i);
            Tile { left, top, across: TILE.min(width - left), down: TILE.min(height - top), ellipses: Vec::new() }
        };
        let mut tiles: Vec<Tile> = (0..across * down).map(empty).collect();
        for (i, ellipse) in ellipses.iter().enumerate() {
            let (columns, rows) = (ellipse.range(0, 0, width), ellipse.range(1, 0, height));
            if columns.is_empty() || rows.is_empty() {
                continue;
            }
            for y in rows.start / TILE..=(rows.end - 1) / TILE {
                for x in columns.start / TILE..=(columns.end - 1) / TILE {
                    tiles[y * across + x].ellipses.push(i as u32);
                }
            }
        }
        Self { ellipses, tiles }
    }

    /// Works on all tiles at once and returns what comes out of each, in their order.
    fn each<T: Send>(&self, work: impl Fn(&Tile) -> T + Sync) -> Vec<T> {
        let next = Mutex::new(self.tiles.iter().enumerate());
        let mut done: Vec<(usize, T)> = thread::scope(|scope| {
            let worker = || {
                let mut done = Vec::new();
                loop {
                    let tile = next.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((i, tile)) = tile else { return done };
                    done.push((i, work(tile)));
                }
            };
            let threads: Vec<_> = (0..workers()).map(|_| scope.spawn(worker)).collect();
            threads.into_iter().flat_map(|t| t.join().expect("no tile makes this fail")).collect()
        });
        done.sort_unstable_by_key(|(i, _)| *i);
        done.into_iter().map(|(_, value)| value).collect()
    }

    /// The ellipses of a tile, front to back, until nothing shines through any more.
    fn draw(&self, tile: &Tile, gaussians: &Gaussians) -> Vec<Pixel> {
        let mut pixels = vec![[0.0; 5]; TILE * TILE];
        for (drawn, ellipse) in tile.ellipses.iter().map(|&i| &self.ellipses[i as usize]).enumerate() {
            if drawn % 64 == 63 && is_full(tile, |i| 1.0 - pixels[i][3]) {
                break;
            }
            let (opacity, [red, green, blue]) =
                (gaussians.opacity[ellipse.index], gaussians.colour[ellipse.index]);
            ellipse.visit(tile, |i, _, _, share| {
                let share = share * opacity * (1.0 - pixels[i][3]);
                for (sum, value) in pixels[i].iter_mut().zip([red, green, blue, 1.0, ellipse.distance]) {
                    *sum += share * value;
                }
            });
        }
        pixels
    }
}

fn is_full(tile: &Tile, through: impl Fn(usize) -> f32) -> bool {
    (0..tile.down).all(|y| (0..tile.across).all(|x| through(y * TILE + x) < FAINT))
}

fn assemble<T: Copy>(layout: &Layout, pixels: &[Vec<T>], camera: &Camera, empty: T) -> Vec<T> {
    let [width, height] = camera.size().map(|n| n as usize);
    let mut picture = vec![empty; width * height];
    for (tile, pixels) in layout.tiles.iter().zip(pixels) {
        for y in 0..tile.down {
            picture[(tile.top + y) * width + tile.left..][..tile.across]
                .copy_from_slice(&pixels[y * TILE..][..tile.across]);
        }
    }
    picture
}

/// The picture, row by row. What is closer hides what is further away. Things without a pose are not there.
pub fn draw(gaussians: &Gaussians, camera: &Camera, poses: &[Option<Pose>], blur: f64) -> Vec<Pixel> {
    let layout = Layout::of(gaussians, camera, poses, blur);
    assemble(&layout, &layout.each(|tile| layout.draw(tile, gaussians)), camera, [0.0; 5])
}

/// A frame that the Gaussians should look like.
#[derive(Clone, Copy, Debug)]
pub struct Wanted<'a> {
    pub colour: &'a [[f32; 3]],
    /// How much each pixel counts.
    pub weight: &'a [f32],
    /// What is seen where no Gaussian is.
    pub behind: &'a [[f32; 3]],
}

/// How far each property may move in one step.
#[derive(Clone, Copy, Debug)]
pub struct Rates {
    /// As a share of the distance to the camera.
    pub place: f32,
    /// In radians.
    pub turn: f32,
    /// In the logarithm of the size.
    pub size: f32,
    /// In the logit of the opacity.
    pub opacity: f32,
    pub colour: f32,
}

/// How the error changes with a Gaussian in the picture: its colour, opacity, centre and inverse covariance.
type Slope = [f32; 9];
/// The same for what is fitted: its place, turn, size, opacity and colour.
const FITTED: usize = 13;

/// Gaussians that are being fitted to a video, step by step, with the method of Adam.
#[derive(Clone, Debug, Default)]
pub struct Fit {
    pub thing: Vec<u16>,
    pub place: Vec<[f32; 3]>,
    pub turn: Vec<[f32; 4]>,
    pub size: Vec<[f32; 3]>,
    pub opacity: Vec<f32>,
    pub colour: Vec<[f32; 3]>,
    /// Those whose shape is certain: only their colour changes.
    pub fixed: Vec<bool>,
    /// For each: how often it was seen, and the running means of its slopes and of their squares.
    past: Vec<(i32, [[f32; 2]; FITTED])>,
}

fn sign(v: f32) -> f32 {
    v / (v * v + 1e-4).sqrt()
}

/// The mean error of a picture, and how it changes with every pixel: of the colours, and of their edges.
fn compare(picture: &[Pixel], wanted: &Wanted, width: usize) -> (f64, Vec<[f32; 3]>) {
    const EDGES: f32 = 0.5;
    let left: Vec<[f32; 3]> = picture
        .iter()
        .zip(wanted.colour.iter().zip(wanted.behind))
        .map(|(p, (want, behind))| array::from_fn(|c| p[c] + (1.0 - p[3]) * behind[c] - want[c]))
        .collect();
    let (mut sum, mut count) = (0.0, 0.0);
    let mut slopes = vec![[0.0; 3]; left.len()];
    for (i, weight) in wanted.weight.iter().enumerate() {
        sum += f64::from(*weight) * left[i].iter().map(|v| f64::from(v.abs())).sum::<f64>() / 3.0;
        count += f64::from(*weight);
        for c in 0..3 {
            slopes[i][c] += weight * sign(left[i][c]);
        }
        for next in [(i % width + 1 < width).then_some(i + 1), Some(i + width)].into_iter().flatten() {
            if next < left.len() {
                let weight = EDGES * weight.min(wanted.weight[next]);
                for c in 0..3 {
                    let slope = weight * sign(left[next][c] - left[i][c]);
                    slopes[next][c] += slope;
                    slopes[i][c] -= slope;
                }
            }
        }
    }
    (sum / f64::max(count, 1.0), slopes)
}

impl Layout {
    /// The largest part that every ellipse of a tile has in one of its pixels.
    fn parts(&self, tile: &Tile, gaussians: &Gaussians) -> Vec<f32> {
        let mut through = [1.0_f32; TILE * TILE];
        let mut parts: Vec<f32> = Vec::new();
        for ellipse in tile.ellipses.iter().map(|&i| &self.ellipses[i as usize]) {
            if parts.len() % 64 == 63 && is_full(tile, |i| through[i]) {
                break;
            }
            let (opacity, mut most) = (gaussians.opacity[ellipse.index], 0.0_f32);
            ellipse.visit(tile, |i, _, _, share| {
                most = most.max(share * opacity * through[i]);
                through[i] *= 1.0 - share * opacity;
            });
            parts.push(most);
        }
        parts
    }

    /// How the error changes with every ellipse of a tile.
    fn blame(
        &self,
        tile: &Tile,
        gaussians: &Gaussians,
        wanted: &Wanted,
        slopes: &[[f32; 3]],
        width: usize,
    ) -> Vec<Slope> {
        let mut through = [1.0_f32; TILE * TILE];
        // For every ellipse and pixel: how much it covers, and how much of the light got that far.
        let (mut layers, mut drawn) = (Vec::new(), 0);
        for ellipse in tile.ellipses.iter().map(|&i| &self.ellipses[i as usize]) {
            if drawn % 64 == 63 && is_full(tile, |i| through[i]) {
                break;
            }
            let (opacity, first) = (gaussians.opacity[ellipse.index], layers.len());
            ellipse.visit(tile, |i, u, v, share| {
                let cover = share * opacity;
                layers.push((i, u, v, share, through[i]));
                through[i] *= 1.0 - cover;
            });
            layers.push((layers.len() - first, 0.0, 0.0, 0.0, 0.0));
            drawn += 1;
        }
        let whole = |i: usize| (tile.top + i / TILE) * width + tile.left + i % TILE;
        let mut behind = vec![[0.0; 3]; TILE * TILE];
        for y in 0..tile.down {
            for x in 0..tile.across {
                behind[y * TILE + x] = wanted.behind[whole(y * TILE + x)];
            }
        }
        let mut blamed = vec![[0.0; 9]; drawn];
        for (slope, &i) in blamed.iter_mut().zip(&tile.ellipses).rev() {
            let ellipse = &self.ellipses[i as usize];
            let (opacity, colour) = (gaussians.opacity[ellipse.index], gaussians.colour[ellipse.index]);
            let [xx, xy, yy] = ellipse.inverse;
            let pixels = layers.pop().map_or(0, |(count, ..)| count);
            for (i, u, v, share, through) in layers.drain(layers.len() - pixels..) {
                let (cover, pull) = (share * opacity, slopes[whole(i)]);
                let mut sum = 0.0;
                for c in 0..3 {
                    slope[c] += pull[c] * cover * through;
                    sum += pull[c] * (colour[c] - behind[i][c]);
                    behind[i][c] = colour[c] * cover + behind[i][c] * (1.0 - cover);
                }
                slope[3] += sum * through * share;
                let sum = sum * through * cover;
                slope[4] += sum * (xx * u + xy * v);
                slope[5] += sum * (xy * u + yy * v);
                slope[6] -= 0.5 * sum * u * u;
                slope[7] -= sum * u * v;
                slope[8] -= 0.5 * sum * v * v;
            }
        }
        blamed
    }
}

/// From the picture back to the street: how the error changes with what is fitted.
fn lift(flat: &Flat, slope: &Slope, opacity: f32, blur: f64) -> [f32; FITTED] {
    let slope = slope.map(f64::from);
    let product = |p: usize, q: usize| flat.arrows.iter().map(|a| a[p] * a[q]).sum::<f64>();
    let (xx, xy, yy) = (product(0, 0) + blur, product(0, 1), product(1, 1) + blur);
    let determinant = xx * yy - xy * xy;
    let inverse = [[yy / determinant, -xy / determinant], [-xy / determinant, xx / determinant]];
    let by_inverse = [[slope[6], slope[7] / 2.0], [slope[7] / 2.0, slope[8]]];
    let times = |a: [[f64; 2]; 2], b: [[f64; 2]; 2]| -> [[f64; 2]; 2] {
        array::from_fn(|r| array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c]))
    };
    let by_covariance = times(times(inverse, by_inverse), inverse).map(|row| row.map(|v| -2.0 * v));
    let to_street = |v: Vec2| -> Vec3 { array::from_fn(|k| flat.slopes[0][k] * v[0] + flat.slopes[1][k] * v[1]) };
    let place = to_street([slope[4], slope[5]]);
    let (mut turn, mut size) = ([0.0; 3], [0.0; 3]);
    for (a, arrow) in flat.arrows.iter().enumerate() {
        let pull: Vec2 = array::from_fn(|r| by_covariance[r][0] * arrow[0] + by_covariance[r][1] * arrow[1]);
        size[a] = pull[0] * arrow[0] + pull[1] * arrow[1];
        let axis: Vec3 = array::from_fn(|k| flat.axes[k][a]);
        let moved = cross(axis, to_street(pull));
        for k in 0..3 {
            turn[k] += flat.sizes[a] * moved[k];
        }
    }
    let logit = slope[3] * f64::from(opacity * (1.0 - opacity));
    let all = [place, turn, size, [logit, slope[0], slope[1]]];
    array::from_fn(|i| if i < 12 { all[i / 3][i % 3] as f32 } else { slope[2] as f32 })
}

impl Fit {
    pub fn new(gaussians: &Gaussians) -> Self {
        Self {
            thing: gaussians.thing.to_vec(),
            place: gaussians.place.to_vec(),
            turn: gaussians.turn.to_vec(),
            size: gaussians.size.to_vec(),
            opacity: gaussians.opacity.to_vec(),
            colour: gaussians.colour.to_vec(),
            fixed: Vec::new(),
            past: Vec::new(),
        }
    }

    fn view(&self) -> Gaussians<'_> {
        let Self { thing, place, turn, size, opacity, colour, .. } = self;
        Gaussians { thing, place, turn, size, opacity, colour }
    }

    /// The error of one frame, and how it changes with every Gaussian; nothing for those that are not in it.
    fn slopes(
        &self,
        camera: &Camera,
        poses: &[Option<Pose>],
        wanted: &Wanted,
        blur: f64,
    ) -> (f64, Vec<[f32; FITTED]>) {
        let (view, width) = (self.view(), camera.size()[0] as usize);
        let layout = Layout::of(&view, camera, poses, blur);
        let picture = assemble(&layout, &layout.each(|tile| layout.draw(tile, &view)), camera, [0.0; 5]);
        let (error, pulls) = compare(&picture, wanted, width);
        let blamed = layout.each(|tile| layout.blame(tile, &view, wanted, &pulls, width));
        let mut flat = vec![[0.0_f32; 9]; self.place.len()];
        for (tile, blamed) in layout.tiles.iter().zip(&blamed) {
            for (&i, slope) in tile.ellipses.iter().zip(blamed) {
                let sum = &mut flat[layout.ellipses[i as usize].index];
                sum.iter_mut().zip(slope).for_each(|(sum, value)| *sum += value);
            }
        }
        let mut slopes = vec![[0.0; FITTED]; flat.len()];
        let share = flat.len().div_ceil(workers()).max(1);
        thread::scope(|scope| {
            for (part, slopes) in slopes.chunks_mut(share).enumerate() {
                let (view, flat) = (&view, &flat);
                scope.spawn(move || {
                    for (i, out) in slopes.iter_mut().enumerate() {
                        let i = part * share + i;
                        if flat[i] == [0.0; 9] {
                            continue;
                        }
                        let pose = poses.get(usize::from(view.thing[i])).and_then(Option::as_ref);
                        if let Some(seen) = pose.and_then(|pose| Flat::of(view, i, camera, pose)) {
                            *out = lift(&seen, &flat[i], view.opacity[i], blur);
                        }
                    }
                });
            }
        });
        (error, slopes)
    }

    /// For every Gaussian the largest part it has in a pixel of this frame: nothing if others hide it.
    pub fn parts(&self, camera: &Camera, poses: &[Option<Pose>], blur: f64) -> Vec<f32> {
        let view = self.view();
        let layout = Layout::of(&view, camera, poses, blur);
        let mut most = vec![0.0_f32; self.place.len()];
        for (tile, parts) in layout.tiles.iter().zip(layout.each(|tile| layout.parts(tile, &view))) {
            for (&i, part) in tile.ellipses.iter().zip(parts) {
                let most = &mut most[layout.ellipses[i as usize].index];
                *most = most.max(part);
            }
        }
        most
    }

    /// Goes on with these Gaussians alone.
    pub fn keep(&mut self, which: &[bool]) {
        fn some<T>(all: &mut Vec<T>, which: &[bool]) {
            let mut which = which.iter();
            all.retain(|_| which.next().is_some_and(|&stays| stays));
        }
        some(&mut self.thing, which);
        some(&mut self.place, which);
        some(&mut self.turn, which);
        some(&mut self.size, which);
        some(&mut self.opacity, which);
        some(&mut self.colour, which);
        some(&mut self.fixed, which);
        some(&mut self.past, which);
    }

    /// Moves every Gaussian in this frame a little, so that the picture comes closer to it. Returns the mean error
    /// of the colours before that.
    pub fn step(
        &mut self,
        camera: &Camera,
        poses: &[Option<Pose>],
        wanted: &Wanted,
        rates: &Rates,
        blur: f64,
    ) -> f64 {
        let (error, slopes) = self.slopes(camera, poses, wanted, blur);
        self.past.resize(self.place.len(), (0, [[0.0; 2]; FITTED]));
        for (i, slope) in slopes.iter().enumerate() {
            let pose = poses.get(usize::from(self.thing[i])).and_then(Option::as_ref);
            let (Some(pose), true) =
                (pose, slope.iter().any(|v| *v != 0.0) && slope.iter().all(|v| v.is_finite()))
            else {
                continue;
            };
            let (seen, past) = &mut self.past[i];
            *seen += 1;
            let (first, second) = (1.0 - 0.9_f32.powi(*seen), 1.0 - 0.999_f32.powi(*seen));
            let step: [f32; FITTED] = array::from_fn(|k| {
                let [mean, square] = &mut past[k];
                *mean += 0.1 * (slope[k] - *mean);
                *square += 0.001 * (slope[k] * slope[k] - *square);
                -(*mean / first) / ((*square / second).sqrt() + 1e-12)
            });
            let own = self.place[i].map(f64::from);
            let away: f64 = (0..3)
                .map(|r| ((0..3).map(|k| pose[r][k] * own[k]).sum::<f64>() + pose[r][3]).powi(2))
                .sum::<f64>();
            for k in 0..3 {
                self.colour[i][k] = (self.colour[i][k] + rates.colour * step[10 + k]).clamp(0.0, 1.0);
            }
            if self.fixed.get(i) == Some(&true) {
                continue;
            }
            for k in 0..3 {
                self.place[i][k] += rates.place * away.sqrt() as f32 * step[k];
                self.size[i][k] = (self.size[i][k] * (rates.size * step[6 + k]).exp()).clamp(0.001, 2.0);
            }
            let [w, x, y, z] = self.turn[i];
            let [a, b, c] = array::from_fn(|k| 0.5 * rates.turn * step[3 + k]);
            let turned = [
                w - a * x - b * y - c * z,
                x + a * w + b * z - c * y,
                y + b * w + c * x - a * z,
                z + c * w + a * y - b * x,
            ];
            let long = turned.iter().map(|v| v * v).sum::<f32>().sqrt();
            self.turn[i] = turned.map(|v| v / long);
            let opacity = self.opacity[i].clamp(0.004, 0.996);
            let logit = (opacity / (1.0 - opacity)).ln() + rates.opacity * step[9];
            self.opacity[i] = 1.0 / (1.0 + (-logit).exp());
        }
        error
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Lens;

    fn camera() -> Camera {
        let lens = Lens {
            centre: [48.0, 32.0],
            angle: [0.0, 0.02, 0.0, 1e-7, 0.0, 0.0],
            skew: [1.0, 0.0, 0.0],
            calibrated: [96.0, 64.0],
        };
        Camera::new(lens, 1.0, [0.0, 0.0], [96, 64])
    }

    fn street() -> Fit {
        Fit {
            thing: vec![0, 1, 0],
            place: vec![[0.1, 0.05, 4.0], [-0.3, 0.1, 5.0], [0.4, -0.2, 7.0]],
            turn: vec![[0.9, 0.1, 0.3, 0.2], [0.5, 0.5, -0.5, 0.5], [0.8, 0.0, 0.6, 0.0]]
                .into_iter()
                .map(|q: [f32; 4]| q.map(|v| v / q.iter().map(|v| v * v).sum::<f32>().sqrt()))
                .collect(),
            size: vec![[0.3, 0.2, 0.1], [0.25, 0.4, 0.2], [0.8, 0.5, 0.3]],
            opacity: vec![0.6, 0.7, 0.9],
            colour: vec![[0.8, 0.2, 0.1], [0.1, 0.7, 0.3], [0.2, 0.3, 0.9]],
            fixed: Vec::new(),
            past: Vec::new(),
        }
    }

    const POSES: [Option<Pose>; 2] = [
        Some([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        Some([[0.0, 0.0, 1.0, -4.8], [0.0, 1.0, 0.0, 0.1], [-1.0, 0.0, 0.0, 4.9]]),
    ];

    /// What the slopes are the slopes of.
    fn error(fit: &Fit, wanted: &Wanted) -> f64 {
        let picture = draw(&fit.view(), &camera(), &POSES, 0.3);
        let off = |i: usize, c: usize| {
            f64::from(picture[i][c] + (1.0 - picture[i][3]) * wanted.behind[i][c] - wanted.colour[i][c])
        };
        let long = |v: f64| (v * v + 1e-4).sqrt();
        let mut sum = 0.0;
        for i in 0..picture.len() {
            for c in 0..3 {
                sum += long(off(i, c));
                if i % 96 + 1 < 96 {
                    sum += 0.5 * long(off(i + 1, c) - off(i, c));
                }
                if i + 96 < picture.len() {
                    sum += 0.5 * long(off(i + 96, c) - off(i, c));
                }
            }
        }
        sum
    }

    #[test]
    fn slopes_are_those_of_the_error() {
        let fit = street();
        let colour: Vec<[f32; 3]> =
            (0..96 * 64).map(|i| [(i % 7) as f32 / 9.0, (i % 96) as f32 / 96.0, 0.5]).collect();
        let (weight, behind) = (vec![1.0; 96 * 64], vec![[0.4, 0.5, 0.6]; 96 * 64]);
        let wanted = Wanted { colour: &colour, weight: &weight, behind: &behind };
        let (_, slopes) = fit.slopes(&camera(), &POSES, &wanted, 0.3);
        for (i, slope) in slopes.iter().enumerate() {
            let largest = |range: std::ops::Range<usize>| slope[range].iter().fold(0.0_f32, |a, b| a.max(b.abs()));
            for (k, slope) in slope.iter().enumerate() {
                let moved = |by: f32| {
                    let mut fit = fit.clone();
                    match k {
                        0..3 => fit.place[i][k] += by,
                        3..6 => {
                            let mut half = [1.0, 0.0, 0.0, 0.0];
                            half[k - 2] = f64::from(by) / 2.0;
                            let [a, b, c, d] = half;
                            let [w, x, y, z] = fit.turn[i].map(f64::from);
                            fit.turn[i] = [
                                a * w - b * x - c * y - d * z,
                                a * x + b * w + c * z - d * y,
                                a * y - b * z + c * w + d * x,
                                a * z + b * y - c * x + d * w,
                            ]
                            .map(|v| v as f32);
                        }
                        6..9 => fit.size[i][k - 6] *= by.exp(),
                        9 => {
                            let opacity = fit.opacity[i];
                            fit.opacity[i] = 1.0 / (1.0 + (-((opacity / (1.0 - opacity)).ln() + by)).exp());
                        }
                        _ => fit.colour[i][k - 10] += by,
                    }
                    error(&fit, &wanted)
                };
                let measured = (moved(0.004) - moved(-0.004)) / 0.008;
                let group = if k < 9 {
                    k / 3 * 3..k / 3 * 3 + 3
                } else if k == 9 {
                    9..10
                } else {
                    10..13
                };
                // The slopes leave out that a place changes how large the Gaussian looks, and that its rim, where it
                // is cut off, moves with its size.
                let allowed = largest(group) * if k < 3 { 0.25 } else { 0.12 } + 0.3;
                let off = (measured - f64::from(*slope)).abs();
                assert!(
                    off < f64::from(allowed),
                    "Gaussian {i}, property {k}: {measured} measured, {slope} given"
                );
            }
        }
    }

    #[test]
    fn a_street_is_fitted_to_a_picture_of_it() {
        let right = street();
        let behind = vec![[0.4, 0.5, 0.6]; 96 * 64];
        let picture = draw(&right.view(), &camera(), &POSES, 0.3);
        let colour: Vec<[f32; 3]> =
            picture.iter().zip(&behind).map(|(p, b)| array::from_fn(|c| p[c] + (1.0 - p[3]) * b[c])).collect();
        let mut fit = street();
        fit.place[0][0] += 0.15;
        fit.size[1] = [0.2, 0.2, 0.2];
        fit.colour[2] = [0.5, 0.5, 0.5];
        let weight = vec![1.0; colour.len()];
        let wanted = Wanted { colour: &colour, weight: &weight, behind: &behind };
        let rates = Rates { place: 0.002, turn: 0.01, size: 0.01, opacity: 0.02, colour: 0.01 };
        let errors: Vec<f64> = (0..300).map(|_| fit.step(&camera(), &POSES, &wanted, &rates, 0.3)).collect();
        assert!(errors[299] < errors[0] / 10.0, "{} at first, {} at last", errors[0], errors[299]);
        let mut fit = Fit { fixed: vec![true, false, true], ..street() };
        fit.colour[2] = [0.5, 0.5, 0.5];
        fit.step(&camera(), &POSES, &wanted, &rates, 0.3);
        assert_eq!((fit.place[2], fit.size[2], fit.opacity[2]), (right.place[2], right.size[2], right.opacity[2]));
        assert_ne!(fit.colour[2], [0.5, 0.5, 0.5]);
    }

    #[test]
    fn what_others_hide_has_no_part_in_the_picture() {
        let mut fit = street();
        fit.thing.fill(0);
        fit.place = vec![[0.0, 0.0, 4.0], [0.0, 0.0, 5.0], [0.0, 0.0, 9.0]];
        fit.size = vec![[0.4; 3], [1.0; 3], [0.1; 3]];
        fit.opacity = vec![0.5, 1.0, 1.0];
        let parts = fit.parts(&camera(), &POSES, 0.3);
        assert!((parts[0] - 0.5).abs() < 0.01 && parts[1] > 0.45 && parts[2] < 0.01, "{parts:?}");
        fit.keep(&[true, false, true]);
        assert_eq!((fit.place.len(), fit.place[1]), (2, [0.0, 0.0, 9.0]));
    }
}
