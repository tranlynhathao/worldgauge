//! The wide-angle camera of a car, and what it can see of a scene made of boxes.

use std::array;

pub type Vec2 = [f64; 2];
pub type Vec3 = [f64; 3];

/// An f-theta camera: the angle between a ray and the axis is a polynomial of the distance, in pixels, between its
/// image and the centre. The camera looks along +z with x to the right and y down, in metres.
#[derive(Clone, Copy, Debug)]
pub struct Lens {
    /// In pixels.
    pub centre: Vec2,
    /// Radians = the sum of `angle[i] * pixels^i`.
    pub angle: [f64; 6],
    /// c, d, e: pixels = [c d; e 1] * the ideal image.
    pub skew: Vec3,
    /// Width and height of the picture the lens was calibrated for.
    pub calibrated: Vec2,
}

/// A lens as seen in a picture that was scaled and then lost some pixels on the left and at the top.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    lens: Lens,
    scale: f64,
    cropped: Vec2,
    size: [u32; 2],
    /// Up to here the polynomial grows, in calibrated pixels.
    max_radius: f64,
    max_angle: f64,
}

/// A box in the camera's frame.
#[derive(Clone, Copy, Debug)]
pub struct Cuboid {
    pub centre: Vec3,
    /// Unit vectors along its length, width and height.
    pub axes: [Vec3; 3],
    /// Half of each of the three.
    pub half: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Sight {
    /// Around the whole box, also where it leaves the picture. Nothing when a part of it lies outside the lens.
    pub outline: Option<Rect>,
    /// Pixels of the picture the box would cover alone.
    pub area: f64,
    /// Of these, the ones where no other box is in front.
    pub visible: f64,
    /// Around the visible ones.
    pub seen: Rect,
    /// Distance along the ray to the closest visible point, in metres.
    pub nearest: f64,
}

fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn evaluate(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

fn slope(c: &[f64], x: f64) -> f64 {
    (1..c.len()).rev().fold(0.0, |sum, i| sum * x + i as f64 * c[i])
}

impl Rect {
    const NOTHING: Self =
        Self { left: f64::INFINITY, top: f64::INFINITY, right: f64::NEG_INFINITY, bottom: f64::NEG_INFINITY };

    fn include(&mut self, other: &Self) {
        self.left = self.left.min(other.left);
        self.top = self.top.min(other.top);
        self.right = self.right.max(other.right);
        self.bottom = self.bottom.max(other.bottom);
    }
}

impl Camera {
    pub fn new(lens: Lens, scale: f64, cropped: Vec2, size: [u32; 2]) -> Self {
        let [across, down] = array::from_fn(|i| lens.centre[i].max(lens.calibrated[i] - lens.centre[i]));
        let corner = 1.25 * libm::hypot(across, down); // some way outside, for boxes that are partly in view
        let mut max_radius = 0.0;
        while max_radius < corner && slope(&lens.angle, max_radius + 1.0) > 0.0 {
            max_radius += 1.0;
        }
        Self { lens, scale, cropped, size, max_radius, max_angle: evaluate(&lens.angle, max_radius) }
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// How far from the centre, in calibrated pixels, a ray lands that leaves the axis at this angle.
    fn radius(&self, angle: f64) -> Option<f64> {
        if angle > self.max_angle {
            return None;
        }
        let mut radius = self.max_radius * angle / self.max_angle;
        for _ in 0..12 {
            let step = (evaluate(&self.lens.angle, radius) - angle) / slope(&self.lens.angle, radius);
            radius = (radius - step).clamp(0.0, self.max_radius);
            if step.abs() < 1e-9 {
                break;
            }
        }
        Some(radius)
    }

    /// Where a point is in the picture, or nothing when it lies outside the angles the lens covers.
    pub fn project(&self, point: &Vec3) -> Option<Vec2> {
        let side = libm::hypot(point[0], point[1]);
        let radius = self.radius(libm::atan2(side, point[2]))?;
        let [x, y] = if side > 0.0 { [radius * point[0] / side, radius * point[1] / side] } else { [0.0; 2] };
        let (centre, [c, d, e]) = (self.lens.centre, self.lens.skew);
        Some([
            (centre[0] + c * x + d * y) * self.scale - self.cropped[0],
            (centre[1] + e * x + y) * self.scale - self.cropped[1],
        ])
    }

    /// The same, and how far it moves in x and in y for every metre that the point moves along each axis.
    pub fn project_with_slopes(&self, point: &Vec3) -> Option<(Vec2, [Vec3; 2])> {
        let place = self.project(point)?;
        let [x, y, z] = *point;
        let side = libm::hypot(x, y);
        let squared = side * side + z * z;
        let radius = self.radius(libm::atan2(side, z))?;
        let outwards = 1.0 / slope(&self.lens.angle, radius);
        // Along the line from the centre through the point's image, and across it.
        let (along, across, ahead) = if side > 1e-9 {
            (outwards * z / squared, radius / side, -outwards * side / squared)
        } else {
            (outwards / z, outwards / z, 0.0)
        };
        let (cos, sin) = if side > 1e-9 { (x / side, y / side) } else { (1.0, 0.0) };
        let mixed = (along - across) * cos * sin;
        let ideal = [
            [along * cos * cos + across * sin * sin, mixed, ahead * cos],
            [mixed, along * sin * sin + across * cos * cos, ahead * sin],
        ];
        let [c, d, e] = self.lens.skew;
        let slopes = [
            array::from_fn(|k| (c * ideal[0][k] + d * ideal[1][k]) * self.scale),
            array::from_fn(|k| (e * ideal[0][k] + ideal[1][k]) * self.scale),
        ];
        Some((place, slopes))
    }

    /// The unit ray through a place in the picture.
    pub fn ray(&self, pixel: &Vec2) -> Vec3 {
        let [u, v] = array::from_fn(|i| (pixel[i] + self.cropped[i]) / self.scale - self.lens.centre[i]);
        let [c, d, e] = self.lens.skew;
        let determinant = c - d * e;
        let (x, y) = ((u - d * v) / determinant, (c * v - e * u) / determinant);
        let radius = libm::hypot(x, y);
        if radius < 1e-9 {
            return [0.0, 0.0, 1.0];
        }
        let (sin, cos) = libm::sincos(evaluate(&self.lens.angle, radius));
        [x * sin / radius, y * sin / radius, cos]
    }

    /// What the camera sees of each box when every box hides what is behind it, and the index of the box seen at
    /// every `step`-th pixel, row by row; -1 where there is none.
    pub fn look(&self, boxes: &[Cuboid], step: u32) -> (Vec<Sight>, Vec<i32>) {
        let [columns, rows] = self.size.map(|n| n.div_ceil(step) as usize);
        let width = f64::from(step);
        let place = |i: usize| (i as f64 + 0.5) * width;
        let rays: Vec<Vec3> =
            (0..rows).flat_map(|y| (0..columns).map(move |x| self.ray(&[place(x), place(y)]))).collect();
        let mut nearest = vec![(f64::INFINITY, -1_i32); rays.len()];
        let mut sights = Vec::with_capacity(boxes.len());
        for (index, cuboid) in boxes.iter().enumerate() {
            let outline = cuboid.outline(self);
            let cut = |value: f64, most: usize| (value / width).clamp(0.0, most as f64) as usize;
            let (across, down) = outline.map_or((0..columns, 0..rows), |o| {
                let across = cut(o.left - width, columns)..cut(o.right + 2.0 * width, columns);
                (across, cut(o.top - width, rows)..cut(o.bottom + 2.0 * width, rows))
            });
            let mut covered = 0_u32;
            for i in down.flat_map(|y| across.clone().map(move |x| y * columns + x)) {
                let Some(distance) = cuboid.enter(&rays[i]) else { continue };
                covered += 1;
                if distance < nearest[i].0 {
                    nearest[i] = (distance, index as i32);
                }
            }
            let area = f64::from(covered) * width * width;
            sights.push(Sight { outline, area, visible: 0.0, seen: Rect::NOTHING, nearest: f64::INFINITY });
        }
        for (i, &(distance, index)) in nearest.iter().enumerate() {
            let Some(sight) = usize::try_from(index).ok().and_then(|index| sights.get_mut(index)) else {
                continue;
            };
            let (left, top) = ((i % columns) as f64 * width, (i / columns) as f64 * width);
            sight.visible += width * width;
            sight.nearest = sight.nearest.min(distance);
            sight.seen.include(&Rect { left, top, right: left + width, bottom: top + width });
        }
        (sights, nearest.into_iter().map(|(_, index)| index).collect())
    }
}

impl Cuboid {
    /// Distance along a ray from the camera to where it enters the box, or nothing when it misses.
    fn enter(&self, ray: &Vec3) -> Option<f64> {
        let (mut near, mut far) = (0.0_f64, f64::INFINITY);
        for (axis, half) in self.axes.iter().zip(self.half) {
            let (towards, offset) = (dot(axis, ray), dot(axis, &self.centre));
            if towards.abs() < 1e-12 {
                if offset.abs() > half {
                    return None;
                }
                continue;
            }
            let (a, b) = ((offset - half) / towards, (offset + half) / towards);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near <= far).then_some(near)
    }

    /// The edges of a box are curves in the picture, so points along them are projected.
    fn outline(&self, camera: &Camera) -> Option<Rect> {
        const PIECES: u32 = 12;
        let mut rect = Rect::NOTHING;
        for (axis, p, q) in
            (0..3).flat_map(|axis| [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(|(p, q)| (axis, p, q)))
        {
            for i in 0..=PIECES {
                let t = 2.0 * f64::from(i) / f64::from(PIECES) - 1.0;
                let along = match axis {
                    0 => [t, p, q],
                    1 => [p, t, q],
                    _ => [p, q, t],
                };
                let point = array::from_fn(|k| {
                    (0..3).fold(self.centre[k], |sum, a| sum + along[a] * self.half[a] * self.axes[a][k])
                });
                let [x, y] = camera.project(&point)?;
                rect.include(&Rect { left: x, top: y, right: x, bottom: y });
            }
        }
        Some(rect)
    }
}
