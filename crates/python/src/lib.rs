//! worldgauge-core for Python. Nothing is decided here: arguments are checked, arrays are converted.

use pyo3::prelude::*;

pyo3::create_exception!(
    _core,
    Unknown,
    pyo3::exceptions::PyRuntimeError,
    "What a file repeats lies before the piece."
);

#[pymodule]
mod _core {
    use numpy::ndarray::{Array2, Array3, Axis};
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
        PyUntypedArrayMethods,
    };
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;
    use worldgauge_core::archive::{self, Error};
    use worldgauge_core::camera::{Camera as Lensed, Cuboid, Lens, Rect};
    use worldgauge_core::deflate;
    use worldgauge_core::splat::{self, Gaussians, Pose};

    #[pymodule_export]
    use super::Unknown;

    fn raised(error: Error) -> PyErr {
        match error {
            Error::Unknown => Unknown::new_err(error.to_string()),
            _ => PyRuntimeError::new_err(error.to_string()),
        }
    }

    fn need(holds: bool, message: &'static str) -> PyResult<()> {
        if holds { Ok(()) } else { Err(PyValueError::new_err(message)) }
    }

    type File = (String, u64, u64, usize, usize);
    type Table<'py, T> = Bound<'py, PyArray2<T>>;

    /// The first bit where a block starts.
    #[pyfunction]
    fn first_block(py: Python, piece: &[u8]) -> Option<u64> {
        py.detach(|| deflate::find_block(piece, 0))
    }

    /// Name, size, bit, skip and ahead of the files whose tar headers lie in the piece.
    #[pyfunction]
    #[pyo3(signature = (piece, start=None))]
    fn scan(py: Python, piece: &[u8], start: Option<u64>) -> PyResult<Vec<File>> {
        let found = py.detach(|| archive::scan(piece, start)).map_err(raised)?;
        Ok(found.into_iter().map(|f| (f.name, f.size, f.bit, f.skip, f.ahead)).collect())
    }

    /// `size` bytes, from `skip` bytes after the block that starts at `bit`.
    #[pyfunction]
    fn extract<'py>(
        py: Python<'py>,
        piece: &[u8],
        bit: u64,
        skip: usize,
        size: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let file = py.detach(|| archive::extract(piece, bit, skip, size)).map_err(raised)?;
        Ok(PyBytes::new(py, &file))
    }

    /// The rows of a table that lies in one piece.
    fn rows<'a, const N: usize>(table: &'a PyReadonlyArray2<f32>) -> PyResult<&'a [[f32; N]]> {
        let (rows, rest) = table.as_slice()?.as_chunks();
        need(table.as_array().ncols() == N && rest.is_empty(), "a property of the Gaussians has the wrong width")?;
        Ok(rows)
    }

    #[pyclass(frozen)]
    struct Camera(Lensed);

    #[pymethods]
    impl Camera {
        #[new]
        fn new(
            centre: [f64; 2],
            angle: [f64; 6],
            skew: [f64; 3],
            calibrated: [f64; 2],
            scale: f64,
            cropped: [f64; 2],
            size: [u32; 2],
        ) -> Self {
            Self(Lensed::new(Lens { centre, angle, skew, calibrated }, scale, cropped, size))
        }

        #[getter]
        fn width(&self) -> u32 {
            self.0.size()[0]
        }

        #[getter]
        fn height(&self) -> u32 {
            self.0.size()[1]
        }

        /// Pixels of points given in the camera's frame; NaN outside the lens.
        fn project<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<f64>) -> PyResult<Table<'py, f64>> {
            let points = points.as_array();
            need(points.ncols() == 3, "points must be n x 3")?;
            let mut out = Array2::from_elem((points.nrows(), 2), f64::NAN);
            for (p, mut row) in points.rows().into_iter().zip(out.rows_mut()) {
                if let Some([x, y]) = self.0.project(&[p[0], p[1], p[2]]) {
                    (row[0], row[1]) = (x, y);
                }
            }
            Ok(out.into_pyarray(py))
        }

        /// Unit rays through places in the picture.
        fn rays<'py>(&self, py: Python<'py>, pixels: PyReadonlyArray2<f64>) -> PyResult<Table<'py, f64>> {
            let pixels = pixels.as_array();
            need(pixels.ncols() == 2, "pixels must be n x 2")?;
            let rays: Vec<[f64; 3]> = pixels.rows().into_iter().map(|p| self.0.ray(&[p[0], p[1]])).collect();
            Ok(Array2::from(rays).into_pyarray(py))
        }

        /// Rows of outline (4), area, visible, seen (4) and nearest for boxes given as 4 x 4 box-to-camera matrices
        /// and their lengths, widths and heights; and the index of the box seen at every step-th pixel.
        #[pyo3(signature = (poses, sizes, step=2))]
        fn look<'py>(
            &self,
            py: Python<'py>,
            poses: PyReadonlyArray3<f64>,
            sizes: PyReadonlyArray2<f64>,
            step: u32,
        ) -> PyResult<(Table<'py, f64>, Table<'py, i32>)> {
            let (poses, sizes) = (poses.as_array(), sizes.as_array());
            need(poses.shape()[1..] == [4, 4], "poses must be n x 4 x 4")?;
            need(sizes.shape() == [poses.len_of(Axis(0)), 3], "sizes must be n x 3")?;
            need(step > 0, "step must be positive")?;
            let column = |m: &numpy::ndarray::ArrayView2<f64>, c: usize| [m[[0, c]], m[[1, c]], m[[2, c]]];
            let boxes: Vec<Cuboid> = poses
                .outer_iter()
                .zip(sizes.rows())
                .map(|(m, s)| Cuboid {
                    centre: column(&m, 3),
                    axes: [column(&m, 0), column(&m, 1), column(&m, 2)],
                    half: [s[0] / 2.0, s[1] / 2.0, s[2] / 2.0],
                })
                .collect();
            let (sights, ids) = py.detach(|| self.0.look(&boxes, step));
            let none = Rect { left: f64::NAN, top: f64::NAN, right: f64::NAN, bottom: f64::NAN };
            let rows: Vec<[f64; 11]> = sights
                .iter()
                .map(|s| {
                    let (o, v) = (s.outline.unwrap_or(none), s.seen);
                    [
                        o.left, o.top, o.right, o.bottom, s.area, s.visible, v.left, v.top, v.right, v.bottom,
                        s.nearest,
                    ]
                })
                .collect();
            let [across, down] = self.0.size().map(|n| n.div_ceil(step) as usize);
            let ids =
                Array2::from_shape_vec((down, across), ids).map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((Array2::from(rows).into_pyarray(py), ids.into_pyarray(py)))
        }

        /// Height x width x 5: colour, cover and distance of Gaussians. Colour and distance come multiplied by the cover.
        /// `poses` has a 4 x 4 matrix from each thing to the camera, with NaN for one that is not there.
        #[pyo3(signature = (thing, place, turn, size, opacity, colour, poses, blur=0.3))]
        #[allow(clippy::too_many_arguments)]
        fn draw<'py>(
            &self,
            py: Python<'py>,
            thing: PyReadonlyArray1<u16>,
            place: PyReadonlyArray2<f32>,
            turn: PyReadonlyArray2<f32>,
            size: PyReadonlyArray2<f32>,
            opacity: PyReadonlyArray1<f32>,
            colour: PyReadonlyArray2<f32>,
            poses: PyReadonlyArray3<f64>,
            blur: f64,
        ) -> PyResult<Bound<'py, PyArray3<f32>>> {
            let gaussians = gaussians(&thing, &place, &turn, &size, &opacity, &colour)?;
            let poses = to_poses(&poses)?;
            let picture = py.detach(|| splat::draw(&gaussians, &self.0, &poses, blur));
            let [width, height] = self.0.size().map(|n| n as usize);
            let picture = Array3::from_shape_vec((height, width, 5), picture.into_flattened())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(picture.into_pyarray(py))
        }
    }

    fn gaussians<'a>(
        thing: &'a PyReadonlyArray1<u16>,
        place: &'a PyReadonlyArray2<f32>,
        turn: &'a PyReadonlyArray2<f32>,
        size: &'a PyReadonlyArray2<f32>,
        opacity: &'a PyReadonlyArray1<f32>,
        colour: &'a PyReadonlyArray2<f32>,
    ) -> PyResult<Gaussians<'a>> {
        let all = Gaussians {
            thing: thing.as_slice()?,
            place: rows(place)?,
            turn: rows(turn)?,
            size: rows(size)?,
            opacity: opacity.as_slice()?,
            colour: rows(colour)?,
        };
        let counts = [all.place.len(), all.turn.len(), all.size.len(), all.opacity.len(), all.colour.len()];
        need(counts == [all.thing.len(); 5], "every Gaussian needs all of its properties")?;
        Ok(all)
    }

    fn to_poses(poses: &PyReadonlyArray3<f64>) -> PyResult<Vec<Option<Pose>>> {
        let poses = poses.as_array();
        need(poses.shape()[1..] == [4, 4], "the poses must be n x 4 x 4")?;
        Ok(poses
            .axis_iter(Axis(0))
            .map(|pose| {
                let pose = std::array::from_fn(|r| std::array::from_fn(|c| pose[[r, c]]));
                pose.iter().flatten().all(|v: &f64| v.is_finite()).then_some(pose)
            })
            .collect())
    }

    /// Gaussians that are being fitted to the frames of a video.
    #[pyclass]
    struct Fit(splat::Fit);

    #[pymethods]
    impl Fit {
        /// Of those that are `fixed` only the colour changes.
        #[new]
        #[pyo3(signature = (thing, place, turn, size, opacity, colour, fixed=None))]
        fn new(
            thing: PyReadonlyArray1<u16>,
            place: PyReadonlyArray2<f32>,
            turn: PyReadonlyArray2<f32>,
            size: PyReadonlyArray2<f32>,
            opacity: PyReadonlyArray1<f32>,
            colour: PyReadonlyArray2<f32>,
            fixed: Option<PyReadonlyArray1<bool>>,
        ) -> PyResult<Self> {
            let mut fit = splat::Fit::new(&gaussians(&thing, &place, &turn, &size, &opacity, &colour)?);
            if let Some(fixed) = fixed {
                fit.fixed = fixed.as_slice()?.to_vec();
            }
            Ok(Self(fit))
        }

        /// One step towards a frame, given as height x width x 3 with the weight of each pixel and what lies behind the
        /// Gaussians. Returns the mean error of the colours before it.
        #[allow(clippy::too_many_arguments)]
        fn step(
            &mut self,
            py: Python<'_>,
            camera: &Camera,
            poses: PyReadonlyArray3<f64>,
            colour: PyReadonlyArray3<f32>,
            weight: PyReadonlyArray2<f32>,
            behind: PyReadonlyArray3<f32>,
            rates: [f32; 5],
            blur: f64,
        ) -> PyResult<f64> {
            let [width, height] = camera.0.size().map(|n| n as usize);
            let shaped = colour.shape() == [height, width, 3] && behind.shape() == [height, width, 3];
            need(shaped && weight.shape() == [height, width], "the frame does not have the size of the camera")?;
            let (poses, weight) = (to_poses(&poses)?, weight.as_slice()?);
            let (colour, behind) = (colour.as_slice()?.as_chunks().0, behind.as_slice()?.as_chunks().0);
            let [place, turn, size, opacity, tint] = rates;
            let rates = splat::Rates { place, turn, size, opacity, colour: tint };
            let wanted = splat::Wanted { colour, weight, behind };
            Ok(py.detach(|| self.0.step(&camera.0, &poses, &wanted, &rates, blur)))
        }

        /// For every Gaussian the largest part it has in a pixel of a frame: nothing if others hide it.
        fn parts<'py>(
            &self,
            py: Python<'py>,
            camera: &Camera,
            poses: PyReadonlyArray3<f64>,
            blur: f64,
        ) -> PyResult<Bound<'py, PyArray1<f32>>> {
            let poses = to_poses(&poses)?;
            Ok(PyArray1::from_vec(py, py.detach(|| self.0.parts(&camera.0, &poses, blur))))
        }

        /// Goes on with these Gaussians alone.
        fn keep(&mut self, which: PyReadonlyArray1<bool>) -> PyResult<()> {
            need(which.len() == self.0.place.len(), "there has to be an answer for every Gaussian")?;
            self.0.keep(which.as_slice()?);
            Ok(())
        }

        /// Place, turn, size, opacity and colour, as they are now.
        #[allow(clippy::type_complexity)]
        fn now<'py>(
            &self,
            py: Python<'py>,
        ) -> (
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray1<f32>>,
            Bound<'py, PyArray2<f32>>,
        ) {
            fn table<'py, const N: usize>(py: Python<'py>, rows: &[[f32; N]]) -> Bound<'py, PyArray2<f32>> {
                let table = Array2::from_shape_vec((rows.len(), N), rows.as_flattened().to_vec());
                table.expect("the rows are all of one width").into_pyarray(py)
            }
            let Self(fit) = self;
            let opacity = PyArray1::from_slice(py, &fit.opacity);
            (table(py, &fit.place), table(py, &fit.turn), table(py, &fit.size), opacity, table(py, &fit.colour))
        }
    }
}
