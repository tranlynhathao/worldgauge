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
    use numpy::ndarray::{Array2, Axis};
    use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;
    use worldgauge_core::archive::{self, Error};
    use worldgauge_core::camera::{Camera as Lensed, Cuboid, Lens, Rect};
    use worldgauge_core::deflate;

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
    }
}
