//! Periodic box helpers (`md.f90` box routines), Q main `ebb00769`.
//!
//! Q forms minimum images as `d − L·nint(d/L)` with `inv_boxl = 1/L`
//! (binary64; Fortran `nint` rounds half away from zero, as `f64::round`).
//! Box kernels shift whole groups: lists record per charge-group pair two
//! reference atoms, and each kernel call computes the pair's shift
//! `L·nint((x_b − x_a)/L)` once and subtracts it from every atom-pair
//! vector of the group pair.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbcBox {
    pub len: [f64; 3],
    pub inv: [f64; 3],
    pub center: [f64; 3],
}

impl PbcBox {
    pub fn new(len: [f64; 3], center: [f64; 3]) -> PbcBox {
        PbcBox {
            len,
            inv: len.map(|l| 1.0 / l),
            center,
        }
    }

    /// `boxlength·nint(d·inv_boxl)` per component.
    #[inline]
    pub fn shift(&self, d: [f64; 3]) -> [f64; 3] {
        [
            self.len[0] * (d[0] * self.inv[0]).round(),
            self.len[1] * (d[1] * self.inv[1]).round(),
            self.len[2] * (d[2] * self.inv[2]).round(),
        ]
    }

    /// Minimum-image `|d|²` of `x_a − x_b` (Q's list form).
    #[inline]
    pub fn d2(&self, x: &[f64], a: usize, b: usize) -> f64 {
        let d = [
            x[3 * a] - x[3 * b],
            x[3 * a + 1] - x[3 * b + 1],
            x[3 * a + 2] - x[3 * b + 2],
        ];
        let s = self.shift(d);
        let (dx, dy, dz) = (d[0] - s[0], d[1] - s[1], d[2] - s[2]);
        dx * dx + dy * dy + dz * dz
    }

    /// Shift of `x_b − x_a` for each reference pair `(a, b)`.
    pub fn group_shifts(&self, x: &[f64], refs: &[(usize, usize)]) -> Vec<[f64; 3]> {
        refs.iter()
            .map(|&(a, b)| {
                self.shift([
                    x[3 * b] - x[3 * a],
                    x[3 * b + 1] - x[3 * a + 1],
                    x[3 * b + 2] - x[3 * a + 2],
                ])
            })
            .collect()
    }
}
