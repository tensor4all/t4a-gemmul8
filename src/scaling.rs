//! Private real NN input stage. No product or reconstruction yet.
use super::{pad, Domain, Plan, PAD};

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
mod device;

#[derive(Debug, PartialEq)]
enum Failure {
    Unsupported,
    Dimension,
    Stride,
    Input,
    Scratch,
    #[cfg(feature = "cuda")]
    Cuda(i32),
}

#[derive(Debug, PartialEq)]
struct Layout {
    rows: u32,
    cols: u32,
    ld: usize,
    plane: usize,
    shifts: usize,
}

#[derive(Clone, Copy)]
struct Bounds {
    stride: usize,
    elements: usize,
    scratch_bytes: usize,
}

impl Plan {
    fn scaling(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: Bounds,
        b: Bounds,
    ) -> Result<[Layout; 2], Failure> {
        if self.domain != Domain::Real
            || self.num_moduli != 15
            || !self.fast
            || self.reuse_a
            || self.reuse_b
        {
            return Err(Failure::Unsupported);
        }
        // Keep padded extents and kernel tile arithmetic within signed 32 bits.
        if [m, n, k]
            .iter()
            .any(|&d| d == 0 || d > i32::MAX as usize - PAD)
        {
            return Err(Failure::Dimension);
        }
        let work = self.workspace(m, n, k).map_err(|_| Failure::Dimension)?;
        let ld = pad(k).map_err(|_| Failure::Dimension)?;
        let operand = |rows: usize, cols: usize, width: usize, buf: Bounds, bytes: usize| {
            if buf.stride < rows {
                return Err(Failure::Stride);
            }
            let len = (cols - 1)
                .checked_mul(buf.stride)
                .and_then(|x| x.checked_add(rows))
                .ok_or(Failure::Input)?;
            if len > buf.elements || len > isize::MAX as usize / size_of::<f64>() {
                return Err(Failure::Input);
            }
            // workspace() already checked these products, including shift storage.
            if buf.scratch_bytes < bytes || bytes > isize::MAX as usize {
                return Err(Failure::Scratch);
            }
            let plane = ld * width;
            Ok(Layout {
                rows: rows as u32,
                cols: cols as u32,
                ld,
                plane,
                shifts: plane * self.num_moduli,
            })
        };
        Ok([
            operand(m, k, pad(m).map_err(|_| Failure::Dimension)?, a, work.a)?,
            operand(k, n, n, b, work.b)?,
        ])
    }
}

#[cfg(test)]
const FAST: Plan = Plan {
    domain: Domain::Real,
    num_moduli: 15,
    fast: true,
    reuse_a: false,
    reuse_b: false,
};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padded_a_and_unpadded_b_planes() {
        let w = FAST.workspace(257, 5, 255).unwrap();
        let a = Bounds {
            stride: 260,
            elements: 260 * 254 + 257,
            scratch_bytes: w.a,
        };
        let b = Bounds {
            stride: 255,
            elements: 255 * 5,
            scratch_bytes: w.b,
        };
        let [left, right] = FAST.scaling(257, 5, 255, a, b).unwrap();
        assert_eq!(left.plane, 512 * 256);
        assert_eq!(right.plane, 5 * 256);
        assert_eq!(left.shifts + 512 * 2 + 255, w.a);
        assert_eq!(right.shifts + 256 * 2 + 255, w.b);
        assert_eq!(
            FAST.scaling(
                257,
                5,
                255,
                a,
                Bounds {
                    scratch_bytes: w.b - 1,
                    ..b
                }
            ),
            Err(Failure::Scratch)
        );
        assert_eq!(
            FAST.scaling(
                257,
                5,
                255,
                Bounds {
                    elements: a.elements - 1,
                    ..a
                },
                b
            ),
            Err(Failure::Input)
        );
        assert_eq!(
            FAST.scaling(257, 5, 255, a, Bounds { stride: 254, ..b }),
            Err(Failure::Stride)
        );
        assert_eq!(
            FAST.scaling(
                257,
                5,
                255,
                Bounds {
                    stride: usize::MAX,
                    ..a
                },
                b
            ),
            Err(Failure::Input)
        );
        assert_eq!(FAST.scaling(0, 5, 255, a, b), Err(Failure::Dimension));
        assert_eq!(
            FAST.scaling(257, 5, usize::MAX, a, b),
            Err(Failure::Dimension)
        );
        for plan in [
            Plan {
                fast: false,
                ..FAST
            },
            Plan {
                domain: Domain::Complex,
                ..FAST
            },
            Plan {
                num_moduli: 14,
                ..FAST
            },
            Plan {
                reuse_a: true,
                ..FAST
            },
            Plan {
                reuse_b: true,
                ..FAST
            },
        ] {
            assert_eq!(plan.scaling(257, 5, 255, a, b), Err(Failure::Unsupported));
        }
    }
}
