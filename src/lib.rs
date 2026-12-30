#![doc = include_str!("../README.md")]
//! INT8 GEMM planning ported from RIKEN R-CCS GEMMul8 v3.5.7 (MIT).
//! See README.md for provenance and the exact scope of this implementation.
#![deny(unsafe_code)]
#![deny(missing_docs)]

#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(not(test), allow(dead_code))] // Private until the DGEMM caller lands.
mod scaling;

/// Scalar domain of the original double precision operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// DGEMM.
    Real,
    /// ZGEMM.
    Complex,
}

/// GEMMul8 INT8 modulus order from src/oz2/common/table.hpp.
impl Domain {
    /// All twenty available moduli in upstream order.
    pub const fn moduli(self) -> &'static [u16; 20] {
        match self {
            Self::Real => &[
                256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193,
                191, 181, 179, 173,
            ],
            Self::Complex => &[
                241, 233, 229, 221, 205, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 97, 89,
                73, 61, 53,
            ],
        }
    }
}

/// Input scaling and product options for the unblocked INT8 workspace query.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Real or complex operands.
    pub domain: Domain,
    /// Prefix length in the modulus table, from 2 through 20.
    pub num_moduli: usize,
    /// Use upstream fast mode.
    pub fast: bool,
    /// Enable scaled input reuse for A.
    pub reuse_a: bool,
    /// Enable scaled input reuse for B.
    pub reuse_b: bool,
}

/// Byte counts including alignment slack. The total already includes A and B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workspace {
    /// Space for A.
    pub a: usize,
    /// Space for B.
    pub b: usize,
    /// Space for A, B, products and BLAS scratch.
    pub total: usize,
}

/// Failure to construct a representable emulation plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Counts outside 2..=20 do not select supported FP64 emulation here.
    Moduli,
    /// A padded dimension or byte count exceeded usize.
    Overflow,
}

const PAD: usize = 256;
const BLAS: usize = 32 << 20;
const GROUP_LIMIT: usize = 8192 * 8192;

fn pad(n: usize) -> Result<usize, Error> {
    n.checked_next_multiple_of(PAD).ok_or(Error::Overflow)
}

impl Plan {
    /// Byte-for-byte counterpart of oz2::core::workSize for unblocked INT8 GEMM.
    /// Dimensions refer to op(A) of shape m × k and op(B) of shape k × n.
    pub fn workspace(self, m: usize, n: usize, k: usize) -> Result<Workspace, Error> {
        let count = self.num_moduli;
        if !(2..=20).contains(&count) {
            return Err(Error::Moduli);
        }
        let (mp, np, kp) = (pad(m)?, pad(n)?, pad(k)?);
        let parts = if self.domain == Domain::Complex {
            2usize
        } else {
            1
        };
        let input = |width: usize, scale_len: usize, reuse: bool| {
            let extra = usize::from(reuse && !self.fast);
            let planes = parts * (count + extra) + (parts - 1) * extra;
            let scales = scale_len.checked_mul(2 * (1 + extra))?;
            kp.checked_mul(width)?
                .checked_mul(planes)?
                .checked_add(scales)?
                .checked_add(PAD - 1)
        };
        // Only the B scale vector uses padded n. B and C store n columns.
        let a = input(mp, mp, self.reuse_a).ok_or(Error::Overflow)?;
        let b = input(n, np, self.reuse_b).ok_or(Error::Overflow)?;
        let size = mp.checked_mul(n).ok_or(Error::Overflow)?;
        let product = self.product_bytes(size, parts).ok_or(Error::Overflow)?;
        let total = a
            .checked_add(b)
            .and_then(|x| x.checked_add(PAD - 1))
            .and_then(|x| x.checked_add(product))
            .ok_or(Error::Overflow)?;
        Ok(Workspace { a, b, total })
    }

    // src/oz2/core/product_workspace.hpp. No pointer arrays for INT8.
    fn product_bytes(self, size: usize, parts: usize) -> Option<usize> {
        let mid = size.checked_mul(parts)?;
        let mut peak = if self.fast {
            0
        } else {
            mid.checked_mul(4)?.checked_add(BLAS)?
        };
        let group_bytes = size.min(GROUP_LIMIT).checked_mul(4 * parts)?;
        let moduli = &self.domain.moduli()[..self.num_moduli];
        let mut first = 0;
        let mut offset = 0usize;
        while first < moduli.len() {
            let mut product = 1u32;
            let mut end = first;
            for &q in moduli[first..].iter().take(4) {
                let Some(next) = product.checked_mul(q.into()) else {
                    break;
                };
                product = next;
                end += 1;
            }
            let buffers = group_bytes.checked_mul(end - first)?;
            peak = peak.max(
                offset
                    .checked_add(group_bytes.max(BLAS))?
                    .checked_add(buffers)?,
            );
            offset = offset.checked_add(group_bytes)?;
            first = end;
        }
        // Above the grouping limit upstream still retains the grouped scratch bound.
        if size > GROUP_LIMIT {
            for i in 0..moduli.len() {
                let gap = if i + 1 < moduli.len() {
                    mid.max(BLAS)
                } else {
                    BLAS
                };
                peak = peak.max(
                    mid.checked_mul(i)?
                        .checked_add(gap)?
                        .checked_add(mid.checked_mul(4)?)?,
                );
            }
        }
        Some(peak)
    }
}
