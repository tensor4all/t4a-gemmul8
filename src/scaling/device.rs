use super::{Bounds, Failure, Plan};
use std::ffi::c_void;

type Stream = *mut c_void;

unsafe extern "C" {
    fn t4a_shift_a(
        stream: Stream,
        m: u32,
        k: u32,
        a: *const f64,
        lda: usize,
        scratch: *mut i8,
        shifts: *mut i16,
    ) -> i32;
    fn t4a_pack_a(
        stream: Stream,
        m: u32,
        k: u32,
        a: *const f64,
        lda: usize,
        out: *mut i8,
        ld: usize,
        plane: usize,
        shifts: *mut i16,
    ) -> i32;
    fn t4a_pack_b(
        stream: Stream,
        k: u32,
        n: u32,
        b: *const f64,
        ldb: usize,
        out: *mut i8,
        ld: usize,
        plane: usize,
        shifts: *mut i16,
    ) -> i32;
}

struct Operand {
    input: *const f64,
    scratch: *mut i8,
    bounds: Bounds,
}

fn status(code: i32) -> Result<(), Failure> {
    if code == 0 {
        Ok(())
    } else {
        Err(Failure::Cuda(code))
    }
}

/// Submit A shifts, A packing and fused B scaling on the supplied stream.
///
/// # Safety
/// The current device must own the stream and four disjoint allocations of
/// at least the declared lengths. Inputs must be aligned, initialized f64
/// matrices. Reserve scratch exclusively and keep inputs immutable and all
/// allocations alive until the stream completes, even on a partial failure.
/// Success reports submission only. Check asynchronous errors on completion.
unsafe fn submit(
    plan: &Plan,
    [m, n, k]: [usize; 3],
    a: Operand,
    b: Operand,
    stream: Stream,
) -> Result<(), Failure> {
    let [x, y] = plan.scaling(m, n, k, a.bounds, b.bounds)?;
    let align = |p: *mut i8| p.wrapping_add(p.align_offset(super::PAD));
    let left = align(a.scratch);
    let right = align(b.scratch);
    let sa = left.wrapping_add(x.shifts).cast();
    let sb = right.wrapping_add(y.shifts).cast();
    // The left residue storage doubles as partial sums for k >= 1024.
    unsafe {
        status(t4a_shift_a(
            stream,
            x.rows,
            x.cols,
            a.input,
            a.bounds.stride,
            left,
            sa,
        ))?;
        status(t4a_pack_a(
            stream,
            x.rows,
            x.cols,
            a.input,
            a.bounds.stride,
            left,
            x.ld,
            x.plane,
            sa,
        ))?;
        status(t4a_pack_b(
            stream,
            y.rows,
            y.cols,
            b.input,
            b.bounds.stride,
            right,
            y.ld,
            y.plane,
            sb,
        ))
    }
}

#[cfg(test)]
mod tests;
