use super::*;
use crate::scaling::FAST;
use std::{
    io::Write,
    process::{Command, Stdio},
    ptr::null_mut,
};

unsafe extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(p: *mut c_void) -> i32;
    fn cudaStreamCreateWithFlags(s: *mut Stream, flags: u32) -> i32;
    fn cudaStreamSynchronize(s: Stream) -> i32;
    fn cudaStreamDestroy(s: Stream) -> i32;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        s: Stream,
    ) -> i32;
}

struct Buffer(*mut c_void);
impl Buffer {
    fn upload(bytes: &[u8], stream: Stream) -> Self {
        let mut p = null_mut();
        unsafe {
            status(cudaMalloc(&mut p, bytes.len())).unwrap();
            status(cudaMemcpyAsync(
                p,
                bytes.as_ptr().cast(),
                bytes.len(),
                1,
                stream,
            ))
            .unwrap();
            status(cudaStreamSynchronize(stream)).unwrap();
        }
        Self(p)
    }
    fn download(&self, len: usize, stream: Stream) -> Vec<u8> {
        let mut bytes = vec![0; len];
        unsafe {
            status(cudaMemcpyAsync(
                bytes.as_mut_ptr().cast(),
                self.0,
                len,
                2,
                stream,
            ))
            .unwrap();
            status(cudaStreamSynchronize(stream)).unwrap();
        }
        bytes
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.0);
        }
    }
}

struct Case {
    input: Buffer,
    output: Buffer,
    expected: Vec<u8>,
    bounds: Bounds,
}

impl Case {
    fn new(
        side: &str,
        rows: usize,
        cols: usize,
        padding: usize,
        scratch_bytes: usize,
        stream: Stream,
    ) -> Self {
        let stride = rows + padding;
        let elements = stride * cols;
        let input: Vec<u8> = (0..elements)
            .flat_map(|i| {
                let x = if i % stride >= rows {
                    f64::NAN
                } else if i % stride == 0 || i / stride == 0 {
                    0.0
                } else {
                    ((i * 31 % 199) as f64 - 99.) * 2f64.powi((i % 73) as i32 - 36)
                };
                x.to_ne_bytes()
            })
            .collect();
        let mut child = Command::new("target/scaling-oracle")
            .arg(side)
            .args([rows, cols, stride].map(|v| v.to_string()))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("run tools/build-oracle.sh first");
        child.stdin.take().unwrap().write_all(&input).unwrap();
        let oracle = child.wait_with_output().unwrap();
        assert!(oracle.status.success());
        assert_eq!(oracle.stdout.len(), scratch_bytes - 255);
        Self {
            input: Buffer::upload(&input, stream),
            output: Buffer::upload(&vec![0xa5; scratch_bytes + 257], stream),
            expected: oracle.stdout,
            bounds: Bounds {
                stride,
                elements,
                scratch_bytes,
            },
        }
    }
    fn operand(&self) -> Operand {
        // Force the maximum alignment adjustment from a cudaMalloc base.
        Operand {
            input: self.input.0.cast(),
            scratch: self.output.0.cast::<i8>().wrapping_add(1),
            bounds: self.bounds,
        }
    }
    fn compare(&self, side: &str, stream: Stream) {
        let bytes = self
            .output
            .download(self.bounds.scratch_bytes + 257, stream);
        let end = 256 + self.expected.len();
        assert!(bytes[..256].iter().chain(&bytes[end..]).all(|&b| b == 0xa5));
        if let Some(i) = bytes[256..end]
            .iter()
            .zip(&self.expected)
            .position(|(a, b)| a != b)
        {
            panic!(
                "{side} mismatch at byte {i}: {} vs {}",
                bytes[256 + i],
                self.expected[i]
            );
        }
    }
}

#[test]
#[ignore = "requires A100 and tools/build-oracle.sh"]
fn upstream_scaling() {
    let mut stream = null_mut();
    unsafe {
        status(cudaStreamCreateWithFlags(&mut stream, 1)).unwrap();
    }
    for [m, n, k, p] in [
        [1, 1, 1, 0],
        [255, 257, 256, 0],
        [256, 256, 255, 3],
        [257, 255, 257, 7],
        [31, 37, 1023, 1],
        [33, 9, 1024, 0],
        [17, 13, 1025, 5],
    ] {
        eprintln!("m={m} n={n} k={k} padding={p}");
        let w = FAST.workspace(m, n, k).unwrap();
        let a = Case::new("A", m, k, p, w.a, stream);
        let b = Case::new("B", k, n, p, w.b, stream);
        unsafe {
            let submitted = submit(&FAST, [m, n, k], a.operand(), b.operand(), stream);
            status(cudaStreamSynchronize(stream)).unwrap();
            submitted.unwrap();
        }
        a.compare("A", stream);
        b.compare("B", stream);
    }
    unsafe {
        status(cudaStreamDestroy(stream)).unwrap();
    }
}
