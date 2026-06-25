/// ARM64 NEON signed INT8 GEMM kernel
pub unsafe fn gemm_int8_neon(
    m: usize,
    n: usize,
    k: usize,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // We block by 4 columns (128-bit vector fits 4 i32 elements)
        for row in 0..m {
            let mut col = 0;
            while col + 4 <= n {
                let mut acc = vdupq_n_s32(0);

                for dot in 0..k {
                    let a_val = *a.add(row * k + dot) as i32;
                    let a_broadcast = vdupq_n_s32(a_val);

                    // Load 4 elements of B[dot, col..col+4] (4 bytes)
                    let b_ptr = b.add(dot * n + col);
                    // Load 4 bytes and sign extend to i32
                    let b_bytes = std::slice::from_raw_parts(b_ptr, 4);
                    let b_vec = vld1q_s32(
                        [
                            b_bytes[0] as i32,
                            b_bytes[1] as i32,
                            b_bytes[2] as i32,
                            b_bytes[3] as i32,
                        ]
                        .as_ptr(),
                    );

                    // Accumulate product
                    acc = vaddq_s32(acc, vmulq_s32(a_broadcast, b_vec));
                }

                // Load existing, add and store
                let c_ptr = c.add(row * n + col);
                let c_existing = vld1q_s32(c_ptr);
                let c_updated = vaddq_s32(c_existing, acc);
                vst1q_s32(c_ptr, c_updated);

                col += 4;
            }

            while col < n {
                let mut sum = 0i32;
                for dot in 0..k {
                    sum += (*a.add(row * k + dot) as i32) * (*b.add(dot * n + col) as i32);
                }
                *c.add(row * n + col) += sum;
                col += 1;
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // Scalar fallback for compilation on non-aarch64 hosts
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0i32;
                for dot in 0..k {
                    sum += (*a.add(row * k + dot) as i32) * (*b.add(dot * n + col) as i32);
                }
                *c.add(row * n + col) += sum;
            }
        }
    }
}
