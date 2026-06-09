use std::arch::x86_64::*;

/// High-performance AVX2 signed INT8 GEMM kernel: C += A * B
/// A is activations (m x k), B is weight tile (k x n), C is accumulator output (m x n)
pub unsafe fn gemm_int8_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
) {
    // We block by 8 columns (since 256-bit vector fits 8 i32 elements)
    for row in 0..m {
        let mut col = 0;
        while col + 8 <= n {
            // Initialize 8 accumulators for C[row, col..col+8]
            let mut acc = _mm256_setzero_si256();

            for dot in 0..k {
                // Load and broadcast A[row, dot]
                let a_val = *a.add(row * k + dot) as i32;
                let a_broadcast = _mm256_set1_epi32(a_val);

                // Load 8 elements of B[dot, col..col+8] (8 bytes)
                let b_ptr = b.add(dot * n + col);
                // Load 64 bits of data into 128-bit register
                let b_128 = _mm_loadl_epi64(b_ptr as *const __m128i);
                // Sign-extend 8 i8 elements to 8 i32 elements in 256-bit register
                let b_256 = _mm256_cvtepi8_epi32(b_128);

                // Perform vector multiply: a_broadcast * b_256
                // AVX2 does not have a direct 32-bit mullo in one instruction for epi32
                // but _mm256_mullo_epi32 is standard in AVX2
                let prod = _mm256_mullo_epi32(a_broadcast, b_256);

                // Accumulate
                acc = _mm256_add_epi32(acc, prod);
            }

            // Load existing C values, add accumulators, and store back
            let c_ptr = c.add(row * n + col);
            let c_existing = _mm256_loadu_si256(c_ptr as *const __m256i);
            let c_updated = _mm256_add_epi32(c_existing, acc);
            _mm256_storeu_si256(c_ptr as *mut __m256i, c_updated);

            col += 8;
        }

        // Clean up remaining columns (less than 8)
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
