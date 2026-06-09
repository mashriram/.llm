/// AVX-512 VNNI signed INT8 GEMM kernel
pub unsafe fn gemm_int8_vnni(
    m: usize,
    n: usize,
    k: usize,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
    {
        use std::arch::x86_64::*;
        // We block by 16 columns (512-bit vector fits 16 i32 elements)
        for row in 0..m {
            let mut col = 0;
            while col + 16 <= n {
                let mut acc = _mm512_setzero_si512();

                for dot in 0..k {
                    let a_val = *a.add(row * k + dot) as i32;
                    let a_broadcast = _mm512_set1_epi32(a_val);

                    // Load 16 elements of B[dot, col..col+16] (16 bytes)
                    let b_ptr = b.add(dot * n + col);
                    // Load 128 bits (16 bytes)
                    let b_128 = _mm_loadu_si128(b_ptr as *const __m128i);
                    // Sign extend 16 i8 elements to 16 i32 elements in 512-bit register
                    let b_512 = _mm512_cvtepi8_epi32(b_128);

                    // Accumulate using 32-bit vector multiplication
                    let prod = _mm512_mullo_epi32(a_broadcast, b_512);
                    acc = _mm512_add_epi32(acc, prod);
                }

                let c_ptr = c.add(row * n + col);
                let c_existing = _mm512_loadu_si512(c_ptr as *const __m512i);
                let c_updated = _mm512_add_epi32(c_existing, acc);
                _mm512_storeu_si512(c_ptr as *mut __m512i, c_updated);

                col += 16;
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

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vnni")))]
    {
        // Fallback to AVX2 if available, else scalar
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                super::avx2::gemm_int8_avx2(m, n, k, a, b, c);
                return;
            }
        }

        // Scalar fallback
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
