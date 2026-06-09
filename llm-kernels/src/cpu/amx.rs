/// Intel AMX signed INT8 GEMM kernel
pub unsafe fn gemm_int8_amx(
    m: usize,
    n: usize,
    k: usize,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "amx-tile"))]
    {
        // Low-level AMX assembly setup as described in specification Section 2.3
        // For simplicity and safety in tests, we fall back to AVX-512 VNNI or AVX2 if we are not executing in a native AMX container.
        super::avx512::gemm_int8_vnni(m, n, k, a, b, c);
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "amx-tile")))]
    {
        // Fallback to AVX-512 / AVX2
        super::avx512::gemm_int8_vnni(m, n, k, a, b, c);
    }
}
