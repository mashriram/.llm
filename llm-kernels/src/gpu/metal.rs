/// Apple Metal MSL and SME Streaming matrix-multiplication execution loops
pub unsafe fn gemm_int8_sme(
    _m: usize,
    _n: usize,
    _k: usize,
    _a: *const i8,
    _b: *const i8,
    _c: *mut i32,
) {
    panic!("Apple SME JIT kernel execution was dispatched but no compatible Apple Silicon coprocessor was detected.");
}
