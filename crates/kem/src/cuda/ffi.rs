use core::ffi::c_void;

pub(super) type Stream = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub offset: usize,
    pub len: usize,
}

#[repr(u32)]
pub(super) enum Hash {
    Sha3_256,
    Sha3_512,
    Shake128,
    Shake256,
}

unsafe extern "C" {
    pub fn cudaSetDevice(device: i32) -> i32;
    pub fn cudaStreamCreateWithFlags(stream: *mut Stream, flags: u32) -> i32;
    pub fn cudaStreamSynchronize(stream: Stream) -> i32;
    pub fn cudaStreamDestroy(stream: Stream) -> i32;
    pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(ptr: *mut c_void) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: Stream,
    ) -> i32;

    pub fn latrust_keygen(stream: Stream, n: u32, ek: *mut u8, dk: *mut u8) -> i32;
    pub fn latrust_encaps(
        stream: Stream,
        n: u32,
        ek: *const u8,
        shared: *mut u8,
        ct: *mut u8,
    ) -> i32;
    pub fn latrust_decaps(
        stream: Stream,
        n: u32,
        dk: *const u8,
        ct: *const u8,
        shared: *mut u8,
    ) -> i32;
    pub fn latrust_check_keys(
        stream: Stream,
        n: u32,
        key: *const u8,
        secret: bool,
        flag: *mut i32,
    ) -> i32;
    pub fn latrust_hash(
        stream: Stream,
        n: u32,
        algorithm: Hash,
        data: *const u8,
        spans: *const Span,
        uniform_len: usize,
        out: *mut u8,
        out_len: usize,
    ) -> i32;
}
