# Changelog

## 0.4.0 - Unreleased

### Breaking Changes

- **msrv**: minimum supported Rust version is now 1.89 (edition 2021)
- **arm**: 32-bit ARM (`arm`, `thumbv7neon`) no longer has a NEON implementation and uses
  the scalar one; `aarch64` NEON is unaffected
- **imp**: the `#[doc(hidden)]` `imp` module was rewritten; the per-backend modules
  (`sse2`, `ssse3`, `avx2`, `avx512`, `neon`, `wasm`) and `Adler32Imp` are gone

### Features

- **simd**: replace the six hand-written `unsafe` SIMD backends with one safe implementation,
  generic over [fearless_simd](https://crates.io/crates/fearless_simd), with runtime dispatch
  across SSE2, SSE4.2, AVX2, AVX-512, NEON (aarch64) and wasm simd128
- **avx512**: available on stable Rust; no longer requires the `nightly` feature, and uses
  AVX-512 VNNI (`vpdpbusd`) for its hot loop
- **safety**: the crate is now `#![forbid(unsafe_code)]`
- **features**: `nightly` and `const-generics` are deprecated no-ops

## 0.3.3 - 2021-04-14

### Features

- **from_checksum**: add `Adler32::from_checksum`

### Performance Improvements

- **scalar**: improve scalar performance by 90-600%
  - Defer modulo until right before u16 overflow
