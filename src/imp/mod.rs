pub mod scalar;
pub mod simd;

pub use fearless_simd::Level;

/// Returns the best SIMD level supported by the current CPU.
///
/// With the `std` feature this uses runtime feature detection on x86/x86_64. Otherwise (and
/// on every other architecture) the level is chosen at compile time from the enabled target
/// features.
#[inline]
pub fn get_level() -> Level {
  Level::try_detect().unwrap_or_else(Level::baseline)
}

/// Updates the adler32 state `(a, b)` with `data`, using the given SIMD level.
#[inline]
pub fn update(level: Level, a: u16, b: u16, data: &[u8]) -> (u16, u16) {
  // A scalar loop is faster than emulated vector operations, and for inputs this short the
  // SIMD kernel would mostly run its scalar tail anyway, after paying for dispatch.
  if level.is_fallback() || data.len() < 32 {
    return scalar::update(a, b, data);
  }

  fearless_simd::dispatch!(level, simd => simd::update(simd, a, b, data))
}

/// Calls `f` with the name and [`Level`] of every SIMD level the current CPU supports,
/// weakest first. The scalar fallback level is not included.
///
/// Intended for tests, fuzzing and benchmarks.
#[allow(unused_mut, unused_variables)]
pub fn for_each_level(mut f: impl FnMut(&'static str, Level)) {
  #[allow(unused_variables)]
  let level = get_level();

  #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
  {
    use fearless_simd::Simd;
    if let Some(s) = level.as_sse2() {
      f("sse2", s.level());
    }
    if let Some(s) = level.as_sse4_2() {
      f("sse4.2", s.level());
    }
    if let Some(s) = level.as_avx2() {
      f("avx2", s.level());
    }
    if let Some(s) = level.as_avx512() {
      f("avx512", s.level());
    }
  }
  #[cfg(target_arch = "aarch64")]
  if level.as_neon().is_some() {
    f("neon", level);
  }
  #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
  if level.as_wasm_simd128().is_some() {
    f("wasm_simd128", level);
  }
}
