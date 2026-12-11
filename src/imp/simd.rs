//! Portable SIMD implementation, generic over every [`fearless_simd`] level.
//!
//! The data is processed in blocks of one native vector (`W = S::u8s::LEN` bytes). For a
//! chunk of `n` blocks `x[k][j]` (`k < n`, `j < W`) and a starting state `(a, b)`, the adler32
//! update is
//!
//! ```text
//! a' = a + sum(x)
//! b' = b + W n a + sum_k sum_j (W (n - k) - j) x[k][j]
//!    = b + W n a + W T - sum_j j C[j]
//! ```
//!
//! where `C[j] = sum_k x[k][j]` are the column sums and `T = sum_k sum_j C_k[j]` is the sum of
//! the running column sums `C_k` after each block `k`.
//!
//! The hot loop only widens bytes to `u16` and adds: `C` and the running sum of `C` are kept in
//! `u16` lanes for a group of `GROUP` blocks, then flushed into `u32` accumulators. This lowers
//! to a handful of cheap instructions on every backend (SSE2 included), and the multiplications
//! by the column positions happen once per chunk.
//!
//! On the AVX-512 level, a kernel using the VNNI `vpdpbusd` instruction (multiply bytes by
//! their positions and sum them, in one instruction) replaces the generic hot loop.
use fearless_simd::prelude::*;
use fearless_simd_macros::simd;

const MOD: u32 = 65521;
const NMAX: usize = 5552;
/// Blocks accumulated in `u16` lanes before flushing into `u32` lanes.
///
/// The low and high halves of the running column sums are added together before widening, so
/// `2 * 255 * (1 + 2 + ... + GROUP)` must fit in a `u16`.
const GROUP: usize = 15;
/// Most blocks per chunk for the `u16` chunk column sums not to overflow.
const MAX_CHUNK_BLOCKS: usize = u16::MAX as usize / 255;

const _: () = assert!(255 * GROUP * (GROUP + 1) <= u16::MAX as usize);

/// Position of each byte within a block (up to the widest native vector, 64 bytes).
const POSITIONS: [u16; 64] = {
  let mut p = [0; 64];
  let mut i = 0;
  while i < p.len() {
    p[i] = i as u16;
    i += 1;
  }
  p
};

/// Bytes per block: one native vector.
#[inline(always)]
const fn block_size<S: Simd>() -> usize {
  S::u8s::LEN
}

/// Bytes per chunk: the most whole blocks that keep the `u32` accumulators (`NMAX`) and the
/// `u16` chunk column sums (`MAX_CHUNK_BLOCKS`) from overflowing, rounded down to a multiple
/// of 4 blocks so that the AVX-512 VNNI kernel (which processes 4 blocks at a time) never
/// leaves blocks for the generic path in the middle of the data.
#[inline(always)]
const fn chunk_size<S: Simd>() -> usize {
  let blocks = NMAX / block_size::<S>();
  let blocks = if blocks < MAX_CHUNK_BLOCKS {
    blocks
  } else {
    MAX_CHUNK_BLOCKS
  };
  blocks / 4 * 4 * block_size::<S>()
}

/// Updates the adler32 state `(a, b)` with `data`.
#[simd]
pub fn update<S: Simd>(simd: S, a: u16, b: u16, data: &[u8]) -> (u16, u16) {
  let mut a = u32::from(a) % MOD;
  let mut b = u32::from(b) % MOD;

  for chunk in data.chunks(chunk_size::<S>()) {
    let blocks_len = chunk.len() / block_size::<S>() * block_size::<S>();
    let (blocks, remainder) = chunk.split_at(blocks_len);

    update_blocks(simd, &mut a, &mut b, blocks);

    for &byte in remainder {
      a += u32::from(byte);
      b += a;
    }

    a %= MOD;
    b %= MOD;
  }

  (a as u16, b as u16)
}

/// Updates `(a, b)` with `blocks`, whose length is a multiple of the block size and at most
/// the chunk size. Does not reduce modulo `MOD`.
#[inline(always)]
fn update_blocks<S: Simd>(simd: S, a: &mut u32, b: &mut u32, mut blocks: &[u8]) {
  let block_size = block_size::<S>();
  debug_assert!(
    blocks.len().is_multiple_of(block_size) && blocks.len() <= chunk_size::<S>()
  );

  // AVX-512 VNNI multiplies and sums the bytes by their positions in a single instruction.
  // The `Avx512` level always includes `avx512vnni`.
  #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
  if let Some(avx512) = simd.level().as_avx512() {
    blocks = x86::update_blocks_avx512_vnni(avx512, a, b, blocks);
  }

  if blocks.is_empty() {
    return;
  }

  let zero16 = S::u16s::splat(simd, 0);
  // Column sums `C` over the whole chunk, for the low and high half of each block.
  let mut col_lo = zero16;
  let mut col_hi = zero16;
  // Byte sum of all completed groups (spread over the lanes).
  let mut sum_v = S::u32s::splat(simd, 0);
  // `T`, spread over the lanes.
  let mut t_v = S::u32s::splat(simd, 0);

  for group in blocks.chunks(GROUP * block_size) {
    // Column sums within this group, and the sum of those after each block.
    let mut c1_lo = zero16;
    let mut c1_hi = zero16;
    let mut c2_lo = zero16;
    let mut c2_hi = zero16;

    for block in group.chunks_exact(block_size) {
      let (lo, hi) = S::u8s::from_slice(simd, block).widen();
      c1_lo += lo;
      c1_hi += hi;
      c2_lo += c1_lo;
      c2_hi += c1_hi;
    }

    // Every block of this group also sees the bytes of all previous groups.
    let group_blocks = (group.len() / block_size) as u32;
    t_v += sum_v * group_blocks + (c2_lo + c2_hi).pairwise_widening_add();
    sum_v += (c1_lo + c1_hi).pairwise_widening_add();
    col_lo += c1_lo;
    col_hi += c1_hi;
  }

  let half = block_size / 2;
  let positions = col_lo
    .pairwise_dot_product(S::u16s::from_slice(simd, &POSITIONS[..half]))
    + col_hi
      .pairwise_dot_product(S::u16s::from_slice(simd, &POSITIONS[half..block_size]));

  // The true result fits in a `u32`, but intermediate terms may wrap.
  let n = (blocks.len() / block_size) as u32;
  let t = t_v.reduce_sum();
  *b = b
    .wrapping_add(*a * n * block_size as u32)
    .wrapping_add(t.wrapping_mul(block_size as u32))
    .wrapping_sub(positions.reduce_sum());
  *a += sum_v.reduce_sum();
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
  #[cfg(target_arch = "x86")]
  use core::arch::x86::*;
  #[cfg(target_arch = "x86_64")]
  use core::arch::x86_64::*;
  use fearless_simd::{i8x64, prelude::*, u8x64};

  const BLOCK_SIZE: usize = 64;
  /// Blocks per loop iteration, each with its own `vpdpbusd` accumulator to hide its latency.
  const UNROLL: usize = 4;

  /// Weight of each byte within a block: the number of times it is added to `b`.
  const WEIGHTS: [i8; BLOCK_SIZE] = {
    let mut w = [0; BLOCK_SIZE];
    let mut i = 0;
    while i < BLOCK_SIZE {
      w[i] = (BLOCK_SIZE - i) as i8;
      i += 1;
    }
    w
  };

  fearless_simd::kernel!(
    /// Updates `(a, b)` with the longest prefix of `blocks` that is a multiple of
    /// `UNROLL * BLOCK_SIZE` bytes, and returns the rest. Does not reduce modulo `MOD`;
    /// `blocks` must be at most `NMAX` bytes.
    ///
    /// For `n` blocks `x[k]` with byte sums `S_k`:
    ///
    /// ```text
    /// a' = a + sum_k S_k
    /// b' = b + 64 n a + 64 sum_k (S_0 + ... + S_{k-1}) + sum_k dot(x[k], WEIGHTS)
    /// ```
    #[inline(always)]
    pub(super) fn update_blocks_avx512_vnni<'a>(
      avx512: Avx512,
      a: &mut u32,
      b: &mut u32,
      blocks: &'a [u8],
    ) -> &'a [u8] {
      let groups = blocks.chunks_exact(UNROLL * BLOCK_SIZE);
      let rest = groups.remainder();
      let n = (groups.len() * UNROLL) as u32;
      if n == 0 {
        return rest;
      }

      let weights: __m512i = i8x64::from_slice(avx512, &WEIGHTS).into();
      let zero = _mm512_setzero_si512();
      // Byte sums of all previous groups, and the sum of the byte sums preceding each block
      // (64-bit lanes, from `vpsadbw`).
      let mut a_v = zero;
      let mut p_v = zero;
      // Weighted byte sums (32-bit lanes).
      let mut b_v = [zero; UNROLL];

      for group in groups {
        let mut s = [zero; UNROLL];
        for i in 0..UNROLL {
          let block = &group[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE];
          let x: __m512i = u8x64::from_slice(avx512, block).into();
          s[i] = _mm512_sad_epu8(x, zero);
          b_v[i] = _mm512_dpbusd_epi32(b_v[i], x, weights);
        }

        // Block `i` of this group is preceded by `a_v` and by blocks `0..i` of this group.
        let s01 = _mm512_add_epi64(s[0], s[1]);
        let s012 = _mm512_add_epi64(s01, s[2]);
        let preceding = _mm512_add_epi64(_mm512_add_epi64(s[0], s01), s012);
        p_v = _mm512_add_epi64(
          p_v,
          _mm512_add_epi64(_mm512_slli_epi64::<2>(a_v), preceding),
        );
        a_v = _mm512_add_epi64(a_v, _mm512_add_epi64(s012, s[3]));
      }

      let b_v = _mm512_add_epi32(
        _mm512_add_epi32(b_v[0], b_v[1]),
        _mm512_add_epi32(b_v[2], b_v[3]),
      );

      // The true result fits in a `u32`, but intermediate terms may wrap.
      let p = _mm512_reduce_add_epi64(p_v) as u32;
      *b = b
        .wrapping_add(*a * n * BLOCK_SIZE as u32)
        .wrapping_add(p.wrapping_mul(BLOCK_SIZE as u32))
        .wrapping_add(_mm512_reduce_add_epi32(b_v) as u32);
      *a += _mm512_reduce_add_epi64(a_v) as u32;

      rest
    }
  );

  const _: () = assert!(
    UNROLL == 4,
    "the prefix sums above are written out for 4 blocks"
  );
}

#[cfg(test)]
mod tests {
  use super::NMAX;
  use fearless_simd::{dispatch, Level};
  use rand::{rngs::SmallRng, Rng, SeedableRng};

  /// Every SIMD level this machine can run, including the scalar fallback level.
  fn levels() -> Vec<(&'static str, Level)> {
    let mut levels = vec![("fallback", Level::fallback())];
    crate::imp::for_each_level(|name, level| levels.push((name, level)));
    levels
  }

  /// Runs the kernel for every level and block width, checking against `expected`.
  fn assert_all(a: u16, b: u16, data: &[u8], expected: (u16, u16)) {
    for (name, level) in levels() {
      let got = [
        (
          "native",
          dispatch!(level, simd => super::update(simd, a, b, data)),
        ),
        ("public", crate::imp::update(level, a, b, data)),
      ];
      for (path, got) in got {
        assert_eq!(
          got,
          expected,
          "{} {} len({}) a={} b={}",
          name,
          path,
          data.len(),
          a,
          b
        );
      }
    }
  }

  fn assert_sum_eq(data: &[u8]) {
    let expected = adler2::adler32_slice(data);
    assert_all(1, 0, data, (expected as u16, (expected >> 16) as u16));
  }

  #[test]
  fn print_levels() {
    let names: Vec<_> = levels().into_iter().map(|(name, _)| name).collect();
    std::println!("tested levels: {:?}", names);
  }

  #[cfg(not(miri))]
  const LONG: usize = 1024 * 1024;
  #[cfg(miri)]
  const LONG: usize = 10 * 1024;

  fn lengths() -> Vec<usize> {
    let mut lengths = vec![
      0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 383, 1019, 1024,
    ];
    // Chunk sizes of 16, 32 and 64 byte blocks.
    for chunk in [256 * 16, 172 * 32, 84 * 64] {
      lengths.extend_from_slice(&[
        chunk - 1,
        chunk,
        chunk + 1,
        chunk * 2,
        chunk * 2 + 31,
      ]);
    }
    lengths.extend_from_slice(&[super::NMAX, 10 * 1024, LONG]);
    lengths
  }

  #[test]
  fn zeroes() {
    for len in lengths() {
      assert_sum_eq(&vec![0; len]);
    }
  }

  #[test]
  fn ones() {
    for len in lengths() {
      assert_sum_eq(&vec![1; len]);
    }
  }

  #[test]
  fn max() {
    for len in lengths() {
      assert_sum_eq(&vec![0xff; len]);
    }
  }

  #[test]
  fn random() {
    let mut random = vec![0; LONG];
    SmallRng::from_entropy().fill(&mut random[..]);

    for len in lengths() {
      assert_sum_eq(&random[..len]);
    }
  }

  /// Non-trivial starting states, including the largest possible `a` and `b`.
  #[test]
  fn from_checksum() {
    let mut random = vec![0; 3 * NMAX + 7];
    SmallRng::from_entropy().fill(&mut random[..]);

    let states = [
      (0, 0),
      (65520, 65520),
      (0xbeaf, 0xdead),
      (1, 65520),
      (65535, 65535),
    ];
    for (a, b) in states {
      for len in [0, 1, 32, 100, NMAX, random.len()] {
        for data in [&random[..len], &vec![0xff; len][..]] {
          assert_all(a, b, data, crate::imp::scalar::update(a, b, data));
        }
      }
    }
  }

  /// Example calculation from https://en.wikipedia.org/wiki/Adler-32.
  #[test]
  fn wiki() {
    assert_sum_eq(b"Wikipedia");
  }
}
