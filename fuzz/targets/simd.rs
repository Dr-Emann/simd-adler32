#![no_main]
#[macro_use]
extern crate libfuzzer_sys;

use simd_adler32::imp::{self, scalar};

// The first four bytes seed the starting state, the rest is hashed. Every SIMD level the CPU
// supports must agree with the scalar implementation.
fuzz_target!(|data: &[u8]| {
  let (a, b, data) = match data {
    [a0, a1, b0, b1, rest @ ..] => (
      u16::from_le_bytes([*a0, *a1]),
      u16::from_le_bytes([*b0, *b1]),
      rest,
    ),
    _ => (1, 0, data),
  };

  let expected = scalar::update(a, b, data);
  imp::for_each_level(|name, level| {
    assert_eq!(imp::update(level, a, b, data), expected, "{}", name);
  });
});
