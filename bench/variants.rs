use criterion::{
  black_box, criterion_group, criterion_main, measurement::Measurement, BenchmarkGroup,
  Criterion, Throughput,
};
use rand::{rngs::SmallRng, RngCore, SeedableRng};
use simd_adler32::imp::{self, scalar, Level};

pub fn bench(c: &mut Criterion) {
  let mut data = [0; 100_000];
  let mut group = c.benchmark_group("variants");

  SmallRng::from_entropy().fill_bytes(&mut data[..]);

  let mut levels = Vec::new();
  imp::for_each_level(|name, level| levels.push((name, level)));

  for (name, level) in levels.into_iter().rev() {
    bench_variant(&mut group, name, &data, |a, b, data| {
      imp::update(level, a, b, data)
    });
  }

  bench_variant(&mut group, "fallback", &data, |a, b, data| {
    let level = Level::fallback();
    fearless_simd::dispatch!(level, simd => imp::simd::update(simd, a, b, data))
  });

  bench_variant(&mut group, "scalar", &data, scalar::update);
}

fn bench_variant<M, F>(g: &mut BenchmarkGroup<M>, name: &str, data: &[u8], imp: F)
where
  M: Measurement,
  F: Fn(u16, u16, &[u8]) -> (u16, u16),
{
  g.throughput(Throughput::Bytes(10)).bench_with_input(
    format!("{}-10b", name),
    &data[..10],
    |b, data| b.iter(|| black_box(imp(1, 0, data))),
  );

  g.throughput(Throughput::Bytes(10_000)).bench_with_input(
    format!("{}-10k", name),
    &data[..10_000],
    |b, data| b.iter(|| black_box(imp(1, 0, data))),
  );

  g.throughput(Throughput::Bytes(100_000)).bench_with_input(
    format!("{}-100k", name),
    &data[..100_000],
    |b, data| b.iter(|| black_box(imp(1, 0, data))),
  );
}

criterion_group!(benches, bench);
criterion_main!(benches);
