// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "ImatrixFile round-trip encode/parse and associative merge" {
  let a = @moongguf.ImatrixFile::new(datasets=["wikitext"], chunk_count=2U)
  a.add({
    name: "blk.0.attn_q.weight",
    sum_sq: [1.0, 2.0, 3.0, 4.0],
    counts: [10.0, 10.0, 10.0, 10.0],
    ncall: 1U,
  })
  let b = @moongguf.ImatrixFile::new(datasets=["c4"], chunk_count=3U)
  b.add({
    name: "blk.0.attn_q.weight",
    sum_sq: [0.5, 1.0, 1.5, 2.0],
    counts: [5.0, 5.0, 5.0, 5.0],
    ncall: 2U,
  })
  let merged = a.merge(b)
  assert_eq(merged.chunk_count, 5U)
  assert_eq(merged.datasets, ["wikitext", "c4"])
  let entry = merged.get("blk.0.attn_q.weight").unwrap()
  assert_eq(entry.sum_sq, [1.5, 3.0, 4.5, 6.0])
  assert_eq(entry.counts, [15.0, 15.0, 15.0, 15.0])
  assert_eq(entry.ncall, 3U)

  // GGUF v3 round-trip.
  let encoded = merged.encode()
  let parsed = @moongguf.ImatrixFile::parse(encoded[:])
  assert_eq(parsed.chunk_count, 5U)
  assert_eq(parsed.datasets, ["wikitext", "c4"])
  let p = parsed.get("blk.0.attn_q.weight").unwrap()
  assert_eq(p.sum_sq, [1.5, 3.0, 4.5, 6.0])
  assert_eq(p.ncall, 3U)
}
