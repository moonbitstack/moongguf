// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Aligns a 64-bit unsigned byte offset up to the GGUF default 32-byte alignment.
pub fn align_32_i64(
  offset : Int64,
) -> Int64 where {
  proof_require: offset >= 0L && offset <= 9223372036854775775L,
  proof_ensure: r => r >= offset && r < offset + 32L && r % 32L == 0L,
} {
  let rem = offset % 32L
  if rem == 0L {
    offset
  } else {
    offset + (32L - rem)
  }
}

///|
/// Aligns a 64-bit byte offset up to `align` (monotonicity & tight upper bound).
pub fn align_up_i64(
  offset : Int64,
  align : Int64,
) -> Int64 where {
  proof_require: offset >= 0L &&
  align > 0L &&
  offset <= 9223372036854775807L - align,
  proof_ensure: r => r >= offset && r < offset + align && r % align == 0L,
} {
  let rem = offset % align
  if rem == 0L {
    offset
  } else {
    offset + (align - rem)
  }
}

///|
/// Alignment is idempotent: aligning an already aligned 64-bit offset returns it unchanged.
pub fn align_idempotent_i64(
  offset : Int64,
  align : Int64,
) -> Int64 where {
  proof_require: offset >= 0L &&
  align > 0L &&
  offset % align == 0L &&
  offset <= 9223372036854775807L - align,
  proof_ensure: r => r == offset,
} {
  let rem = offset % align
  if rem == 0L {
    offset
  } else {
    offset + (align - rem)
  }
}

///|
/// Checks that a 64-bit tensor byte span `[offset, offset + len]` fits within `total`.
pub fn valid_span_i64(
  offset : Int64,
  len : Int64,
  total : Int64,
) -> Bool where {
  proof_require: offset >= 0L &&
  len >= 0L &&
  total >= 0L &&
  offset <= 9223372036854775807L - len,
  proof_ensure: ok => !ok || offset + len <= total,
} {
  offset + len <= total
}

///|
/// Two adjacent tensor spans `[a, a + len_a)` and `[b, b + len_b)` do not overlap
/// when `b` starts at or after the aligned end of the first tensor.
pub fn spans_disjoint_i64(
  a : Int64,
  len_a : Int64,
  b : Int64,
  len_b : Int64,
  align : Int64,
) -> Bool where {
  proof_require: a >= 0L &&
  len_a >= 0L &&
  b >= 0L &&
  len_b >= 0L &&
  align > 0L &&
  a <= 9223372036854775807L - len_a - align &&
  b <= 9223372036854775807L - len_b &&
  b >= align_up_i64(a + len_a, align),
  proof_ensure: ok => ok && a + len_a <= b,
} {
  let end_a = align_up_i64(a + len_a, align)
  b >= end_a && a + len_a <= b
}

///|
/// Exact quantized block storage bytes are positive and divisible by `bytes_per_block`.
pub fn block_bytes_div_i64(
  n_elements : Int64,
  block_size : Int64,
  bytes_per_block : Int64,
) -> Int64 where {
  proof_require: n_elements > 0L &&
  block_size > 0L &&
  bytes_per_block > 0L &&
  n_elements % block_size == 0L &&
  n_elements / block_size <= 9223372036854775807L / bytes_per_block,
  proof_ensure: r => r > 0L && r % bytes_per_block == 0L,
} {
  let blocks = n_elements / block_size
  blocks * bytes_per_block
}

///|
/// Multi-shard tensor count conservation across two shards.
pub fn split_count_conserve_i64(
  shard_a : Int64,
  shard_b : Int64,
  total : Int64,
) -> Bool where {
  proof_require: shard_a >= 0L &&
  shard_b >= 0L &&
  total >= 0L &&
  shard_a <= 9223372036854775807L - shard_b,
  proof_ensure: ok => !ok || shard_a + shard_b == total,
} {
  shard_a + shard_b == total
}

///|
/// Consuming `cost` from a `Limits` budget preserves a non-negative remaining budget.
pub fn limit_budget_i64(
  budget : Int64,
  cost : Int64,
) -> Int64 where {
  proof_require: budget >= 0L && cost >= 0L && cost <= budget,
  proof_ensure: rem => rem >= 0L && rem + cost == budget,
} {
  budget - cost
}
