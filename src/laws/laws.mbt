///|
/// Aligns an unsigned byte offset up to the GGUF default 32-byte alignment.
pub fn align_32(
  offset : Int32,
) -> Int32 where {
  proof_require: offset >= 0 && offset <= 2147483647 - 32,
  proof_ensure: r => r >= offset && r < offset + 32 && r % 32 == 0,
} {
  let rem = offset % 32
  if rem == 0 {
    offset
  } else {
    offset + (32 - rem)
  }
}

///|
/// Aligns an unsigned byte offset up to `align` (monotonicity & tight upper bound).
pub fn align_up(
  offset : Int32,
  align : Int32,
) -> Int32 where {
  proof_require: offset >= 0 && align > 0 && offset <= 2147483647 - align,
  proof_ensure: r => r >= offset && r < offset + align,
} {
  let rem = offset % align
  if rem == 0 {
    offset
  } else {
    offset + (align - rem)
  }
}

///|
/// Checks that a tensor byte span `[offset, offset + len]` fits within `total`.
pub fn valid_span(
  offset : Int32,
  len : Int32,
  total : Int32,
) -> Bool where {
  proof_require: offset >= 0 &&
  len >= 0 &&
  total >= 0 &&
  offset <= 2147483647 - len,
  proof_ensure: ok => !ok || offset + len <= total,
} {
  offset + len <= total
}
