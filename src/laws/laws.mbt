///|
/// Aligns an unsigned byte offset up to `align` (positive power-of-two/divisor).
pub fn align_up(
  offset : Int32,
  align : Int32,
) -> Int32 where {
  proof_require: offset >= 0 && align > 0 && offset <= 2147483647 - align,
  proof_ensure: r => r >= offset && r < offset + align && r % align == 0,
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
