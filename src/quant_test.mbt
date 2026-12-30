// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "BlockLayout covers K-quants, I-quants, ternary, and OCP MX" {
  let q4k = @moongguf.BlockLayout::of(@moongguf.Q4_K)
  assert_eq(q4k.block_size, 256)
  assert_eq(q4k.bytes_per_block, 144)
  assert_eq(q4k.scale_bytes, 2)
  assert_eq(q4k.min_bytes, 2)

  let tq1 = @moongguf.BlockLayout::of(@moongguf.TQ1_0)
  assert_eq(tq1.is_ternary, true)
  assert_eq(tq1.bytes_per_block, 54)

  let mx4 = @moongguf.BlockLayout::of(@moongguf.MXFP4)
  assert_eq(mx4.is_microscaling, true)
  assert_eq(mx4.bytes_per_block, 17)
  assert_eq(mx4.scale_bytes, 1)

  let mx6 = @moongguf.BlockLayout::of(@moongguf.MXFP6_E2M3)
  assert_eq(mx6.is_microscaling, true)
  assert_eq(mx6.bytes_per_block, 25)

  let mx8 = @moongguf.BlockLayout::of(@moongguf.MXFP8_E4M3)
  assert_eq(mx8.is_microscaling, true)
  assert_eq(mx8.bytes_per_block, 33)
}

///|
test "validate_block_stream catches TQ1_0 out-of-range and MX UE8M0 NaN" {
  // Valid TQ1_0 block (all bytes 0 < 243).
  let ok_tq = Bytes::make(54, b'\x00')
  assert_eq(@moongguf.validate_block_stream(@moongguf.TQ1_0, ok_tq[:]), None)

  // Invalid TQ1_0 block with byte 243 at index 5.
  let bad_arr = FixedArray::make(54, b'\x00')
  bad_arr[5] = b'\xf3'
  let bad_tq = Bytes::from_array(bad_arr[:])
  let fault = @moongguf.validate_block_stream(@moongguf.TQ1_0, bad_tq[:])
  assert_eq(fault is Some(_), true)
  assert_eq(fault.unwrap().byte_offset, 5L)

  // Truncated block stream.
  assert_eq(
    @moongguf.validate_block_stream(@moongguf.Q4_0, Bytes::make(10, b'\x00')[:])
    is Some(_),
    true,
  )

  // Valid vs NaN UE8M0 scale byte on MXFP4.
  let ok_mx = Bytes::make(17, b'\x7f')
  assert_eq(@moongguf.validate_block_stream(@moongguf.MXFP4, ok_mx[:]), None)
  let bad_mx_arr = FixedArray::make(17, b'\x00')
  bad_mx_arr[0] = b'\xff'
  let bad_mx = Bytes::from_array(bad_mx_arr[:])
  assert_eq(
    @moongguf.validate_block_stream(@moongguf.MXFP4, bad_mx[:]) is Some(_),
    true,
  )
}
