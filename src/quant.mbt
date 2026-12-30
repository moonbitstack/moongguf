// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Pure format-level header geometry of a quantized block (zero float math).
#derive(Eq, Debug)
pub(all) struct BlockLayout {
  kind : GgmlType
  block_size : Int32
  bytes_per_block : Int32
  scale_offset : Int32
  scale_bytes : Int32
  min_offset : Int32
  min_bytes : Int32
  quants_offset : Int32
  quants_bytes : Int32
  is_microscaling : Bool
  is_ternary : Bool
}

///|
/// Structural fault reported by `validate_block_stream`.
#derive(Eq, Debug)
pub(all) struct BlockFault {
  block_index : Int64
  byte_offset : Int64
  reason : String
}

///|
fn mk_layout(
  kind : GgmlType,
  scale_offset : Int32,
  scale_bytes : Int32,
  min_offset : Int32,
  min_bytes : Int32,
  quants_offset : Int32,
  quants_bytes : Int32,
  is_microscaling~ : Bool = false,
  is_ternary~ : Bool = false,
) -> BlockLayout {
  {
    kind,
    block_size: kind.block_size(),
    bytes_per_block: kind.bytes_per_block(),
    scale_offset,
    scale_bytes,
    min_offset,
    min_bytes,
    quants_offset,
    quants_bytes,
    is_microscaling,
    is_ternary,
  }
}

///|
/// Return the binary field layout descriptor for any `GgmlType`.
pub fn BlockLayout::of(kind : GgmlType) -> BlockLayout {
  match kind {
    Q4_0 => mk_layout(kind, 0, 2, -1, 0, 2, 16)
    Q4_1 => mk_layout(kind, 0, 2, 2, 2, 4, 16)
    Q5_0 => mk_layout(kind, 0, 2, -1, 0, 6, 16)
    Q5_1 => mk_layout(kind, 0, 2, 2, 2, 8, 16)
    Q8_0 => mk_layout(kind, 0, 2, -1, 0, 2, 32)
    Q8_1 => mk_layout(kind, 0, 4, 4, 4, 8, 32)
    Q2_K => mk_layout(kind, 80, 2, 82, 2, 16, 64)
    Q3_K => mk_layout(kind, 108, 2, -1, 0, 32, 64)
    Q4_K => mk_layout(kind, 0, 2, 2, 2, 16, 128)
    Q5_K => mk_layout(kind, 0, 2, 2, 2, 48, 128)
    Q6_K => mk_layout(kind, 208, 2, -1, 0, 0, 128)
    Q8_K => mk_layout(kind, 0, 4, -1, 0, 4, 256)
    IQ1_S => mk_layout(kind, 0, 2, -1, 0, 2, 32)
    IQ1_M => mk_layout(kind, 48, 8, -1, 0, 0, 32)
    IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S =>
      mk_layout(kind, 0, 2, -1, 0, 2, 64)
    IQ4_NL => mk_layout(kind, 0, 2, -1, 0, 2, 16)
    IQ4_XS => mk_layout(kind, 0, 2, -1, 0, 8, 128)
    TQ1_0 => mk_layout(kind, 52, 2, -1, 0, 0, 48, is_ternary=true)
    TQ2_0 => mk_layout(kind, 64, 2, -1, 0, 0, 64, is_ternary=true)
    MXFP4 => mk_layout(kind, 0, 1, -1, 0, 1, 16, is_microscaling=true)
    MXFP6_E2M3 | MXFP6_E3M2 =>
      mk_layout(kind, 0, 1, -1, 0, 1, 24, is_microscaling=true)
    MXFP8_E4M3 | MXFP8_E5M2 =>
      mk_layout(kind, 0, 1, -1, 0, 1, 32, is_microscaling=true)
    NVFP4 => mk_layout(kind, 0, 4, -1, 0, 4, 32, is_microscaling=true)
    Q1_0 | Q2_0 => mk_layout(kind, 0, 2, -1, 0, 2, 16)
    _ => mk_layout(kind, -1, 0, -1, 0, 0, kind.bytes_per_block())
  }
}

///|
/// Verify an OCP MX `UE8M0` shared exponent scale byte using `@moonnum/fp.Ue8m0`.
/// Byte `0xFF` represents NaN in OCP MX v1.0 and is reported as invalid.
pub fn mx_scale_valid(raw : Byte) -> Bool {
  let u = @fp.Ue8m0::from_bits(raw.to_uint())
  u.to_bits() < 0xFFU
}

///|
/// Validate the structural integrity of a packed tensor byte stream for `kind`.
/// Checks block alignment, BitNet `TQ1_0` base-3 byte range (`< 243`), and
/// OCP MX `UE8M0` shared exponent scale validity.
pub fn validate_block_stream(kind : GgmlType, data : BytesView) -> BlockFault? {
  let layout = BlockLayout::of(kind)
  let bb = layout.bytes_per_block
  let len = data.length()
  if bb <= 0 || len % bb != 0 {
    return Some({
      block_index: (len / (if bb > 0 { bb } else { 1 })).to_int64(),
      byte_offset: len.to_int64(),
      reason: "byte length \{len} is not a multiple of block size \{bb}",
    })
  }
  let blocks = len / bb
  match kind {
    TQ1_0 =>
      for bi = 0; bi < blocks; bi = bi + 1 {
        let base = bi * bb
        for j = 0; j < 48; j = j + 1 {
          let v = data[base + j].to_int()
          if v >= 243 {
            return Some({
              block_index: bi.to_int64(),
              byte_offset: (base + j).to_int64(),
              reason: "TQ1_0 byte \{v} out of base-3 range [0, 242]",
            })
          }
        }
      }
    MXFP4 | MXFP6_E2M3 | MXFP6_E3M2 | MXFP8_E4M3 | MXFP8_E5M2 =>
      for bi = 0; bi < blocks; bi = bi + 1 {
        let base = bi * bb
        let scale_b = data[base + layout.scale_offset]
        if !mx_scale_valid(scale_b) {
          return Some({
            block_index: bi.to_int64(),
            byte_offset: (base + layout.scale_offset).to_int64(),
            reason: "OCP MX UE8M0 scale byte 0xFF (NaN)",
          })
        }
      }
    _ => ()
  }
  None
}
