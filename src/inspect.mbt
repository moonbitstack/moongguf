// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Zero-weight-read model topology, parameter count, effective bits per weight,
/// and KV-cache memory estimate produced by inspecting a `Catalog` index alone.
#derive(Eq, Debug)
pub(all) struct ModelSummary {
  tensor_count : Int32
  total_params : Int64
  total_bytes : Int64
  bits_per_weight : Double
  by_type : Map[String, Int64]
  arch : String?
  kv_bytes_per_token : Int64
}

///|
/// Estimate KV-cache memory in bytes for `context_length` tokens assuming
/// `bytes_per_element` bytes per scalar (default 2 for FP16/BF16).
pub fn ModelSummary::estimate_kv_bytes(
  self : ModelSummary,
  context_length : Int64,
  bytes_per_element~ : Int32 = 2,
) -> Int64 {
  if context_length <= 0L || bytes_per_element <= 0 {
    return 0L
  }
  self.kv_bytes_per_token * context_length * bytes_per_element.to_int64() / 2L
}

///|
/// Inspect any `Catalog` (`File`, `PagedFile`, `ShardGroup`, `PagedShardReader`)
/// without touching any tensor weight bytes.
pub fn[C : Catalog] inspect_gguf(catalog : C) -> ModelSummary raise Refused {
  let mut total_params = 0L
  let mut total_bytes = 0L
  let by_type : Map[String, Int64] = Map([])
  let tensors = catalog.tensors()
  for t in tensors {
    let ne = t.n_elements().reinterpret_as_int64()
    let bl = t.byte_length()
    total_params = total_params + ne
    total_bytes = total_bytes + bl
    let tname = t.kind().name()
    let prev = by_type.get(tname).unwrap_or(0L)
    by_type.set(tname, prev + bl)
  }
  let bits_per_weight = if total_params > 0L {
    total_bytes.to_double() * 8.0 / total_params.to_double()
  } else {
    0.0
  }
  let arch_meta = ArchMeta::from_meta(catalog.meta())
  let (arch, kv_bytes_per_token) = match arch_meta {
    Some(am) => {
      let layers = am.block_count.unwrap_or(0UL).reinterpret_as_int64()
      let kv_per_tok = match (am.kv_lora_rank, am.qk_rope_head_dim) {
        (Some(lora), Some(rope)) =>
          // MLA stores compressed latent vector + decoupled RoPE key per layer in FP16.
          layers * (lora + rope).reinterpret_as_int64() * 2L
        _ => {
          let emb = am.embedding_length.unwrap_or(0UL).reinterpret_as_int64()
          let h = am.head_count.unwrap_or(0UL).reinterpret_as_int64()
          let hkv = am.head_count_kv
            .unwrap_or(h.reinterpret_as_uint64())
            .reinterpret_as_int64()
          let head_dim = if h > 0L { emb / h } else { 0L }
          // Standard GQA stores K and V per layer in FP16 (2 bytes * 2 tensors = 4).
          layers * hkv * head_dim * 4L
        }
      }
      (Some(am.arch), kv_per_tok)
    }
    None => (None, 0L)
  }
  {
    tensor_count: tensors.length(),
    total_params,
    total_bytes,
    bits_per_weight,
    by_type,
    arch,
    kv_bytes_per_token,
  }
}

///|
/// Inspect a multi-shard `PagedShardReader` without reading any weight bytes.
pub fn inspect_shards(reader : PagedShardReader) -> ModelSummary raise Refused {
  inspect_gguf(reader)
}
