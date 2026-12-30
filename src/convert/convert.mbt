// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open tensor-name mapping contract between HuggingFace Safetensors names and
/// GGUF `blk.{i}.*` names. External architectures can implement this trait to
/// reuse `sft_to_gguf_stream` / `gguf_to_sft_stream` without modifying core code.
pub(open) trait NameMapper {
  fn to_gguf(Self, String) -> String
  fn to_sft(Self, String) -> String
}

///|
/// Built-in tensor name mapper covering Llama, Qwen, Mistral, DeepSeek, Gemma,
/// and Mamba HuggingFace <-> GGUF conventions.
pub struct DefaultMapper {}

///|
pub fn DefaultMapper::new() -> DefaultMapper {
  DefaultMapper::{ }
}

///|
fn replace_suffix_pairs(
  name : String,
  pairs : Array[(String, String)],
) -> String {
  for p in pairs {
    if name.has_suffix(p.0) {
      let head = name[:name.length() - p.0.length()].to_owned()
      return "\{head}\{p.1}"
    }
  }
  name
}

///|
fn hf_layer_pairs() -> Array[(String, String)] {
  [
    (".self_attn.q_proj.weight", ".attn_q.weight"),
    (".self_attn.k_proj.weight", ".attn_k.weight"),
    (".self_attn.v_proj.weight", ".attn_v.weight"),
    (".self_attn.o_proj.weight", ".attn_output.weight"),
    (".self_attn.q_norm.weight", ".attn_q_norm.weight"),
    (".self_attn.k_norm.weight", ".attn_k_norm.weight"),
    (".mlp.gate_proj.weight", ".ffn_gate.weight"),
    (".mlp.up_proj.weight", ".ffn_up.weight"),
    (".mlp.down_proj.weight", ".ffn_down.weight"),
    (".input_layernorm.weight", ".attn_norm.weight"),
    (".post_attention_layernorm.weight", ".ffn_norm.weight"),
    (".self_attn.q_a_proj.weight", ".attn_q_a.weight"),
    (".self_attn.q_b_proj.weight", ".attn_q_b.weight"),
    (".self_attn.kv_a_proj_with_mqa.weight", ".attn_kv_a_mqa.weight"),
    (".self_attn.kv_b_proj.weight", ".attn_kv_b.weight"),
    (".mixer.in_proj.weight", ".ssm_in.weight"),
    (".mixer.out_proj.weight", ".ssm_out.weight"),
  ]
}

///|
fn gguf_layer_pairs() -> Array[(String, String)] {
  let out : Array[(String, String)] = []
  for p in hf_layer_pairs() {
    out.push((p.1, p.0))
  }
  out
}

///|
pub impl NameMapper for DefaultMapper with fn to_gguf(_self, name) {
  match name {
    "model.embed_tokens.weight" => "token_embd.weight"
    "model.norm.weight" => "output_norm.weight"
    "lm_head.weight" => "output.weight"
    _ =>
      if name.has_prefix("model.layers.") {
        let rest = name[13:].to_owned()
        "blk.\{replace_suffix_pairs(rest, hf_layer_pairs())}"
      } else {
        name
      }
  }
}

///|
pub impl NameMapper for DefaultMapper with fn to_sft(_self, name) {
  match name {
    "token_embd.weight" => "model.embed_tokens.weight"
    "output_norm.weight" => "model.norm.weight"
    "output.weight" => "lm_head.weight"
    _ =>
      if name.has_prefix("blk.") {
        let rest = name[4:].to_owned()
        "model.layers.\{replace_suffix_pairs(rest, gguf_layer_pairs())}"
      } else {
        name
      }
  }
}

///|
pub extend DefaultMapper with NameMapper::{to_gguf, to_sft}

///|
/// Convert a `@moonsft.DType` to the corresponding `@moongguf.GgmlType`, if exact.
pub fn sft_to_ggml_dtype(dt : @moonsft.DType) -> @moongguf.GgmlType? {
  match dt {
    F32 => Some(F32)
    F16 => Some(F16)
    Bf16 => Some(BF16)
    F64 => Some(F64)
    I8 => Some(I8)
    I16 => Some(I16)
    I32 => Some(I32)
    I64 => Some(I64)
    F8E4M3 => Some(F8_E4M3)
    F8E5M2 => Some(F8_E5M2)
    E8M0 => Some(UE8M0)
    _ => None
  }
}

///|
/// Convert a `@moongguf.GgmlType` to the corresponding `@moonsft.DType`, if exact.
pub fn ggml_to_sft_dtype(kind : @moongguf.GgmlType) -> @moonsft.DType? {
  match kind {
    F32 => Some(F32)
    F16 => Some(F16)
    BF16 => Some(Bf16)
    F64 => Some(F64)
    I8 => Some(I8)
    I16 => Some(I16)
    I32 => Some(I32)
    I64 => Some(I64)
    F8_E4M3 => Some(F8E4M3)
    F8_E5M2 => Some(F8E5M2)
    UE8M0 => Some(E8M0)
    _ => None
  }
}

///|
fn reverse_dims_to_u64(shape : ArrayView[Int32]) -> Array[UInt64] {
  let out : Array[UInt64] = []
  let mut i = shape.length() - 1
  while i >= 0 {
    out.push(shape[i].to_uint64())
    i -= 1
  }
  out
}

///|
fn reverse_dims_to_i32(dims : ArrayView[UInt64]) -> Array[Int32] {
  let out : Array[Int32] = []
  let mut i = dims.length() - 1
  while i >= 0 {
    out.push(dims[i].reinterpret_as_int64().to_int())
    i -= 1
  }
  out
}

///|
/// Stream a Safetensors `ShardReader` into a GGUF v3 byte stream one tensor at
/// a time without buffering the entire model in memory.
pub fn sft_to_gguf_stream(
  reader : @moonsft.ShardReader,
  meta~ : Map[String, String] = Map([]),
  mapper~ : &NameMapper = DefaultMapper::new(),
  alignment~ : UInt32 = 32U,
  sink~ : (BytesView) -> Unit raise @moongguf.Refused,
) -> Unit raise @moongguf.Refused {
  let file = @moongguf.File::new(alignment~)
  for k, v in meta {
    file.set(k, String(v))
  }
  let names = reader.tensor_names()
  let mapped : Array[(String, String)] = []
  for name in names {
    let tm = match (reader.at(name) catch { _ => None }) {
      Some(m) => m
      None => raise @moongguf.Missing(name~)
    }
    let kind = match sft_to_ggml_dtype(tm.dtype) {
      Some(k) => k
      None => raise @moongguf.Unencoded(got=0U)
    }
    let gguf_name = mapper.to_gguf(name)
    let dims = reverse_dims_to_u64(tm.shape[:])
    file.add_index(@moongguf.Tensor::new(name=gguf_name, kind~, dims~))
    mapped.push((name, gguf_name))
  }
  let builder = @moongguf.StreamBuilder::new(file, sink)
  builder.write_header()
  for pair in mapped {
    let payload = reader.read_tensor(pair.0) catch {
      _ => raise @moongguf.Absent(name=pair.0)
    }
    builder.write_tensor(payload[:])
  }
}

///|
/// Stream any GGUF `@moongguf.Catalog` into a Safetensors byte stream using
/// `read_bytes` to pull one tensor payload at a time.
pub fn gguf_to_sft_stream(
  catalog : &@moongguf.Catalog,
  read_bytes : (StringView) -> Bytes raise @moongguf.Refused,
  mapper~ : &NameMapper = DefaultMapper::new(),
  sink~ : (BytesView) -> Unit raise @moongguf.Refused,
) -> Unit raise @moongguf.Refused {
  let tensors : Array[(String, @moonsft.TensorView)] = []
  let kept : Array[Bytes] = []
  for t in catalog.tensors() {
    let dtype = match ggml_to_sft_dtype(t.kind()) {
      Some(dt) => dt
      None => raise @moongguf.Unencoded(got=t.kind().code())
    }
    let payload = read_bytes(t.name())
    kept.push(payload)
    let shape = reverse_dims_to_i32(t.dims())
    let sft_name = mapper.to_sft(t.name())
    tensors.push((sft_name, { dtype, shape, data: payload[:], }))
  }
  let _ = kept
  let metadata : Map[String, String] = Map([])
  for entry in catalog.meta().entries() {
    if entry.value.as_text() is Some(s) {
      metadata.set(entry.key, s)
    }
  }
  @moonsft.write_stream(tensors, metadata~, sink=chunk => {
    sink(chunk) catch {
      e => raise @moonsft.Refused(e.to_string())
    }
  }) catch {
    e => raise @moongguf.Malformed(at=Show::to_string(e).length().to_int64())
  }
}
