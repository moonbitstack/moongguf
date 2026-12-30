// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Typed view over common GGUF architecture hyperparameters keyed by `general.architecture`.
#derive(Eq, Debug)
pub(all) struct ArchMeta {
  arch : String
  context_length : UInt64?
  embedding_length : UInt64?
  block_count : UInt64?
  head_count : UInt64?
  head_count_kv : UInt64?
  rope_freq_base : Double?
  rope_scaling_type : String?
  rope_scaling_factor : Double?
  rope_orig_ctx_len : UInt64?
  sliding_window : UInt64?
  attention_layer_norm_rms_eps : Double?
  qk_norm : Bool?
  expert_count : UInt64?
  expert_used_count : UInt64?
  kv_lora_rank : UInt64?
  q_lora_rank : UInt64?
  qk_rope_head_dim : UInt64?
  qk_nope_head_dim : UInt64?
  v_head_dim : UInt64?
  ssm_state_size : UInt64?
}

///|
/// Extract standard architecture metadata from `meta` without hand-typing magic key strings.
pub fn ArchMeta::from_meta(meta : Meta) -> ArchMeta? {
  let arch = match meta.text("general.architecture") {
    Some(a) => a
    None => return None
  }
  Some({
    arch,
    context_length: meta.uint("\{arch}.context_length"),
    embedding_length: meta.uint("\{arch}.embedding_length"),
    block_count: meta.uint("\{arch}.block_count"),
    head_count: meta.uint("\{arch}.attention.head_count"),
    head_count_kv: meta.uint("\{arch}.attention.head_count_kv"),
    rope_freq_base: meta.float("\{arch}.rope.freq_base"),
    rope_scaling_type: meta.text("\{arch}.rope.scaling.type"),
    rope_scaling_factor: meta.float("\{arch}.rope.scaling.factor"),
    rope_orig_ctx_len: meta.uint("\{arch}.rope.scaling.original_context_length"),
    sliding_window: meta.uint("\{arch}.attention.sliding_window"),
    attention_layer_norm_rms_eps: meta.float(
      "\{arch}.attention.layer_norm_rms_epsilon",
    ),
    qk_norm: meta.flag("\{arch}.attention.qk_norm"),
    expert_count: meta.uint("\{arch}.expert_count"),
    expert_used_count: meta.uint("\{arch}.expert_used_count"),
    kv_lora_rank: meta.uint("\{arch}.attention.kv_lora_rank"),
    q_lora_rank: meta.uint("\{arch}.attention.q_lora_rank"),
    qk_rope_head_dim: meta.uint("\{arch}.attention.key_length_mla"),
    qk_nope_head_dim: meta.uint("\{arch}.attention.qk_nope_head_dim"),
    v_head_dim: meta.uint("\{arch}.attention.value_length_mla"),
    ssm_state_size: meta.uint("\{arch}.ssm.state_size"),
  })
}

///|
/// Write all populated architecture hyperparameters into `file`.
pub fn ArchMeta::to_meta(self : ArchMeta, file : File) -> Unit raise Refused {
  let a = self.arch
  file.set("general.architecture", String(a))
  if self.context_length is Some(v) {
    file.set("\{a}.context_length", UInt64(v))
  }
  if self.embedding_length is Some(v) {
    file.set("\{a}.embedding_length", UInt64(v))
  }
  if self.block_count is Some(v) {
    file.set("\{a}.block_count", UInt64(v))
  }
  if self.head_count is Some(v) {
    file.set("\{a}.attention.head_count", UInt64(v))
  }
  if self.head_count_kv is Some(v) {
    file.set("\{a}.attention.head_count_kv", UInt64(v))
  }
  if self.rope_freq_base is Some(v) {
    file.set("\{a}.rope.freq_base", Float64(v))
  }
  if self.rope_scaling_type is Some(v) {
    file.set("\{a}.rope.scaling.type", String(v))
  }
  if self.rope_scaling_factor is Some(v) {
    file.set("\{a}.rope.scaling.factor", Float64(v))
  }
  if self.rope_orig_ctx_len is Some(v) {
    file.set("\{a}.rope.scaling.original_context_length", UInt64(v))
  }
  if self.sliding_window is Some(v) {
    file.set("\{a}.attention.sliding_window", UInt64(v))
  }
  if self.attention_layer_norm_rms_eps is Some(v) {
    file.set("\{a}.attention.layer_norm_rms_epsilon", Float64(v))
  }
  if self.qk_norm is Some(v) {
    file.set("\{a}.attention.qk_norm", Bool(v))
  }
  if self.expert_count is Some(v) {
    file.set("\{a}.expert_count", UInt64(v))
  }
  if self.expert_used_count is Some(v) {
    file.set("\{a}.expert_used_count", UInt64(v))
  }
  if self.kv_lora_rank is Some(v) {
    file.set("\{a}.attention.kv_lora_rank", UInt64(v))
  }
  if self.q_lora_rank is Some(v) {
    file.set("\{a}.attention.q_lora_rank", UInt64(v))
  }
  if self.qk_rope_head_dim is Some(v) {
    file.set("\{a}.attention.key_length_mla", UInt64(v))
  }
  if self.qk_nope_head_dim is Some(v) {
    file.set("\{a}.attention.qk_nope_head_dim", UInt64(v))
  }
  if self.v_head_dim is Some(v) {
    file.set("\{a}.attention.value_length_mla", UInt64(v))
  }
  if self.ssm_state_size is Some(v) {
    file.set("\{a}.ssm.state_size", UInt64(v))
  }
}

///|
/// Typed view over GGUF tokenizer metadata (`tokenizer.ggml.*`).
#derive(Eq, Debug)
pub(all) struct VocabMeta {
  model : String?
  pre : String?
  tokens : Array[String]
  scores : Array[Double]
  token_types : Array[Int32]
  merges : Array[String]
  bos_token_id : UInt64?
  eos_token_id : UInt64?
  chat_template : String?
}

///|
/// Extract tokenizer metadata from `meta`.
pub fn VocabMeta::from_meta(meta : Meta) -> VocabMeta {
  let tokens : Array[String] = []
  if meta.items("tokenizer.ggml.tokens") is Some(arr) {
    for item in arr {
      if item.as_text() is Some(s) {
        tokens.push(s)
      }
    }
  }
  let scores : Array[Double] = []
  if meta.items("tokenizer.ggml.scores") is Some(arr) {
    for item in arr {
      if item.as_float() is Some(v) {
        scores.push(v)
      }
    }
  }
  let token_types : Array[Int32] = []
  if meta.items("tokenizer.ggml.token_type") is Some(arr) {
    for item in arr {
      if item.as_int() is Some(v) {
        token_types.push(v.to_int())
      }
    }
  }
  let merges : Array[String] = []
  if meta.items("tokenizer.ggml.merges") is Some(arr) {
    for item in arr {
      if item.as_text() is Some(s) {
        merges.push(s)
      }
    }
  }
  {
    model: meta.text("tokenizer.ggml.model"),
    pre: meta.text("tokenizer.ggml.pre"),
    tokens,
    scores,
    token_types,
    merges,
    bos_token_id: meta.uint("tokenizer.ggml.bos_token_id"),
    eos_token_id: meta.uint("tokenizer.ggml.eos_token_id"),
    chat_template: meta.text("tokenizer.chat_template"),
  }
}

///|
/// Write tokenizer metadata fields into `file`.
pub fn VocabMeta::to_meta(self : VocabMeta, file : File) -> Unit raise Refused {
  if self.model is Some(v) {
    file.set("tokenizer.ggml.model", String(v))
  }
  if self.pre is Some(v) {
    file.set("tokenizer.ggml.pre", String(v))
  }
  if !self.tokens.is_empty() {
    file.set(
      "tokenizer.ggml.tokens",
      Array(String, self.tokens.map(fn(s) { String(s) })),
    )
  }
  if !self.scores.is_empty() {
    file.set(
      "tokenizer.ggml.scores",
      Array(Float32, self.scores.map(fn(v) { Float32(Float::from_double(v)) })),
    )
  }
  if !self.token_types.is_empty() {
    file.set(
      "tokenizer.ggml.token_type",
      Array(Int32, self.token_types.map(fn(v) { Int32(v) })),
    )
  }
  if !self.merges.is_empty() {
    file.set(
      "tokenizer.ggml.merges",
      Array(String, self.merges.map(fn(s) { String(s) })),
    )
  }
  if self.bos_token_id is Some(v) {
    file.set("tokenizer.ggml.bos_token_id", UInt64(v))
  }
  if self.eos_token_id is Some(v) {
    file.set("tokenizer.ggml.eos_token_id", UInt64(v))
  }
  if self.chat_template is Some(v) {
    file.set("tokenizer.chat_template", String(v))
  }
}

///|
/// Typed view over LoRA adapter metadata (`adapter.*`).
#derive(Eq, Debug)
pub(all) struct LoraMeta {
  adapter_type : String?
  lora_alpha : Double?
  base_model : String?
}

///|
/// Extract LoRA adapter metadata from `meta`.
pub fn LoraMeta::from_meta(meta : Meta) -> LoraMeta {
  {
    adapter_type: meta.text("adapter.type"),
    lora_alpha: meta.float("adapter.lora.alpha"),
    base_model: meta.text("general.base_model.0.name"),
  }
}

///|
/// Write LoRA adapter metadata fields into `file`.
pub fn LoraMeta::to_meta(self : LoraMeta, file : File) -> Unit raise Refused {
  if self.adapter_type is Some(v) {
    file.set("adapter.type", String(v))
  }
  if self.lora_alpha is Some(v) {
    file.set("adapter.lora.alpha", Float64(v))
  }
  if self.base_model is Some(v) {
    file.set("general.base_model.0.name", String(v))
  }
}
