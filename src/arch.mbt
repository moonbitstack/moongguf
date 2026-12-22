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
  expert_count : UInt64?
  expert_used_count : UInt64?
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
    expert_count: meta.uint("\{arch}.expert_count"),
    expert_used_count: meta.uint("\{arch}.expert_used_count"),
    ssm_state_size: meta.uint("\{arch}.ssm.state_size"),
  })
}

///|
/// Typed view over GGUF tokenizer metadata (`tokenizer.ggml.*`).
#derive(Eq, Debug)
pub(all) struct VocabMeta {
  model : String?
  tokens : Array[String]
  bos_token_id : UInt64?
  eos_token_id : UInt64?
  chat_template : String?
}

///|
/// Extract tokenizer metadata from `meta`.
pub fn VocabMeta::from_meta(meta : Meta) -> VocabMeta {
  let tokens : Array[String] = match meta.items("tokenizer.ggml.tokens") {
    Some(arr) => {
      let out : Array[String] = []
      for item in arr {
        match item.as_text() {
          Some(s) => out.push(s)
          None => ()
        }
      }
      out
    }
    None => []
  }
  {
    model: meta.text("tokenizer.ggml.model"),
    tokens,
    bos_token_id: meta.uint("tokenizer.ggml.bos_token_id"),
    eos_token_id: meta.uint("tokenizer.ggml.eos_token_id"),
    chat_template: meta.text("tokenizer.chat_template"),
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
