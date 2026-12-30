// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "inspect_gguf computes params, bytes, bpw, and KV cache without reading weights" {
  let file = @moongguf.File::new()
  let arch : @moongguf.ArchMeta = {
    arch: "deepseek2",
    context_length: Some(8192UL),
    embedding_length: Some(512UL),
    block_count: Some(4UL),
    head_count: Some(8UL),
    head_count_kv: Some(4UL),
    rope_freq_base: Some(10000.0),
    rope_scaling_type: None,
    rope_scaling_factor: None,
    rope_orig_ctx_len: None,
    sliding_window: None,
    attention_layer_norm_rms_eps: None,
    qk_norm: None,
    expert_count: Some(8UL),
    expert_used_count: Some(2UL),
    kv_lora_rank: Some(64UL),
    q_lora_rank: Some(32UL),
    qk_rope_head_dim: Some(16UL),
    qk_nope_head_dim: Some(48UL),
    v_head_dim: Some(64UL),
    ssm_state_size: None,
  }
  arch.to_meta(file)
  // Index-only tensor: zero payload bytes attached!
  file.add_index(@moongguf.Tensor::new(name="w", kind=F16, dims=[256UL, 4UL]))
  let summary = @moongguf.inspect_gguf(file)
  assert_eq(summary.tensor_count, 1)
  assert_eq(summary.total_params, 1024L)
  assert_eq(summary.total_bytes, 2048L)
  assert_eq(summary.bits_per_weight, 16.0)
  assert_eq(summary.by_type.get("F16"), Some(2048L))
  assert_eq(summary.arch, Some("deepseek2"))
  // MLA KV per token = 4 layers * (64 + 16) * 2 bytes = 640 bytes/token.
  assert_eq(summary.kv_bytes_per_token, 640L)
  assert_eq(summary.estimate_kv_bytes(1024L), 655_360L)
}
