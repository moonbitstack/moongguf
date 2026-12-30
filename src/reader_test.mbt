// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "write_sharded + PagedShardReader lazy round-trip and read_tensor_into" {
  let meta_file = @moongguf.File::new()
  let arch : @moongguf.ArchMeta = {
    arch: "llama",
    context_length: Some(4096UL),
    embedding_length: Some(64UL),
    block_count: Some(2UL),
    head_count: Some(4UL),
    head_count_kv: Some(2UL),
    rope_freq_base: Some(500000.0),
    rope_scaling_type: Some("yarn"),
    rope_scaling_factor: Some(4.0),
    rope_orig_ctx_len: Some(1024UL),
    sliding_window: Some(2048UL),
    attention_layer_norm_rms_eps: Some(0.00001),
    qk_norm: Some(true),
    expert_count: None,
    expert_used_count: None,
    kv_lora_rank: None,
    q_lora_rank: None,
    qk_rope_head_dim: None,
    qk_nope_head_dim: None,
    v_head_dim: None,
    ssm_state_size: None,
  }
  arch.to_meta(meta_file)

  let t0_bytes = Bytes::make(64, b'\x11')
  let t1_bytes = Bytes::make(64, b'\x22')
  let t2_bytes = Bytes::make(64, b'\x33')
  let tensors : Array[(@moongguf.Tensor, BytesView)] = [
    (@moongguf.Tensor::new(name="t0", kind=F32, dims=[16UL]), t0_bytes[:]),
    (@moongguf.Tensor::new(name="t1", kind=F32, dims=[16UL]), t1_bytes[:]),
    (@moongguf.Tensor::new(name="t2", kind=F32, dims=[16UL]), t2_bytes[:]),
  ]

  let buckets : Map[String, Buffer] = Map([])
  let names = @moongguf.write_sharded(
    meta=meta_file.meta(),
    tensors~,
    max_shard_bytes=96L,
    prefix="demo",
    sink=fn(fname, chunk) {
      let buf = match buckets.get(fname) {
        Some(b) => b
        None => {
          let b = Buffer()
          buckets.set(fname, b)
          b
        }
      }
      buf.write_bytesview(chunk)
    },
  )
  assert_eq(names.length(), 3)
  assert_eq(names[0].format(), "demo-00001-of-00003.gguf")
  assert_eq(names[2].format(), "demo-00003-of-00003.gguf")

  let shard_bytes = names.map(fn(n) {
    buckets.get(n.format()).unwrap().to_bytes()
  })
  let reader = @moongguf.PagedShardReader::open(shard_bytes.length(), fn(idx) {
    @slice.BytesSource::of(shard_bytes[idx][:])
  })
  // Only shard 0 opened initially.
  assert_eq(reader.loaded_shards(), 1)
  assert_eq(reader.read_tensor("t0"), t0_bytes)
  assert_eq(reader.loaded_shards(), 1)

  // Reading t2 lazily loads remaining shards and matches exact payload.
  let dst = @slice.MutByteSlice::alloc(64)
  reader.read_tensor_into("t2", dst)
  assert_eq(dst.to_bytes(), t2_bytes)
  assert_eq(reader["t1"].unwrap().kind(), @moongguf.F32)

  // ArchMeta round-trip through shard 0.
  let parsed_arch = @moongguf.ArchMeta::from_meta(reader.meta()).unwrap()
  assert_eq(parsed_arch.rope_scaling_type, Some("yarn"))
  assert_eq(parsed_arch.qk_norm, Some(true))
  assert_eq(parsed_arch.sliding_window, Some(2048UL))
}

///|
test "ShardName::parse rejects path traversal" {
  assert_eq(@moongguf.ShardName::parse("../evil-00001-of-00002.gguf"), None)
  assert_eq(@moongguf.ShardName::parse("dir/model-00001-of-00002.gguf"), None)
  assert_eq(@moongguf.ShardName::parse("a\\b-00001-of-00002.gguf"), None)
  assert_eq(
    @moongguf.ShardName::parse("ok-00001-of-00002.gguf") is Some(_),
    true,
  )
}
