// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
priv struct VirtualGgufSource {
  header : Bytes
  total : Int64
  mut bytes_read : Int64
}

///|
impl @slice.ByteSource for VirtualGgufSource with fn length(self) {
  self.total
}

///|
impl @slice.ByteSource for VirtualGgufSource with fn read_at(self, offset, dst) {
  let n = dst.length()
  self.bytes_read += n.to_int64()
  let hlen = self.header.length().to_int64()
  for i = 0; i < n; i = i + 1 {
    let pos = offset + i.to_int64()
    if pos < hlen {
      dst[i] = self.header[pos.to_int()]
    } else {
      dst[i] = ((pos - hlen) & 0xFFL).to_byte()
    }
  }
  n
}

///|
test "UF03/UF05/UF09/UF10/UF11/UF12 moongguf row_bytes, Meta accessors, PagedFile, ShardGroup, ArchMeta, StreamBuilder" {
  // UF03 row_bytes
  assert_eq(@moongguf.Q4_0.row_bytes(32), 18)
  assert_eq(@moongguf.Q4_0.row_bytes(64), 36)
  assert_eq(@moongguf.Q4_K.row_bytes(256), 144)
  // Build a GGUF v3 file with arch, vocab, and lora metadata
  let f = @moongguf.File::new()
  f.set("general.architecture", @moongguf.Value::String("llama"))
  f.set("llama.context_length", @moongguf.Value::UInt32(4096U))
  f.set("llama.embedding_length", @moongguf.Value::UInt32(2048U))
  f.set("llama.block_count", @moongguf.Value::UInt32(22U))
  f.set("llama.attention.head_count", @moongguf.Value::UInt32(32U))
  f.set("llama.attention.head_count_kv", @moongguf.Value::UInt32(4U))
  f.set("llama.rope.freq_base", @moongguf.Value::Float32(10000.0))
  f.set("tokenizer.ggml.model", @moongguf.Value::String("llama"))
  f.set(
    "tokenizer.ggml.tokens",
    @moongguf.Value::Array(@moongguf.ValueType::String, [
      @moongguf.Value::String("<s>"),
      @moongguf.Value::String("hi"),
    ]),
  )
  f.set("tokenizer.ggml.bos_token_id", @moongguf.Value::UInt32(1U))
  f.set("adapter.type", @moongguf.Value::String("lora"))
  f.set("adapter.lora.alpha", @moongguf.Value::Float32(16.0))
  let payload_a = Bytes::makei(16, fn(i) { i.to_byte() })
  let payload_b = Bytes::makei(32, fn(i) { (100 + i).to_byte() })
  f.add(
    @moongguf.Tensor::new(name="w_a", kind=@moongguf.F32, dims=[4UL]),
    payload_a[:],
  )
  f.add(
    @moongguf.Tensor::new(name="w_b", kind=@moongguf.F32, dims=[8UL]),
    payload_b[:],
  )
  let full_bytes = f.encode()
  // UF05 Meta indexing & typed accessors
  let meta = f.meta()
  assert_eq(meta.get_str("general.architecture"), Some("llama"))
  assert_eq(meta.get_u32("llama.context_length"), Some(4096U))
  assert_eq(meta.get_u64("llama.block_count"), Some(22UL))
  assert_true(meta["general.architecture"] is Some(_))
  assert_true(meta.get_arr("tokenizer.ggml.tokens") is Some(_))
  // UF11 ArchMeta / VocabMeta / LoraMeta
  let arch = @moongguf.ArchMeta::from_meta(meta).unwrap()
  assert_eq(arch.arch, "llama")
  assert_eq(arch.head_count_kv, Some(4UL))
  let vocab = @moongguf.VocabMeta::from_meta(meta)
  assert_eq(vocab.tokens, ["<s>", "hi"])
  let lora = @moongguf.LoraMeta::from_meta(meta)
  assert_eq(lora.adapter_type, Some("lora"))
  // UF12 StreamBuilder produces byte-identical output to File::encode
  let sf = @moongguf.File::new()
  sf.set("general.architecture", @moongguf.Value::String("llama"))
  sf.set("llama.context_length", @moongguf.Value::UInt32(4096U))
  sf.set("llama.embedding_length", @moongguf.Value::UInt32(2048U))
  sf.set("llama.block_count", @moongguf.Value::UInt32(22U))
  sf.set("llama.attention.head_count", @moongguf.Value::UInt32(32U))
  sf.set("llama.attention.head_count_kv", @moongguf.Value::UInt32(4U))
  sf.set("llama.rope.freq_base", @moongguf.Value::Float32(10000.0))
  sf.set("tokenizer.ggml.model", @moongguf.Value::String("llama"))
  sf.set(
    "tokenizer.ggml.tokens",
    @moongguf.Value::Array(@moongguf.ValueType::String, [
      @moongguf.Value::String("<s>"),
      @moongguf.Value::String("hi"),
    ]),
  )
  sf.set("tokenizer.ggml.bos_token_id", @moongguf.Value::UInt32(1U))
  sf.set("adapter.type", @moongguf.Value::String("lora"))
  sf.set("adapter.lora.alpha", @moongguf.Value::Float32(16.0))
  sf.add_index(
    @moongguf.Tensor::new(name="w_a", kind=@moongguf.F32, dims=[4UL]),
  )
  sf.add_index(
    @moongguf.Tensor::new(name="w_b", kind=@moongguf.F32, dims=[8UL]),
  )
  let out_buf = Buffer()
  let sb = @moongguf.StreamBuilder::new(sf, fn(chunk) {
    out_buf.write_bytesview(chunk)
  })
  sb.write_header()
  sb.write_tensor(payload_a[:])
  sb.write_tensor(payload_b[:])
  assert_eq(out_buf.to_bytes(), full_bytes)
  // UF09 PagedFile over full bytes and virtual 16 GiB source (< 1 MiB read)
  let psrc = @slice.BytesSource::of(full_bytes[:])
  let pf = @moongguf.PagedFile::open(psrc)
  assert_eq(pf.read_tensor("w_b"), payload_b)
  assert_eq(pf.read_slice("w_b", offset=4L, len=4L), payload_b[4:8].to_owned())
  let big_hdr_file = @moongguf.File::new()
  big_hdr_file.add_index(
    @moongguf.Tensor::new(name="huge", kind=@moongguf.F32, dims=[
      4_294_967_296UL,
    ]),
  )
  let hdr_raw = big_hdr_file.encode_index()
  let vsrc : VirtualGgufSource = {
    header: hdr_raw,
    total: hdr_raw.length().to_int64() + 17_179_869_184L,
    bytes_read: 0L,
  }
  let vpf = @moongguf.PagedFile::open(vsrc, max_index_bytes=4096)
  let sub = vpf.read_slice("huge", offset=8L, len=8L)
  assert_eq(sub.length(), 8)
  assert_true(vsrc.bytes_read < 1048576L)
  // UF10 ShardName & ShardGroup
  let sn = @moongguf.ShardName::parse("model-00002-of-00003.gguf").unwrap()
  assert_eq(sn.stem, "model")
  assert_eq(sn.index, 2)
  assert_eq(sn.total, 3)
  assert_eq(sn.format(), "model-00002-of-00003.gguf")
  let s1 = @moongguf.File::new()
  s1.add(
    @moongguf.Tensor::new(name="a", kind=@moongguf.F32, dims=[4UL]),
    payload_a[:],
  )
  let s2 = @moongguf.File::new()
  s2.add(
    @moongguf.Tensor::new(name="b", kind=@moongguf.F32, dims=[8UL]),
    payload_b[:],
  )
  let sg = @moongguf.ShardGroup::new([
    @moongguf.File::parse(s1.encode()[:]),
    @moongguf.File::parse(s2.encode()[:]),
  ])
  assert_eq(sg.tensor_count(), 2)
  assert_eq(sg.locate("b").unwrap().0, 1)
  assert_eq(sg.data("b").unwrap().to_owned(), payload_b)
}
