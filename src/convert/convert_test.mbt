// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "DefaultMapper maps HF <-> GGUF names losslessly" {
  let m = @convert.DefaultMapper::new()
  let pairs = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
    ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"),
    ("model.layers.3.mlp.down_proj.weight", "blk.3.ffn_down.weight"),
    ("model.layers.1.mixer.in_proj.weight", "blk.1.ssm_in.weight"),
  ]
  for p in pairs {
    assert_eq(m.to_gguf(p.0), p.1)
    assert_eq(m.to_sft(p.1), p.0)
  }
}

///|
test "sft_to_gguf_stream -> gguf_to_sft_stream round-trips bytes identically" {
  let payload = Bytes::from_array([
    0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00,
    0x00, 0x80, 0x40,
  ])
  let sft_bytes = @moonsft.serialize(
    [
      (
        "model.layers.0.self_attn.q_proj.weight",
        { dtype: F32, shape: [2, 2], data: payload[:], },
      ),
    ],
    metadata=Map([("format", "pt")]),
  )
  let sr = @moonsft.ShardReader::single(@slice.BytesSource::of(sft_bytes[:]))
  let gguf_buf = Buffer()
  @convert.sft_to_gguf_stream(sr, sink=chunk => gguf_buf.write_bytesview(chunk))
  let gguf_bytes = gguf_buf.to_bytes()
  let parsed = @moongguf.File::parse(gguf_bytes[:])
  assert_eq(parsed.contains("blk.0.attn_q.weight"), true)
  assert_eq(parsed.data("blk.0.attn_q.weight").unwrap(), payload[:])

  let sft_out = Buffer()
  @convert.gguf_to_sft_stream(
    parsed,
    name => {
      match parsed.data(name) {
        Some(v) => Bytes::from_array(v.to_array())
        None => raise @moongguf.Absent(name=name.to_owned())
      }
    },
    sink=chunk => sft_out.write_bytesview(chunk),
  )
  let back = @moonsft.SafeTensors::deserialize(sft_out.to_bytes()[:])
  let tv = back["model.layers.0.self_attn.q_proj.weight"].unwrap()
  assert_eq(tv.shape, [2, 2])
  assert_eq(tv.data, payload[:])
}
