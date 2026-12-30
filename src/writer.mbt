// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Split `tensors` into multiple GGUF v3 shard byte streams capped by
/// `max_shard_bytes` (each shard always holds at least one tensor),
/// automatically injecting `split.no`, `split.count`, and `split.tensors.count`
/// metadata into every emitted shard.
pub fn write_sharded(
  meta~ : Meta,
  tensors~ : Array[(Tensor, BytesView)],
  max_shard_bytes~ : Int64,
  prefix~ : String,
  alignment~ : UInt32 = 32U,
  sink~ : (String, BytesView) -> Unit raise Refused,
) -> Array[ShardName] raise Refused {
  if max_shard_bytes <= 0L {
    raise Exceeded(kind="max_shard_bytes", limit=0, got=0)
  }
  if prefix.is_empty() || has_path_traversal(prefix) {
    raise Empty
  }
  let groups : Array[Array[(Tensor, BytesView)]] = []
  let mut cur : Array[(Tensor, BytesView)] = []
  let mut cur_bytes = 0L
  for item in tensors {
    let (t, data) = item
    let want = t.byte_length()
    if data.length().to_int64() < want {
      raise Short(name=t.name(), want~, got=data.length().to_int64())
    }
    let padded = pad_to(want, alignment)
    if !cur.is_empty() && cur_bytes + padded > max_shard_bytes {
      groups.push(cur)
      cur = []
      cur_bytes = 0L
    }
    cur.push(item)
    cur_bytes = cur_bytes + padded
  }
  if !cur.is_empty() {
    groups.push(cur)
  }
  if groups.is_empty() {
    groups.push([])
  }
  let total_shards = groups.length()
  let total_tensors = tensors.length()
  let names : Array[ShardName] = []
  for si = 0; si < total_shards; si = si + 1 {
    let shard_name : ShardName = {
      stem: prefix,
      index: si + 1,
      total: total_shards,
    }
    let fname = shard_name.format()
    let file = File::new(alignment~)
    if si == 0 {
      for entry in meta.entries() {
        if entry.key == "split.no" ||
          entry.key == "split.count" ||
          entry.key == "split.tensors.count" {
          continue
        }
        file.set(entry.key, entry.value)
      }
    }
    file.set("split.no", UInt16(si.reinterpret_as_uint()))
    file.set("split.count", UInt16(total_shards.reinterpret_as_uint()))
    file.set("split.tensors.count", Int32(total_tensors))
    for item in groups[si] {
      file.add_index(item.0)
    }
    let builder = StreamBuilder::new(file, chunk => sink(fname, chunk))
    builder.write_header()
    for item in groups[si] {
      builder.write_tensor(item.1)
    }
    names.push(shard_name)
  }
  names
}
