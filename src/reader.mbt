// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lazy 64-bit multi-shard GGUF reader that presents `-00001-of-0000N.gguf`
/// shard clusters as a single unified `Catalog`. Shard headers are opened on
/// demand and zero weight bytes are read until a tensor or slice is requested.
pub struct PagedShardReader {
  shard_count : Int32
  opener : (Int32) -> &@slice.ByteSource raise Refused
  limits : Limits
  loaded : Array[PagedFile?]
  index : Map[String, Int32]
  all_tensors : Array[Tensor]
  mut next_to_load : Int32
}

///|
/// Create a lazy `PagedShardReader` over `shard_count` shards opened on demand
/// via `opener(idx)` (0-based shard index).
pub fn PagedShardReader::open(
  shard_count : Int32,
  opener : (Int32) -> &@slice.ByteSource raise Refused,
  limits~ : Limits = limits,
) -> PagedShardReader raise Refused {
  if shard_count <= 0 {
    raise Empty
  }
  let loaded : Array[PagedFile?] = []
  for _ in 0..<shard_count {
    loaded.push(None)
  }
  let reader : PagedShardReader = {
    shard_count,
    opener,
    limits,
    loaded,
    index: Map([]),
    all_tensors: [],
    next_to_load: 0,
  }
  // Open shard 0 header eagerly so metadata/alignment queries are immediate.
  reader.load_shard(0)
  reader
}

///|
fn PagedShardReader::load_shard(
  self : PagedShardReader,
  idx : Int32,
) -> Unit raise Refused {
  if idx < 0 || idx >= self.shard_count {
    raise Missing(name="shard \{idx}")
  }
  if self.loaded[idx] is Some(_) {
    return
  }
  let src = (self.opener)(idx)
  let pf = PagedFile::open(src, limits=self.limits)
  let m = pf.meta()
  if m.uint("split.no") is Some(no) && no != idx.to_uint64() {
    raise Offset(name="split.no", want=idx.to_uint64(), got=no)
  }
  if m.uint("split.count") is Some(cnt) && cnt != self.shard_count.to_uint64() {
    raise Offset(name="split.count", want=self.shard_count.to_uint64(), got=cnt)
  }
  for t in pf.tensors() {
    if self.index.contains(t.name()) {
      raise Duplicate(name=t.name())
    }
    self.index.set(t.name(), idx)
    self.all_tensors.push(t)
  }
  self.loaded[idx] = Some(pf)
}

///|
fn PagedShardReader::ensure_all_headers(
  self : PagedShardReader,
) -> Unit raise Refused {
  while self.next_to_load < self.shard_count {
    self.load_shard(self.next_to_load)
    self.next_to_load += 1
  }
  // Verify split.tensors.count if shard 0 declares it.
  if self.loaded[0] is Some(pf0) {
    if pf0.meta().uint("split.tensors.count") is Some(expected) {
      let actual = self.all_tensors.length().to_uint64()
      if actual != expected {
        raise Offset(name="split.tensors.count", want=expected, got=actual)
      }
    }
  }
}

///|
fn PagedShardReader::find_shard(
  self : PagedShardReader,
  name : StringView,
) -> Int32? {
  let key = name.to_owned()
  if self.index.get(key) is Some(si) {
    return Some(si)
  }
  while self.next_to_load < self.shard_count {
    let idx = self.next_to_load
    self.load_shard(idx) catch {
      _ => return None
    }
    self.next_to_load += 1
    if self.index.get(key) is Some(si) {
      return Some(si)
    }
  }
  None
}

///|
/// Return the shard index and `Tensor` descriptor for `name`, loading only as
/// many shard headers as needed to locate it.
pub fn PagedShardReader::locate(
  self : PagedShardReader,
  name : StringView,
) -> (Int32, Tensor)? {
  match self.find_shard(name) {
    Some(si) =>
      match self.loaded[si] {
        Some(pf) =>
          match pf.inner.tensor(name) {
            Some(t) => Some((si, t))
            None => None
          }
        None => None
      }
    None => None
  }
}

///|
/// Return the total number of shards in the cluster.
pub fn PagedShardReader::shard_count(self : PagedShardReader) -> Int32 {
  self.shard_count
}

///|
/// Return how many shard headers have been opened so far.
pub fn PagedShardReader::loaded_shards(self : PagedShardReader) -> Int32 {
  let mut count = 0
  for slot in self.loaded {
    if slot is Some(_) {
      count += 1
    }
  }
  count
}

///|
/// Read the full byte payload of tensor `name` from the shard owning it.
pub fn PagedShardReader::read_tensor(
  self : PagedShardReader,
  name : StringView,
) -> Bytes raise Refused {
  match self.find_shard(name) {
    Some(si) =>
      match self.loaded[si] {
        Some(pf) => pf.read_tensor(name)
        None => raise Missing(name=name.to_owned())
      }
    None => raise Missing(name=name.to_owned())
  }
}

///|
/// Read the full byte payload of tensor `name` directly into `dst` without
/// allocating an intermediate buffer.
pub fn PagedShardReader::read_tensor_into(
  self : PagedShardReader,
  name : StringView,
  dst : @slice.MutByteSlice,
) -> Unit raise Refused {
  match self.find_shard(name) {
    Some(si) =>
      match self.loaded[si] {
        Some(pf) => pf.read_tensor_into(name, dst)
        None => raise Missing(name=name.to_owned())
      }
    None => raise Missing(name=name.to_owned())
  }
}

///|
/// Read `len` bytes starting at `offset` within tensor `name`.
pub fn PagedShardReader::read_slice(
  self : PagedShardReader,
  name : StringView,
  offset~ : Int64 = 0L,
  len~ : Int64,
) -> Bytes raise Refused {
  match self.find_shard(name) {
    Some(si) =>
      match self.loaded[si] {
        Some(pf) => pf.read_slice(name, offset~, len~)
        None => raise Missing(name=name.to_owned())
      }
    None => raise Missing(name=name.to_owned())
  }
}

///|
/// Read `dst.length()` bytes starting at `offset` within tensor `name` directly
/// into `dst`.
pub fn PagedShardReader::read_slice_into(
  self : PagedShardReader,
  name : StringView,
  offset~ : Int64 = 0L,
  dst : @slice.MutByteSlice,
) -> Unit raise Refused {
  match self.find_shard(name) {
    Some(si) =>
      match self.loaded[si] {
        Some(pf) => pf.read_slice_into(name, offset~, dst)
        None => raise Missing(name=name.to_owned())
      }
    None => raise Missing(name=name.to_owned())
  }
}

///|
/// Index lookup returning the tensor descriptor for `name`, or `None`.
#alias("_[_]")
pub fn PagedShardReader::at(
  self : PagedShardReader,
  name : StringView,
) -> Tensor? {
  match self.locate(name) {
    Some((_, t)) => Some(t)
    None => None
  }
}

///|
/// Return the number of distinct tensors across all shards (loads remaining headers).
pub fn PagedShardReader::tensor_count(self : PagedShardReader) -> Int32 {
  self.ensure_all_headers() catch {
    _ => ()
  }
  self.all_tensors.length()
}

///|
/// Return all tensor descriptors across all shards (loads remaining headers).
pub fn PagedShardReader::tensors(self : PagedShardReader) -> ArrayView[Tensor] {
  self.ensure_all_headers() catch {
    _ => ()
  }
  self.all_tensors[:]
}

///|
/// Return the metadata table from shard 0.
pub fn PagedShardReader::meta(self : PagedShardReader) -> Meta {
  match self.loaded[0] {
    Some(pf) => pf.meta()
    None => Meta::new()
  }
}

///|
/// Return the data section alignment from shard 0.
pub fn PagedShardReader::alignment(self : PagedShardReader) -> UInt32 {
  match self.loaded[0] {
    Some(pf) => pf.alignment()
    None => 32U
  }
}

///|
/// Whether any shard contains tensor `name`.
pub fn PagedShardReader::contains(
  self : PagedShardReader,
  name : StringView,
) -> Bool {
  self.find_shard(name) is Some(_)
}

///|
pub impl Catalog for PagedShardReader with fn meta(self) {
  self.meta()
}

///|
pub impl Catalog for PagedShardReader with fn tensor(self, name) {
  self.at(name)
}

///|
pub impl Catalog for PagedShardReader with fn tensor_count(self) {
  self.tensor_count()
}

///|
pub impl Catalog for PagedShardReader with fn tensors(self) {
  self.tensors()
}

///|
pub impl Catalog for PagedShardReader with fn alignment(self) {
  self.alignment()
}

///|
pub impl Catalog for PagedShardReader with fn contains(self, name) {
  self.contains(name)
}
