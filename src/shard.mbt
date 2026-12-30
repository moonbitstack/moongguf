// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Parsed multi-part GGUF shard naming descriptor `<stem>-NNNNN-of-NNNNN.gguf`.
#derive(Eq, Debug)
pub(all) struct ShardName {
  stem : String
  index : Int32
  total : Int32
}

///|
fn parse_digits_u32(s : String) -> Int32? {
  if s.is_empty() {
    return None
  }
  let mut acc = 0
  for ch in s {
    let code = ch.to_int()
    if code < 48 || code > 57 {
      return None
    }
    acc = acc * 10 + (code - 48)
  }
  Some(acc)
}

///|
fn pad5(n : Int32) -> String {
  let s = n.to_string()
  let need = 5 - s.length()
  if need <= 0 {
    return s
  }
  let sb = StringBuilder()
  for i = 0; i < need; i = i + 1 {
    ignore(i)
    sb.write_char('0')
  }
  sb.write_string(s)
  sb.to_string()
}

///|
fn has_path_traversal(s : String) -> Bool {
  s.contains("..") ||
  s.contains("/") ||
  s.contains("\\") ||
  s.contains("\u0000")
}

///|
/// Format a canonical multi-part GGUF shard filename (`<stem>-00001-of-0000N.gguf`).
pub fn ShardName::format(self : ShardName) -> String {
  "\{self.stem}-\{pad5(self.index)}-of-\{pad5(self.total)}.gguf"
}

///|
/// Parse a canonical multi-part GGUF shard filename, returning `None` if it does
/// not match or contains path-traversal sequences (`..`, `/`, `\`).
pub fn ShardName::parse(filename : StringView) -> ShardName? {
  let s = filename.to_owned()
  if has_path_traversal(s) || !s.has_suffix(".gguf") {
    return None
  }
  let body = s[:s.length() - 5].to_owned()
  let of_idx = match body.rev_find("-of-") {
    Some(i) => i
    None => return None
  }
  let total_s = body[of_idx + 4:].to_owned()
  let left = body[:of_idx].to_owned()
  let dash = match left.rev_find("-") {
    Some(i) => i
    None => return None
  }
  let idx_s = left[dash + 1:].to_owned()
  let stem = left[:dash].to_owned()
  if stem.is_empty() {
    return None
  }
  match (parse_digits_u32(idx_s), parse_digits_u32(total_s)) {
    (Some(index), Some(total)) =>
      if index >= 1 && total >= index {
        Some({ stem, index, total, })
      } else {
        None
      }
    _ => None
  }
}

///|
/// Validate official GGUF split metadata consistency (`split.no`, `split.count`,
/// `split.tensors.count`) across `shards` whenever any split key is present.
pub fn validate_split_meta(shards : Array[File]) -> Unit raise Refused {
  if shards.is_empty() {
    return
  }
  let mut any_split = false
  let mut total_tensors = 0L
  for f in shards {
    total_tensors = total_tensors + f.tensor_count().to_int64()
    if f.meta().contains("split.no") ||
      f.meta().contains("split.count") ||
      f.meta().contains("split.tensors.count") {
      any_split = true
    }
  }
  if !any_split {
    return
  }
  let expected_count = shards.length().to_uint64()
  for si = 0; si < shards.length(); si = si + 1 {
    let m = shards[si].meta()
    match m.uint("split.no") {
      Some(no) =>
        if no != si.to_uint64() {
          raise Offset(name="split.no", want=si.to_uint64(), got=no)
        }
      None => raise Missing(name="split.no")
    }
    match m.uint("split.count") {
      Some(cnt) =>
        if cnt != expected_count {
          raise Offset(name="split.count", want=expected_count, got=cnt)
        }
      None => raise Missing(name="split.count")
    }
    match m.uint("split.tensors.count") {
      Some(tc) =>
        if tc != total_tensors.reinterpret_as_uint64() {
          raise Offset(
            name="split.tensors.count",
            want=total_tensors.reinterpret_as_uint64(),
            got=tc,
          )
        }
      None => ()
    }
  }
}

///|
/// Aggregated view across multiple GGUF shard `File` headers exposing unified tensor lookup.
pub struct ShardGroup {
  shards : Array[File]
  index : Map[String, Int32]
  all_tensors : Array[Tensor]
}

///|
/// Construct a `ShardGroup` across `shards`, refusing duplicate tensor names
/// and verifying `split.*` metadata consistency when present.
pub fn ShardGroup::new(shards : Array[File]) -> ShardGroup raise Refused {
  validate_split_meta(shards)
  let index : Map[String, Int32] = Map([])
  let all_tensors : Array[Tensor] = []
  for si = 0; si < shards.length(); si = si + 1 {
    for t in shards[si].tensors() {
      if index.contains(t.name()) {
        raise Duplicate(name=t.name())
      }
      index.set(t.name(), si)
      all_tensors.push(t)
    }
  }
  { shards, index, all_tensors, }
}

///|
/// Return the shard index and `Tensor` descriptor for `name`, or `None` when absent.
pub fn ShardGroup::locate(
  self : ShardGroup,
  name : StringView,
) -> (Int32, Tensor)? {
  match self.index.get(name.to_owned()) {
    Some(si) =>
      match self.shards[si].tensor(name) {
        Some(t) => Some((si, t))
        None => None
      }
    None => None
  }
}

///|
/// Return the raw tensor bytes for `name` from whichever shard stores it.
pub fn ShardGroup::data(self : ShardGroup, name : StringView) -> BytesView? {
  match self.index.get(name.to_owned()) {
    Some(si) => self.shards[si].data(name)
    None => None
  }
}

///|
/// Return the total number of distinct tensors indexed across all shards.
pub fn ShardGroup::tensor_count(self : ShardGroup) -> Int32 {
  self.index.length()
}

///|
/// Return whether any shard contains `name`.
pub fn ShardGroup::contains(self : ShardGroup, name : StringView) -> Bool {
  self.index.contains(name.to_owned())
}

///|
/// Return the tensor descriptor for `name`, or `None`.
pub fn ShardGroup::tensor(self : ShardGroup, name : StringView) -> Tensor? {
  match self.locate(name) {
    Some((_, t)) => Some(t)
    None => None
  }
}

///|
/// Index lookup returning the tensor descriptor for `name`, or `None`.
#alias("_[_]")
pub fn ShardGroup::at(self : ShardGroup, name : StringView) -> Tensor? {
  self.tensor(name)
}

///|
pub impl Catalog for ShardGroup with fn meta(self) {
  if self.shards.is_empty() {
    Meta::new()
  } else {
    self.shards[0].meta()
  }
}

///|
pub impl Catalog for ShardGroup with fn tensor(self, name) {
  self.tensor(name)
}

///|
pub impl Catalog for ShardGroup with fn tensor_count(self) {
  self.tensor_count()
}

///|
pub impl Catalog for ShardGroup with fn tensors(self) {
  self.all_tensors[:]
}

///|
pub impl Catalog for ShardGroup with fn alignment(self) {
  if self.shards.is_empty() {
    32U
  } else {
    self.shards[0].alignment()
  }
}

///|
pub impl Catalog for ShardGroup with fn contains(self, name) {
  self.contains(name)
}
