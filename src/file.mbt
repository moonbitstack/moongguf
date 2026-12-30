///|
/// Unified read-only catalog contract shared by in-memory `File`, single-file
/// `PagedFile`, in-memory `ShardGroup`, and lazy multi-shard `PagedShardReader`.
pub(open) trait Catalog {
  fn meta(Self) -> Meta
  fn tensor(Self, StringView) -> Tensor?
  fn tensor_count(Self) -> Int32
  fn tensors(Self) -> ArrayView[Tensor]
  fn alignment(Self) -> UInt32
  fn contains(Self, StringView) -> Bool
}

///|
/// A GGUF file: the header, the metadata table, the tensor index, and — when
/// the bytes of the data section were handed over with the rest — the tensor
/// data itself.
///
/// Reading never copies the tensor bytes. `data` hands out a view into the
/// bytes the file was parsed from, so a gigabyte model costs its metadata and
/// no more. A file too large for one `Bytes` is read in two parts: the index
/// from the head of the file, and each tensor's bytes as they are needed,
/// which `shard` takes a view of.
struct File {
  bytes : BytesView
  mut header : Header
  meta : Meta
  tensors : Array[Tensor]
  order : ByteOrder
  mut alignment : UInt32
  data_start : Int64
}

///|
/// Read a file from its bytes.
///
/// The bytes may be the whole file, or just as much of it as holds the index —
/// the header, the metadata table and the tensor index. Tensor bytes are only
/// needed when something asks for them.
pub fn File::parse(
  bytes : BytesView,
  limits~ : Limits = limits,
) -> File raise Refused {
  if bytes.length() < 4 {
    raise Truncated(at=0L, want=4, got=bytes.length())
  }
  let head = bytes.exact_view(start=0, end=4)
  if head != magic[:] {
    raise Magic(got=Bytes::from_array(head.to_array()))
  }
  let cursor = Cursor::new(bytes, Little, false)
  let _ = cursor.take(4)
  let stored = cursor.u32()
  let (code, order) = if stored > 0xFFFFU && (stored & 0xFFFFU) == 0U {
    (swap32(stored), Big)
  } else {
    (stored, Little)
  }
  let version = match Version::of(code) {
    Some(version) => version
    None => raise Version(got=code)
  }
  cursor.order = order
  cursor.wide = version != V1

  let declared_tensors = cursor.count()
  let tensor_count = match narrow(declared_tensors) {
    Some(count) => count
    None => raise Tensors(limit=limits.tensors, got=limits.tensors + 1)
  }
  if tensor_count > limits.tensors {
    raise Tensors(limit=limits.tensors, got=tensor_count)
  }
  let declared_entries = cursor.count()
  let entry_count = match narrow(declared_entries) {
    Some(count) => count
    None => raise Entries(limit=limits.entries, got=limits.entries + 1)
  }
  if entry_count > limits.entries {
    raise Entries(limit=limits.entries, got=entry_count)
  }

  let meta = Meta::new()
  for _ in 0..<entry_count {
    let at = cursor.at.to_int64()
    let key = cursor.text(limits)
    if key.is_empty() {
      raise Empty
    }
    if meta.contains(key) {
      raise Duplicate(name=key)
    }
    let code = cursor.u32()
    let kind = match ValueType::of(code) {
      Some(kind) => kind
      None => raise Untyped(got=code)
    }
    meta.push({ key, value: read_value(cursor, kind, limits, 1), at, })
  }

  let alignment = match meta.entry("general.alignment") {
    Some({ value: UInt32(n), .. }) =>
      if n == 0U || (n & (n - 1U)) != 0U {
        raise Alignment(got=n)
      } else {
        n
      }
    Some({ value, at, .. }) =>
      raise Mismatch(at~, want=UInt32, got=value.value_type())
    None => 32U
  }

  let tensors = []
  let seen : Map[String, Bool] = Map([])
  let mut expected = 0UL
  for _ in 0..<tensor_count {
    let at = cursor.at.to_int64()
    let name = cursor.text(limits)
    if seen.contains(name) {
      raise Duplicate(name~)
    }
    seen.set(name, true)
    let declared = cursor.u32()
    let dims = match narrow(declared.to_uint64()) {
      Some(count) =>
        if count > limits.max_ndim {
          raise Dims(limit=limits.max_ndim, got=count)
        } else {
          let dims = []
          for _ in 0..<count {
            dims.push(cursor.u64())
          }
          dims
        }
      None => raise Dims(limit=limits.max_ndim, got=0x7FFF_FFFF)
    }
    let code = cursor.u32()
    let kind = match GgmlType::of(code) {
      Some(kind) => kind
      None => raise Unencoded(got=code)
    }
    let offset = cursor.count()
    let length = byte_length_of(name, kind, dims[:])
    if offset != expected {
      raise Offset(name~, want=expected, got=offset)
    }
    expected = expected + pad_to(length, alignment).reinterpret_as_uint64()
    tensors.push(Tensor::read(name, kind, dims, offset, at))
  }

  {
    bytes,
    header: { version, tensors: tensor_count, entries: entry_count, },
    meta,
    tensors,
    order,
    alignment,
    data_start: pad_to(cursor.at.to_int64(), alignment),
  }
}

///|
/// The magic, the version and the two counts.
pub fn File::header(self : File) -> Header {
  self.header
}

///|
/// The version the file is written in.
pub fn File::version(self : File) -> Version {
  self.header.version
}

///|
/// The byte order the file's numbers are stored in.
pub fn File::order(self : File) -> ByteOrder {
  self.order
}

///|
/// The alignment the data section starts on, from `general.alignment` or the
/// format's default of 32.
pub fn File::alignment(self : File) -> UInt32 {
  self.alignment
}

///|
/// The metadata table.
pub fn File::meta(self : File) -> Meta {
  self.meta
}

///|
/// The value under a metadata key.
pub fn File::get(self : File, key : StringView) -> Value? {
  self.meta.get(key)
}

///|
/// The tensor index, in file order.
pub fn File::tensors(self : File) -> ArrayView[Tensor] {
  self.tensors[:]
}

///|
/// One tensor's index entry.
pub fn File::tensor(self : File, name : StringView) -> Tensor? {
  for tensor in self.tensors {
    if tensor.name[:] == name {
      return Some(tensor)
    }
  }
  None
}

///|
/// Index lookup returning the tensor descriptor for `name`, or `None`.
#alias("_[_]")
pub fn File::at(self : File, name : StringView) -> Tensor? {
  self.tensor(name)
}

///|
/// Whether the tensor index contains `name`.
pub fn File::contains(self : File, name : StringView) -> Bool {
  self.tensor(name) is Some(_)
}

///|
/// Iterate over all tensor descriptors in file order.
pub fn File::iter(self : File) -> Iter[Tensor] {
  self.tensors.iter()
}

///|
/// How many tensors the index holds.
pub fn File::tensor_count(self : File) -> Int32 {
  self.tensors.length()
}

///|
/// Alias for `tensor_count`.
pub fn File::length(self : File) -> Int32 {
  self.tensors.length()
}

///|
/// Where the data section starts: the end of the index, rounded up to the
/// alignment.
pub fn File::data_start(self : File) -> Int64 raise Refused {
  if self.data_start >= 0L {
    self.data_start
  } else {
    self.encode_index().length().to_int64()
  }
}

///|
/// Where a tensor's bytes sit and how far they run.
pub fn File::extent(self : File, name : StringView) -> Extent raise Refused {
  match self.tensor(name) {
    Some(tensor) => tensor.extent()
    None => raise Missing(name=name.to_owned())
  }
}

///|
/// The bytes of a tensor, as a view into the bytes the file was parsed from.
/// `None` when those bytes are not in hand — a file parsed from its index alone
/// still answers everything about the tensor except its data.
pub fn File::data(self : File, name : StringView) -> BytesView? {
  let tensor = match self.tensor(name) {
    Some(tensor) => tensor
    None => return None
  }
  match tensor.data {
    Some(data) => Some(data)
    None => {
      let length = tensor.byte_length() catch { _ => return None }
      let start = self.data_start + tensor.offset.reinterpret_as_int64()
      let end = start + length
      if end > self.bytes.length().to_int64() {
        None
      } else {
        Some(self.bytes.exact_view(start=start.to_int(), end=end.to_int()))
      }
    }
  }
}

///|
/// A view of a tensor's bytes read from somewhere else — the second half of
/// reading a file too large for one `Bytes`, where the caller holds the data
/// section in pieces.
pub fn File::shard(
  self : File,
  name : StringView,
  bytes : BytesView,
  at~ : Int64 = 0L,
) -> BytesView raise Refused {
  let extent = self.extent(name)
  if at < 0L || at > extent.length {
    raise Short(name=name.to_owned(), want=extent.length, got=at)
  }
  let room = extent.length - at
  let take = if bytes.length().to_int64() < room {
    bytes.length()
  } else {
    room.to_int()
  }
  bytes.exact_view(start=0, end=take)
}

///|
pub impl Catalog for File with fn meta(self) {
  self.meta()
}

///|
pub impl Catalog for File with fn tensor(self, name) {
  self.tensor(name)
}

///|
pub impl Catalog for File with fn tensor_count(self) {
  self.tensor_count()
}

///|
pub impl Catalog for File with fn tensors(self) {
  self.tensors()
}

///|
pub impl Catalog for File with fn alignment(self) {
  self.alignment()
}

///|
pub impl Catalog for File with fn contains(self, name) {
  self.contains(name)
}

///|
/// Four bytes with their order turned around, which is how a big-endian file's
/// version reaches a little-endian reader.
fn swap32(n : UInt32) -> UInt32 {
  ((n & 0xFFU) << 24) |
  ((n & 0xFF00U) << 8) |
  ((n >> 8) & 0xFF00U) |
  ((n >> 24) & 0xFFU)
}
