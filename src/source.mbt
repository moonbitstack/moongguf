// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lazily indexed GGUF file backed by a 64-bit `@slice.ByteSource`, allowing
/// metadata inspection and random tensor/slice reads on files larger than 2 GiB.
pub struct PagedFile {
  src : &@slice.ByteSource
  inner : File
}

///|
/// Open a GGUF file from a 64-bit `@slice.ByteSource` using a streaming
/// small-window cursor (no large upfront header buffer allocation).
pub fn PagedFile::open(
  src : &@slice.ByteSource,
  limits~ : Limits = limits,
  max_index_bytes~ : Int32 = 0,
) -> PagedFile raise Refused {
  ignore(max_index_bytes)
  let total = src.length()
  if total < 4L {
    raise Truncated(at=0L, want=4, got=total.to_int())
  }
  let cur = SourceCursor::new(src, Little, false)
  let head = cur.take(4)
  if head != magic[:] {
    raise Magic(got=Bytes::from_array(head.to_array()))
  }
  let stored = cur.u32()
  let (code, order) = if stored > 0xFFFFU && (stored & 0xFFFFU) == 0U {
    (swap32(stored), Big)
  } else {
    (stored, Little)
  }
  let version = match Version::of(code) {
    Some(v) => v
    None => raise Version(got=code)
  }
  cur.order = order
  cur.wide = version != V1

  let declared_tensors = cur.count()
  let tensor_count = match narrow(declared_tensors) {
    Some(n) => n
    None => raise Tensors(limit=limits.tensors, got=limits.tensors + 1)
  }
  if tensor_count > limits.tensors {
    raise Tensors(limit=limits.tensors, got=tensor_count)
  }
  let declared_entries = cur.count()
  let entry_count = match narrow(declared_entries) {
    Some(n) => n
    None => raise Entries(limit=limits.entries, got=limits.entries + 1)
  }
  if entry_count > limits.entries {
    raise Entries(limit=limits.entries, got=entry_count)
  }

  let meta = Meta::new()
  for _ in 0..<entry_count {
    let at = cur.pos
    let key = cur.text(limits)
    if key.is_empty() {
      raise Empty
    }
    if meta.contains(key) {
      raise Duplicate(name=key)
    }
    let vcode = cur.u32()
    let vkind = match ValueType::of(vcode) {
      Some(k) => k
      None => raise Untyped(got=vcode)
    }
    meta.push({ key, value: read_source_value(cur, vkind, limits, 1), at, })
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

  let tensors : Array[Tensor] = []
  let seen : Map[String, Bool] = Map([])
  let mut expected = 0UL
  for _ in 0..<tensor_count {
    let at = cur.pos
    let name = cur.text(limits)
    if seen.contains(name) {
      raise Duplicate(name~)
    }
    seen.set(name, true)
    let declared = cur.u32()
    let dims = match narrow(declared.to_uint64()) {
      Some(count) =>
        if count > limits.max_ndim {
          raise Dims(limit=limits.max_ndim, got=count)
        } else {
          let ds : Array[UInt64] = []
          for _ in 0..<count {
            ds.push(cur.u64())
          }
          ds
        }
      None => raise Dims(limit=limits.max_ndim, got=0x7FFF_FFFF)
    }
    let tcode = cur.u32()
    let tkind = match GgmlType::of(tcode) {
      Some(k) => k
      None => raise Unencoded(got=tcode)
    }
    let offset = cur.count()
    let length = byte_length_of(name, tkind, dims[:])
    if offset != expected {
      raise Offset(name~, want=expected, got=offset)
    }
    expected = expected + pad_to(length, alignment).reinterpret_as_uint64()
    tensors.push(Tensor::read(name, tkind, dims, offset, at))
  }

  let inner : File = {
    bytes: Bytes::make(0, b'\x00')[:],
    header: { version, tensors: tensor_count, entries: entry_count, },
    meta,
    tensors,
    order,
    alignment,
    data_start: pad_to(cur.pos, alignment),
  }
  { src, inner, }
}

///|
/// Return the underlying metadata/index `File` descriptor.
pub fn PagedFile::file(self : PagedFile) -> File {
  self.inner
}

///|
/// Return the total byte length of the backing source.
pub fn PagedFile::source_length(self : PagedFile) -> Int64 {
  self.src.length()
}

///|
/// Index lookup returning the tensor descriptor for `name`, or `None`.
#alias("_[_]")
pub fn PagedFile::at(self : PagedFile, name : StringView) -> Tensor? {
  self.inner.tensor(name)
}

///|
/// Whether the tensor index contains `name`.
pub fn PagedFile::contains(self : PagedFile, name : StringView) -> Bool {
  self.inner.contains(name)
}

///|
/// Return the number of tensors indexed in this file.
pub fn PagedFile::tensor_count(self : PagedFile) -> Int32 {
  self.inner.tensor_count()
}

///|
/// Return all tensor descriptors in file order.
pub fn PagedFile::tensors(self : PagedFile) -> ArrayView[Tensor] {
  self.inner.tensors()
}

///|
/// Return the metadata table.
pub fn PagedFile::meta(self : PagedFile) -> Meta {
  self.inner.meta()
}

///|
/// Return the data section alignment.
pub fn PagedFile::alignment(self : PagedFile) -> UInt32 {
  self.inner.alignment()
}

///|
/// Read the full byte payload of tensor `name` on demand from the backing source.
pub fn PagedFile::read_tensor(
  self : PagedFile,
  name : StringView,
) -> Bytes raise Refused {
  let ext = self.inner.extent(name)
  self.read_slice(name, offset=0L, len=ext.length)
}

///|
/// Read the full byte payload of tensor `name` directly into `dst` without
/// allocating an intermediate `Bytes` buffer.
pub fn PagedFile::read_tensor_into(
  self : PagedFile,
  name : StringView,
  dst : @slice.MutByteSlice,
) -> Unit raise Refused {
  let ext = self.inner.extent(name)
  if dst.length().to_int64() != ext.length {
    raise Short(
      name=name.to_owned(),
      want=ext.length,
      got=dst.length().to_int64(),
    )
  }
  self.read_slice_into(name, offset=0L, dst)
}

///|
/// Read `len` bytes starting at `offset` within tensor `name` from the backing source.
pub fn PagedFile::read_slice(
  self : PagedFile,
  name : StringView,
  offset~ : Int64 = 0L,
  len~ : Int64,
) -> Bytes raise Refused {
  let ext = self.inner.extent(name)
  if offset < 0L || len < 0L || offset > ext.length || len > ext.length - offset {
    raise Short(name=name.to_owned(), want=ext.length, got=offset + len)
  }
  if len > 0x7FFF_FFFFL {
    raise Large(limit=0x7FFF_FFFF, got=len)
  }
  let abs_at = self.inner.data_start() + ext.at + offset
  @slice.read_bytes_at(self.src, abs_at, len.to_int()) catch {
    _ => raise Truncated(at=abs_at, want=len.to_int(), got=0)
  }
}

///|
/// Read `dst.length()` bytes starting at `offset` within tensor `name` directly
/// into `dst` with zero intermediate heap allocation.
pub fn PagedFile::read_slice_into(
  self : PagedFile,
  name : StringView,
  offset~ : Int64 = 0L,
  dst : @slice.MutByteSlice,
) -> Unit raise Refused {
  let ext = self.inner.extent(name)
  let len = dst.length().to_int64()
  if offset < 0L || offset > ext.length || len > ext.length - offset {
    raise Short(name=name.to_owned(), want=ext.length, got=offset + len)
  }
  let abs_at = self.inner.data_start() + ext.at + offset
  @slice.read_exact_at(self.src, abs_at, dst) catch {
    _ => raise Truncated(at=abs_at, want=dst.length(), got=0)
  }
}

///|
pub impl Catalog for PagedFile with fn meta(self) {
  self.inner.meta()
}

///|
pub impl Catalog for PagedFile with fn tensor(self, name) {
  self.inner.tensor(name)
}

///|
pub impl Catalog for PagedFile with fn tensor_count(self) {
  self.inner.tensor_count()
}

///|
pub impl Catalog for PagedFile with fn tensors(self) {
  self.inner.tensors()
}

///|
pub impl Catalog for PagedFile with fn alignment(self) {
  self.inner.alignment()
}

///|
pub impl Catalog for PagedFile with fn contains(self, name) {
  self.inner.contains(name)
}
