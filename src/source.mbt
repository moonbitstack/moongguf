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
/// Open a GGUF file from a 64-bit `@slice.ByteSource` by reading only its header,
/// metadata table, and tensor index (capped by `max_index_bytes`).
pub fn PagedFile::open(
  src : &@slice.ByteSource,
  limits~ : Limits = limits,
  max_index_bytes~ : Int32 = 64 * 1024 * 1024,
) -> PagedFile raise Refused {
  let total = src.length()
  let take_i64 = if total < max_index_bytes.to_int64() {
    total
  } else {
    max_index_bytes.to_int64()
  }
  if take_i64 < 4L {
    raise Truncated(at=0L, want=4, got=take_i64.to_int())
  }
  let head = @slice.read_bytes_at(src, 0L, take_i64.to_int()) catch {
    _ => raise Truncated(at=0L, want=take_i64.to_int(), got=0)
  }
  let inner = File::parse(head[:], limits~)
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
/// Read the full byte payload of tensor `name` on demand from the backing source.
pub fn PagedFile::read_tensor(
  self : PagedFile,
  name : StringView,
) -> Bytes raise Refused {
  let ext = self.inner.extent(name)
  self.read_slice(name, offset=0L, len=ext.length)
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
