///|
/// An empty version 3 file, ready for metadata and tensors to be put into it.
///
/// An alignment other than the format's 32 is recorded as `general.alignment`,
/// because a reader would otherwise lay the data section out at 32 and find
/// every tensor's bytes in the wrong place.
pub fn File::new(alignment~ : UInt32 = 32U) -> File {
  let meta = Meta::new()
  if alignment != 32U {
    if alignment == 0U || (alignment & (alignment - 1U)) != 0U {
      abort("an alignment is a power of two, not \{alignment}")
    }
    meta.set("general.alignment", UInt32(alignment))
  }
  {
    bytes: Bytes::make(0, b'\x00')[:],
    header: { version: V3, tensors: 0, entries: meta.count(), },
    meta,
    tensors: [],
    order: Little,
    alignment,
    data_start: -1L,
  }
}

///|
/// Put a value under a metadata key, replacing one already there.
///
/// `general.alignment` is the one key with a meaning beyond its value: setting
/// it moves where the data section starts, so the tensors after it move too.
/// Only a power of two fits.
pub fn File::set(
  self : File,
  key : String,
  value : Value,
) -> Unit raise Refused {
  if key == "general.alignment" {
    match value {
      UInt32(n) =>
        if n == 0U || (n & (n - 1U)) != 0U {
          raise Alignment(got=n)
        } else {
          self.alignment = n
        }
      other => raise Mismatch(at=-1L, want=UInt32, got=other.value_type())
    }
  }
  self.meta.set(key, value)
  self.header = { ..self.header, entries: self.meta.count(), }
}

///|
/// Drop a metadata key. Dropping `general.alignment` puts the alignment back to
/// the format's 32.
pub fn File::remove(self : File, key : StringView) -> Unit {
  if key == "general.alignment" {
    self.alignment = 32U
  }
  self.meta.remove(key)
  self.header = { ..self.header, entries: self.meta.count(), }
}

///|
/// Put a tensor into the file, with its bytes. The bytes stay where the caller
/// put them: a file holds views, and writing it copies them out once.
///
/// The tensor lands at the end of the data section, where the one before it
/// ends and the alignment is satisfied.
pub fn File::add(
  self : File,
  tensor : Tensor,
  data : BytesView,
) -> Unit raise Refused {
  let length = tensor.byte_length()
  if data.length().to_int64() < length {
    raise Short(name=tensor.name, want=length, got=data.length().to_int64())
  }
  if self.tensor(tensor.name) is Some(_) {
    raise Duplicate(name=tensor.name)
  }
  let offset = self.next_offset()
  self.tensors.push(
    tensor
    .with_offset(offset)
    .with_data(data.exact_view(start=0, end=length.to_int())),
  )
  self.header = { ..self.header, tensors: self.tensors.length(), }
}

///|
/// Put a tensor into the file's index without its bytes, for a caller that
/// writes the data section itself.
pub fn File::add_index(self : File, tensor : Tensor) -> Unit raise Refused {
  if self.tensor(tensor.name) is Some(_) {
    raise Duplicate(name=tensor.name)
  }
  let _ = tensor.byte_length()
  self.tensors.push(tensor.with_offset(self.next_offset()))
  self.header = { ..self.header, tensors: self.tensors.length(), }
}

///|
/// Where the next tensor goes: the end of the last one, rounded up to the
/// alignment.
fn File::next_offset(self : File) -> UInt64 raise Refused {
  match self.tensors.length() {
    0 => 0UL
    n => {
      let last = self.tensors[n - 1]
      last.offset +
      pad_to(last.byte_length(), self.alignment).reinterpret_as_uint64()
    }
  }
}

///|
/// The index as bytes: the header, the metadata table, the tensor index, and
/// the zeroes that bring the length up to the alignment.
pub fn File::encode_index(self : File) -> Bytes raise Refused {
  if self.header.version != V3 {
    raise ReadOnly(version=self.header.version)
  }
  let sink = Sink::new(self.order, true)
  self.write_to(sink)
  sink.pad(self.alignment)
  sink.to_bytes()
}

///|
/// The whole file: the index, then every tensor's bytes at the offset the index
/// recorded, each followed by the zeroes that reach the alignment.
pub fn File::encode(self : File) -> Bytes raise Refused {
  if self.header.version != V3 {
    raise ReadOnly(version=self.header.version)
  }
  let sink = Sink::new(self.order, true)
  self.write_to(sink)
  sink.pad(self.alignment)
  let mut total = sink.length().to_int64()
  for tensor in self.tensors {
    total = total + pad_to(tensor.byte_length(), self.alignment)
    if total > 0x7FFF_FFFFL {
      raise Large(limit=0x7FFF_FFFF, got=total)
    }
  }
  for tensor in self.tensors {
    sink.raw(self.tensor_bytes(tensor))
    sink.pad(self.alignment)
  }
  sink.to_bytes()
}

///|
/// The header, the metadata table and the tensor index, up to the data section
/// but not including its padding.
fn File::write_to(self : File, sink : Sink) -> Unit raise Refused {
  sink.raw(magic[:])
  sink.u32(self.header.version.code())
  sink.count(self.header.tensors.to_uint64())
  sink.count(self.meta.count().to_uint64())
  for entry in self.meta.entries() {
    sink.text(entry.key)
    sink.u32(entry.value.value_type().code())
    write_value(sink, entry.value)
  }
  for tensor in self.tensors {
    sink.text(tensor.name)
    sink.u32(tensor.dims.length().reinterpret_as_uint())
    for dim in tensor.dims {
      sink.u64(dim)
    }
    sink.u32(tensor.kind.code())
    sink.count(tensor.offset)
  }
}

///|
/// The bytes of one tensor, whichever way it was come by: attached when the
/// tensor was put into a file made here, or borrowed from the bytes a file was
/// parsed from.
fn File::tensor_bytes(self : File, tensor : Tensor) -> BytesView raise Refused {
  let length = tensor.byte_length()
  match tensor.data {
    Some(data) =>
      if data.length().to_int64() < length {
        raise Short(name=tensor.name, want=length, got=data.length().to_int64())
      } else {
        data.exact_view(start=0, end=length.to_int())
      }
    None => {
      let start = self.data_start + tensor.offset.reinterpret_as_int64()
      let end = start + length
      if end > self.bytes.length().to_int64() {
        raise Absent(name=tensor.name)
      } else {
        self.bytes.exact_view(start=start.to_int(), end=end.to_int())
      }
    }
  }
}
