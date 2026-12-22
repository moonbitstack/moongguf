///|
/// Where a file is written to, one field at a time. The buffer grows as it
/// goes, so the length of the index need not be known before writing it.
priv struct Sink {
  buffer : Buffer
  order : ByteOrder
  /// Lengths and counts are 64 bits wide from version 2 on; version 1 stored
  /// them in 32.
  wide : Bool
}

///|
fn Sink::new(order : ByteOrder, wide : Bool) -> Sink {
  { buffer: Buffer(), order, wide, }
}

///|
fn Sink::length(self : Sink) -> Int32 {
  self.buffer.length()
}

///|
fn Sink::u8(self : Sink, n : UInt64) -> Unit {
  self.buffer.write_byte(n.to_byte())
}

///|
fn Sink::fixed_order(self : Sink) -> @fixed.Order {
  match self.order {
    Little => @fixed.Order::Little
    Big => @fixed.Order::Big
  }
}

///|
fn Sink::u16(self : Sink, n : UInt64) -> Unit {
  @fixed.write_u16(self.buffer, n.to_int(), order=self.fixed_order())
}

///|
fn Sink::u32(self : Sink, n : UInt32) -> Unit {
  @fixed.write_u32(self.buffer, n, order=self.fixed_order())
}

///|
fn Sink::u64(self : Sink, n : UInt64) -> Unit {
  @fixed.write_u64(self.buffer, n, order=self.fixed_order())
}

///|
fn Sink::f32(self : Sink, x : Float) -> Unit {
  @fixed.write_f32(self.buffer, x, order=self.fixed_order())
}

///|
fn Sink::f64(self : Sink, x : Double) -> Unit {
  @fixed.write_f64(self.buffer, x, order=self.fixed_order())
}

///|
/// A count: 32 bits in version 1, 64 from version 2 on. Only version 3 is
/// written, so the wide form is what a file gets.
fn Sink::count(self : Sink, n : UInt64) -> Unit {
  if self.wide {
    self.u64(n)
  } else {
    self.u32(n.to_uint())
  }
}

///|
fn Sink::raw(self : Sink, bytes : BytesView) -> Unit {
  self.buffer.write_bytesview(bytes)
}

///|
/// A length-prefixed run of bytes, the way strings and names are stored.
fn Sink::text(self : Sink, text : String) -> Unit {
  let bytes = @utf8.encode(text)
  self.count(bytes.length().to_uint64())
  self.buffer.write_bytesview(bytes[:])
}

///|
/// Zeroes until the buffer is a multiple of the alignment. `alignment` is a
/// power of two, which the file's own reader has already checked.
fn Sink::pad(self : Sink, alignment : UInt32) -> Unit {
  let step = alignment.to_uint64().reinterpret_as_int64().to_int()
  let rest = self.length() % step
  if rest != 0 {
    for _ in 0..<(step - rest) {
      self.buffer.write_byte(b'\x00')
    }
  }
}

///|
fn Sink::to_bytes(self : Sink) -> Bytes {
  self.buffer.to_bytes()
}

///|
/// Incremental streaming GGUF v3 writer that emits the padded index header once and
/// then streams each tensor's bytes and alignment padding directly to a callback sink.
pub struct StreamBuilder {
  file : File
  sink : (BytesView) -> Unit raise Refused
  mut header_written : Bool
  mut next_idx : Int32
}

///|
/// Create a `StreamBuilder` wrapping `file`'s metadata and pre-declared tensor index.
pub fn StreamBuilder::new(
  file : File,
  sink : (BytesView) -> Unit raise Refused,
) -> StreamBuilder {
  { file, sink, header_written: false, next_idx: 0, }
}

///|
/// Emit the GGUF v3 header, metadata table, tensor index, and alignment padding.
pub fn StreamBuilder::write_header(self : StreamBuilder) -> Unit raise Refused {
  if self.header_written {
    return
  }
  let idx_bytes = self.file.encode_index()
  (self.sink)(idx_bytes[:])
  self.header_written = true
}

///|
/// Stream the payload bytes for the next indexed tensor, followed by zero alignment padding.
pub fn StreamBuilder::write_tensor(
  self : StreamBuilder,
  data : BytesView,
) -> Unit raise Refused {
  if !self.header_written {
    self.write_header()
  }
  if self.next_idx >= self.file.tensor_count() {
    raise Missing(name="tensor index \{self.next_idx}")
  }
  let t = self.file.tensors()[self.next_idx]
  let want = t.byte_length()
  if data.length().to_int64() < want {
    raise Short(name=t.name(), want~, got=data.length().to_int64())
  }
  (self.sink)(data.exact_view(start=0, end=want.to_int()))
  let step = self.file.alignment().to_uint64().reinterpret_as_int64()
  let rem = want % step
  if rem != 0L {
    let pad_len = (step - rem).to_int()
    (self.sink)(Bytes::make(pad_len, b'\x00')[:])
  }
  self.next_idx += 1
}
