// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Small-window streaming cursor over a 64-bit `@slice.ByteSource` for parsing
/// GGUF headers, metadata tables, and tensor indexes without buffering up to
/// 64 MiB upfront.
priv struct SourceCursor {
  src : &@slice.ByteSource
  total : Int64
  mut pos : Int64
  mut buf : Bytes
  mut buf_start : Int64
  mut order : ByteOrder
  mut wide : Bool
  window : Int32
}

///|
fn SourceCursor::new(
  src : &@slice.ByteSource,
  order : ByteOrder,
  wide : Bool,
  window~ : Int32 = 65_536,
) -> SourceCursor {
  {
    src,
    total: src.length(),
    pos: 0L,
    buf: Bytes::make(0, b'\x00'),
    buf_start: 0L,
    order,
    wide,
    window: if window < 64 {
      64
    } else {
      window
    },
  }
}

///|
fn SourceCursor::ensure(
  self : SourceCursor,
  want : Int32,
) -> Unit raise Refused {
  let avail = self.total - self.pos
  if avail < want.to_int64() {
    raise Truncated(at=self.pos, want~, got=avail.to_int())
  }
  let buf_end = self.buf_start + self.buf.length().to_int64()
  if self.pos >= self.buf_start && self.pos + want.to_int64() <= buf_end {
    return
  }
  let fetch_i64 = if want > self.window {
    want.to_int64()
  } else {
    self.window.to_int64()
  }
  let take_i64 = if fetch_i64 < avail { fetch_i64 } else { avail }
  let take = take_i64.to_int()
  let fetched = @slice.read_bytes_at(self.src, self.pos, take) catch {
    _ => raise Truncated(at=self.pos, want=take, got=0)
  }
  self.buf = fetched
  self.buf_start = self.pos
}

///|
fn SourceCursor::take(
  self : SourceCursor,
  want : Int32,
) -> BytesView raise Refused {
  if want == 0 {
    return Bytes::make(0, b'\x00')[:]
  }
  self.ensure(want)
  let off = (self.pos - self.buf_start).to_int()
  self.pos = self.pos + want.to_int64()
  self.buf.exact_view(start=off, end=off + want)
}

///|
fn SourceCursor::fixed_order(self : SourceCursor) -> @fixed.Order {
  match self.order {
    Little => @fixed.Order::Little
    Big => @fixed.Order::Big
  }
}

///|
fn SourceCursor::u8(self : SourceCursor) -> UInt32 raise Refused {
  self.take(1)[0].to_uint()
}

///|
fn SourceCursor::u16(self : SourceCursor) -> UInt32 raise Refused {
  @fixed.read_u16(self.take(2), order=self.fixed_order())
  .unwrap()
  .reinterpret_as_uint()
}

///|
fn SourceCursor::u32(self : SourceCursor) -> UInt32 raise Refused {
  @fixed.read_u32(self.take(4), order=self.fixed_order()).unwrap()
}

///|
fn SourceCursor::u64(self : SourceCursor) -> UInt64 raise Refused {
  @fixed.read_u64(self.take(8), order=self.fixed_order()).unwrap()
}

///|
fn SourceCursor::count(self : SourceCursor) -> UInt64 raise Refused {
  if self.wide {
    self.u64()
  } else {
    self.u32().to_uint64()
  }
}

///|
fn SourceCursor::text(
  self : SourceCursor,
  limits : Limits,
) -> String raise Refused {
  let start = self.pos
  let length = self.count()
  let size = match narrow(length) {
    Some(n) => n
    None => raise Text(limit=limits.text, got=limits.text + 1)
  }
  if size > limits.text {
    raise Text(limit=limits.text, got=size)
  }
  let run = self.take(size)
  @utf8.decode(run) catch {
    _ => raise Malformed(at=start)
  }
}

///|
fn read_source_value(
  cur : SourceCursor,
  kind : ValueType,
  limits : Limits,
  depth : Int32,
) -> Value raise Refused {
  match kind {
    UInt8 => UInt8(cur.u8())
    Int8 => Int8(signed8(cur.u8()))
    UInt16 => UInt16(cur.u16())
    Int16 => Int16(signed16(cur.u16()))
    UInt32 => UInt32(cur.u32())
    Int32 => Int32(cur.u32().reinterpret_as_int())
    Float32 => Float32(Float::reinterpret_from_uint(cur.u32()))
    Bool => Bool(cur.u8() != 0U)
    String => String(cur.text(limits))
    Array => {
      let code = cur.u32()
      let elem = match ValueType::of(code) {
        Some(k) => k
        None => raise Untyped(got=code)
      }
      if depth > limits.depth {
        raise Nesting(limit=limits.depth, got=depth)
      }
      let declared = cur.count()
      let count = match narrow(declared) {
        Some(n) => n
        None => raise Items(limit=limits.items, got=limits.items + 1)
      }
      if count > limits.items {
        raise Items(limit=limits.items, got=count)
      }
      let items : Array[Value] = []
      for _ in 0..<count {
        items.push(read_source_value(cur, elem, limits, depth + 1))
      }
      Value::Array(elem, items)
    }
    UInt64 => UInt64(cur.u64())
    Int64 => Int64(cur.u64().reinterpret_as_int64())
    Float64 => Float64(UInt64::reinterpret_as_double(cur.u64()))
  }
}
