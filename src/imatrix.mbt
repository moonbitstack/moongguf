// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Per-tensor activation second-moment statistics stored in an `imatrix` file.
#derive(Eq, Debug)
pub(all) struct ImatrixEntry {
  name : String
  sum_sq : Array[Float]
  counts : Array[Float]
  ncall : UInt32
}

///|
/// GGUF v3 importance matrix calibration container (`imatrix.datasets`,
/// `imatrix.chunk_count`, and per-tensor `<name>.in_sum2` / `<name>.counts`).
pub struct ImatrixFile {
  datasets : Array[String]
  chunk_count : UInt32
  entries : Array[ImatrixEntry]
  index : Map[String, Int32]
}

///|
/// Create an empty `ImatrixFile`.
pub fn ImatrixFile::new(
  datasets~ : Array[String] = [],
  chunk_count~ : UInt32 = 0U,
) -> ImatrixFile {
  { datasets, chunk_count, entries: [], index: Map([]), }
}

///|
/// Add an entry to the calibration container, refusing duplicates or mismatched lengths.
pub fn ImatrixFile::add(
  self : ImatrixFile,
  entry : ImatrixEntry,
) -> Unit raise Refused {
  if self.index.contains(entry.name) {
    raise Duplicate(name=entry.name)
  }
  if entry.sum_sq.length() != entry.counts.length() {
    raise Short(
      name=entry.name,
      want=entry.sum_sq.length().to_int64(),
      got=entry.counts.length().to_int64(),
    )
  }
  self.index.set(entry.name, self.entries.length())
  self.entries.push(entry)
}

///|
/// Look up an entry by tensor name.
pub fn ImatrixFile::get(self : ImatrixFile, name : StringView) -> ImatrixEntry? {
  match self.index.get(name.to_owned()) {
    Some(i) => Some(self.entries[i])
    None => None
  }
}

///|
/// Merge two calibration containers associatively by summing `sum_sq`,
/// `counts`, `ncall`, and `chunk_count`.
pub fn ImatrixFile::merge(
  self : ImatrixFile,
  other : ImatrixFile,
) -> ImatrixFile raise Refused {
  let datasets : Array[String] = []
  let ds_seen : Map[String, Bool] = Map([])
  for d in self.datasets {
    if !ds_seen.contains(d) {
      ds_seen.set(d, true)
      datasets.push(d)
    }
  }
  for d in other.datasets {
    if !ds_seen.contains(d) {
      ds_seen.set(d, true)
      datasets.push(d)
    }
  }
  let out = ImatrixFile::new(
    datasets~,
    chunk_count=self.chunk_count + other.chunk_count,
  )
  for e in self.entries {
    out.add({
      name: e.name,
      sum_sq: e.sum_sq.copy(),
      counts: e.counts.copy(),
      ncall: e.ncall,
    })
  }
  for e in other.entries {
    match out.index.get(e.name) {
      Some(i) => {
        let cur = out.entries[i]
        if cur.sum_sq.length() != e.sum_sq.length() {
          raise Short(
            name=e.name,
            want=cur.sum_sq.length().to_int64(),
            got=e.sum_sq.length().to_int64(),
          )
        }
        let sum_sq : Array[Float] = []
        let counts : Array[Float] = []
        for j = 0; j < cur.sum_sq.length(); j = j + 1 {
          sum_sq.push(cur.sum_sq[j] + e.sum_sq[j])
          counts.push(cur.counts[j] + e.counts[j])
        }
        out.entries[i] = {
          name: cur.name,
          sum_sq,
          counts,
          ncall: cur.ncall + e.ncall,
        }
      }
      None =>
        out.add({
          name: e.name,
          sum_sq: e.sum_sq.copy(),
          counts: e.counts.copy(),
          ncall: e.ncall,
        })
    }
  }
  out
}

///|
fn f32_array_to_bytes(arr : Array[Float]) -> Bytes {
  let buf = Buffer()
  for x in arr {
    @fixed.write_f32(buf, x, order=@fixed.Order::Little)
  }
  buf.to_bytes()
}

///|
fn bytes_to_f32_array(data : BytesView) -> Array[Float] {
  let count = data.length() / 4
  let out : Array[Float] = []
  for i = 0; i < count; i = i + 1 {
    let view = data.exact_view(start=i * 4, end=i * 4 + 4)
    let bits = @fixed.read_u32(view, order=@fixed.Order::Little).unwrap()
    out.push(Float::reinterpret_from_uint(bits))
  }
  out
}

///|
/// Encode this importance matrix as a GGUF v3 file compatible with `llama.cpp`.
pub fn ImatrixFile::encode(self : ImatrixFile) -> Bytes raise Refused {
  let file = File::new()
  file.set(
    "imatrix.datasets",
    Array(String, self.datasets.map(fn(s) { String(s) })),
  )
  file.set("imatrix.chunk_count", UInt32(self.chunk_count))
  for e in self.entries {
    let n = e.sum_sq.length().to_uint64()
    file.add(
      Tensor::new(name="\{e.name}.in_sum2", kind=F32, dims=[n]),
      f32_array_to_bytes(e.sum_sq)[:],
    )
    file.add(
      Tensor::new(name="\{e.name}.counts", kind=F32, dims=[n]),
      f32_array_to_bytes(e.counts)[:],
    )
    file.set("imatrix.ncall.\{e.name}", UInt32(e.ncall))
  }
  file.encode()
}

///|
/// Parse an `ImatrixFile` from a GGUF v3 byte buffer.
pub fn ImatrixFile::parse(
  bytes : BytesView,
  limits~ : Limits = limits,
) -> ImatrixFile raise Refused {
  let file = File::parse(bytes, limits~)
  let m = file.meta()
  let datasets : Array[String] = []
  if m.items("imatrix.datasets") is Some(arr) {
    for item in arr {
      if item.as_text() is Some(s) {
        datasets.push(s)
      }
    }
  }
  let chunk_count = m.get_u32("imatrix.chunk_count").unwrap_or(0U)
  let out = ImatrixFile::new(datasets~, chunk_count~)
  for t in file.tensors() {
    let tname = t.name()
    if !tname.has_suffix(".in_sum2") {
      continue
    }
    let base = tname[:tname.length() - 8].to_owned()
    let sum_bytes = match file.data(tname) {
      Some(d) => d
      None => raise Absent(name=tname)
    }
    let cnt_name = "\{base}.counts"
    let cnt_bytes = match file.data(cnt_name) {
      Some(d) => d
      None => raise Missing(name=cnt_name)
    }
    let ncall = m.get_u32("imatrix.ncall.\{base}").unwrap_or(0U)
    out.add({
      name: base,
      sum_sq: bytes_to_f32_array(sum_bytes),
      counts: bytes_to_f32_array(cnt_bytes),
      ncall,
    })
  }
  out
}
