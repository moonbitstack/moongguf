///|
/// Ceilings on what a file may ask of a reader, so that a corrupt or hostile
/// length cannot ask for gigabytes before the bytes behind it turn up.
///
/// Each has a name and a published preset, so a caller reading files it did not
/// make can tighten one without guessing at the rest. Going past one is
/// `Refused`, carrying the ceiling and the number that went past it.
#derive(Eq, Debug)
pub(all) struct Limits {
  /// How many metadata pairs a file may hold. A large model carries a few
  /// hundred: the vocabulary goes in one array value, not one pair per token.
  entries : Int32
  /// How many tensors a file may index. A forty-billion-parameter model has
  /// some hundreds.
  tensors : Int32
  /// How long one key, tensor name or string value may be. The longest strings
  /// in real files are chat templates, a few kilobytes.
  text : Int32
  /// How many entries one array value may hold. A tokenizer's vocabulary for a
  /// million-token model is the largest array in the wild.
  items : Int32
  /// How deeply arrays may nest. Files seen so far nest one level; this leaves
  /// room for the format's allowance without letting a file recurse without
  /// end.
  depth : Int32
  /// Maximum number of tensor dimensions allowed. Standard ggml tensors use
  /// up to 4; raising this allows 5D/6D+ tensors when needed.
  max_ndim : Int32
}

///|
/// The preset a reader starts from: roomy enough for every file published so
/// far, tight enough that a corrupt count is refused instead of allocated.
pub let limits : Limits = {
  entries: 65_536,
  tensors: 65_536,
  text: 1_048_576,
  items: 16_777_216,
  depth: 8,
  max_ndim: 8,
}

///|
/// Construct a `Limits` value starting from the default preset.
pub fn Limits::new(
  entries~ : Int32 = limits.entries,
  tensors~ : Int32 = limits.tensors,
  text~ : Int32 = limits.text,
  items~ : Int32 = limits.items,
  depth~ : Int32 = limits.depth,
  max_ndim~ : Int32 = limits.max_ndim,
) -> Limits {
  { entries, tensors, text, items, depth, max_ndim, }
}

///|
/// Merge preset, `limits`, and flat overrides via `@moonknob` three-tier
/// precedence (`Preset < Config < Flat`), settling conflicts with `clash`.
#callsite(autofill(loc))
pub fn Limits::resolve(
  limits~ : Limits = limits,
  entries? : Int32,
  tensors? : Int32,
  text? : Int32,
  items? : Int32,
  depth? : Int32,
  max_ndim? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[Limits] = Ignore,
  loc~ : SourceLoc,
) -> Limits raise Refused {
  let merge = @moonknob.Merge::new(wins)
  let e = merge.pick("entries", limits.entries, entries)
  let t = merge.pick("tensors", limits.tensors, tensors)
  let s = merge.pick("text", limits.text, text)
  let i = merge.pick("items", limits.items, items)
  let d = merge.pick("depth", limits.depth, depth)
  let nd = merge.pick("max_ndim", limits.max_ndim, max_ndim)
  let merged : Limits = {
    entries: e,
    tensors: t,
    text: s,
    items: i,
    depth: d,
    max_ndim: nd,
  }
  if merged.entries < 0 {
    raise Entries(limit=0, got=merged.entries)
  }
  if merged.tensors < 0 {
    raise Tensors(limit=0, got=merged.tensors)
  }
  if merged.text < 0 {
    raise Text(limit=0, got=merged.text)
  }
  if merged.items < 0 {
    raise Items(limit=0, got=merged.items)
  }
  if merged.depth < 0 {
    raise Nesting(limit=0, got=merged.depth)
  }
  if merged.max_ndim < 0 {
    raise Dims(limit=0, got=merged.max_ndim)
  }
  merge.settle(clash, limits, merged, "Limits::resolve", loc~)
}
