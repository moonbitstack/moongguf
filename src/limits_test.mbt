// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Limits::resolve merges Preset < Config < Flat via moonknob" {
  let def = @moongguf.Limits::resolve()
  assert_eq(def, @moongguf.limits)

  let cfg : @moongguf.Limits = { ..@moongguf.limits, entries: 512, depth: 4, }
  let flat_wins = @moongguf.Limits::resolve(limits=cfg, entries=128, tensors=64)
  assert_eq(flat_wins.entries, 128)
  assert_eq(flat_wins.tensors, 64)
  assert_eq(flat_wins.depth, 4)

  let base_wins = @moongguf.Limits::resolve(
    limits=cfg,
    entries=128,
    wins=@moonknob.Base,
  )
  assert_eq(base_wins.entries, 512)

  let mut clashed : Array[String] = []
  let handled = @moongguf.Limits::resolve(
    limits=cfg,
    entries=128,
    depth=2,
    clash=@moonknob.Handle(fn(c) {
      clashed = c.names
      c.merged
    }),
  )
  assert_eq(handled.entries, 128)
  assert_eq(handled.depth, 2)
  assert_eq(clashed, ["entries", "depth"])
}

///|
test "Limits::resolve rejects negative ceilings" {
  try {
    let _ = @moongguf.Limits::resolve(entries=-1)
    fail("expected Entries error")
  } catch {
    @moongguf.Entries(limit=0, got=-1) => ()
    _ => fail("unexpected error for entries")
  }
  try {
    let _ = @moongguf.Limits::resolve(tensors=-2)
    fail("expected Tensors error")
  } catch {
    @moongguf.Tensors(limit=0, got=-2) => ()
    _ => fail("unexpected error for tensors")
  }
  try {
    let _ = @moongguf.Limits::resolve(text=-3)
    fail("expected Text error")
  } catch {
    @moongguf.Text(limit=0, got=-3) => ()
    _ => fail("unexpected error for text")
  }
  try {
    let _ = @moongguf.Limits::resolve(items=-4)
    fail("expected Items error")
  } catch {
    @moongguf.Items(limit=0, got=-4) => ()
    _ => fail("unexpected error for items")
  }
  try {
    let _ = @moongguf.Limits::resolve(depth=-5)
    fail("expected Nesting error")
  } catch {
    @moongguf.Nesting(limit=0, got=-5) => ()
    _ => fail("unexpected error for depth")
  }
}
