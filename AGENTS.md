# AGENTS.md

Notes for anyone (human or agent) working on this repository.

## Build and test

```bash
make build     # go build -tags sqlite_fts5
make test      # go test -tags sqlite_fts5 ./...
make check     # vet + gofmt check + test; run this before committing
```

**`-tags sqlite_fts5` is mandatory.** `mattn/go-sqlite3` omits FTS5 by default,
and without it the schema fails at runtime with the unhelpful `no such module:
fts5`. The Makefile is the only place this belongs; do not run bare `go test`.

## Testing the TUI

TUI bugs hide from ordinary assertions. `View()` returns a string, but what the
user sees is the result of a terminal replaying escape sequences: cursor moves,
clears, and **scrolling**. A view that returns one line too many looks perfectly
correct as a string while the terminal scrolls the header and search box off the
top of the screen. That exact bug shipped.

Three levels, cheapest first. Use the cheapest that can see the bug.

### 1. Direct `View()` assertions - layout arithmetic

Fast, no event loop. Good for width and height budgeting.

```go
m := newTestModel(sampleResults(50))
m.width, m.height = 100, 24
got := len(strings.Split(m.View(), "\n"))   // must equal m.height
```

`TestViewIsExactlyTerminalHeight` and `TestViewDoesNotPanicAtAnySize` sweep sizes
from 1x1 to 200x60. Height and width invariants are enforced centrally by
`fitHeight` and per-line `truncate`, so a new section cannot break the layout by
miscounting its own budget.

### 2. `teatest` + `vt10x` - what the terminal displays

`internal/tui/screen_test.go` runs the model through a real Bubble Tea program
and replays its output into a `vt10x` terminal emulator, giving an actual screen
buffer to assert on. Pure Go, runs in CI, no Python.

```go
sc := renderScreen(t, m, 100, 24, "github", sampleResults(50))
// sc.lines() is the visible screen, row by row
```

Use this for anything positional: "is the input box visible", "is the footer on
the last row", "did the view scroll".

**Two traps, each of which produced a test that passed against the very bug it
was written to catch:**

- The test model has no database, so typing alone leaves the model in its
  "no results" state and never renders the layout under test. Pass `results` to
  `renderScreen` to inject them.
- Injected results must arrive *after* the debounce timer fires, or that timer's
  own (empty) search overwrites them. `renderScreen` sleeps past `debounce`
  first.

When adding a regression test here, **verify it fails against the broken code**:

```bash
git stash push internal/tui/view.go   # or whatever you changed
make test                             # the new test must FAIL
git stash pop
make test                             # and now PASS
```

A regression test that has never failed is not evidence of anything.

### 3. `pyte` - driving the real binary

For debugging the shipped binary against the real index, when you need to see
exactly what a user sees. Python, dev-only, not part of `make test`.

```bash
pip install -r requirements-dev.txt   # pyte
python3 scripts/screenshot.py                                  # default 100x24
python3 scripts/screenshot.py --keys github --size 80x24 --wait 6
python3 scripts/screenshot.py --keys github --then ctrl-d      # debug ranking view
```

Reach for this when a user reports something visual. It reproduced the
header-scrolled-off-screen bug in one run and confirmed the fix.

## Concurrency constraints

Two hard rules, both learned from crashes:

1. **Writer handles are pinned to one connection** (`SetMaxOpenConns(1)`).
   `sqlite-lembed` scopes its loaded model to a connection via
   `temp.lembed_models`, and the underlying `llama_context` is not safe for
   concurrent use. Two goroutines embedding at once segfaulted the process.
2. **Long writes need a separate reader.** Because the writer is pinned, querying
   through it queues behind an open transaction. `index.OpenReader` returns a
   read-only handle; WAL lets it read a consistent snapshot while indexing runs.
   Each reader connection needs its own `embed.New` model registration.

The file watcher must not run during an initial build, for the same reason.

## Data invariants

- `chunks.id` is `AUTOINCREMENT`. A plain `INTEGER PRIMARY KEY` recycles rowids
  freed by `DELETE`, and `chunks_vec` is keyed by chunk id, so a recycled id
  collides with a surviving vector.
- `chunks_fts` (external-content) and `chunks_vec` (virtual table) do **not**
  participate in foreign-key cascades. Deleting chunks must remove their FTS and
  vector rows explicitly, or search returns hits pointing at rows that no longer
  exist.
- Never `DELETE FROM sessions` in order to update it: `chunks.session_id`
  declares `ON DELETE CASCADE`, which destroys chunks intended for reuse. Upsert
  instead.
- Chunks must stay under `session.MaxTokens`. Character limits cannot predict
  this: 800 chars of prose is 162 tokens, 800 chars of dense JSON is 802.
- `Chunk` must split only on rune boundaries. Invalid UTF-8 crashed the embedding
  extension.

Consistency check after changing anything about indexing:

```sql
-- both must return 0
SELECT COUNT(*) FROM chunks_vec v WHERE NOT EXISTS
  (SELECT 1 FROM chunks c WHERE c.id = v.rowid);
SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS
  (SELECT 1 FROM chunks_vec v WHERE v.rowid = c.id);
```

## Where the reasoning lives

`docs/plans/2026-08-12-pi-session-search-design.md` records why each component
was chosen, with the measurements behind it. `lembed-bug.md` documents two
upstream crashes and why this project builds sqlite-lembed from a fork.
