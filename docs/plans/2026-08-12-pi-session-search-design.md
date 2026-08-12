# pi-session-search: design

**Date:** 2026-08-12
**Status:** validated by prototype; ready to implement

A Bubble Tea TUI to search ~/.pi/agent/sessions semantically and export
sessions as Markdown. Fully local: no API keys, no network at query time.

---

## 1. Why this shape

Every choice below was measured with a throwaway prototype rather than
assumed. The measurements are recorded because they are the reason for the
design, and because they will drift.

### Embedding model

`all-MiniLM-L6-v2` (Q8_0 GGUF, 25MB, 384 dims), run in-process through
`sqlite-lembed`.

The first candidate was Apple's `NLContextualEmbedding` — free, on-device,
zero dependencies. It was rejected on evidence. Against a 4-case paraphrase
suite where the query word is absent from the intended match:

| Model | Correct | Avg top1−top2 margin |
|---|---|---|
| Apple `NLContextualEmbedding` (raw) | 2/4 | 0.0083 |
| Apple, mean-centered | 2/4 | 0.0411 |
| **all-MiniLM-L6-v2** | **3/4** | **0.2241** |

Apple's model is a general-purpose *feature extractor*, not trained for
retrieval; ranking the right answer 0.877 vs 0.876 against an unrelated one
is indistinguishable from noise. MiniLM's 27x wider margins are the real
finding — not the pass count.

The single MiniLM failure is worth recording so nobody "fixes" it later:
bare `"query"` ranks *"add a database index to speed up the lookup"* above
*"should I search the web?"*. That is defensible — "query" genuinely
associates with databases. Multi-word queries scored 3/3.

### Runtime: sqlite-lembed

Alternatives tested and rejected:

- **gogguf** — pure Go, no CGO, appealing. Cannot do embeddings: no BERT
  support (MiniLM is BERT), no pooling code, and its own `/v1/embeddings`
  returns a hardcoded 501. Generative runtimes keep only the last token's
  logits; embeddings need all token states pooled.
- **llama.cpp as subprocess** — works well (78s build with Metal; 1.1ms per
  chunk batched; ~3.5 min for the full corpus) and needs no CGO. Kept as a
  documented fallback, not the primary path.
- **sqlite-lembed** — chosen. Prebuilt macOS arm64 dylib, so no llama.cpp
  build. Verified: quality identical to the CLI (3/4), vectors agree with
  the CLI at **cosine 0.999854**, 1.7ms/embed → **~67s** for the real corpus
  of 39,361 chunks.

Decisive advantage: `lembed`, `vec0`, and FTS5 coexist in one connection, so
indexing is one SQL statement and hybrid search is another. That is simpler
than orchestrating a subprocess, and the SQL is legible.

Accepted costs, both real:

1. **Alpha and stale.** `v0.0.1-alpha.8`, last release Aug 2024, last commit
   Nov 2024, self-described work-in-progress, llama.cpp pinned to a 2024
   commit. It works today and will not rot on disk, but expect no fixes.
2. **CPU-only.** Zero Metal symbols in the prebuilt dylib. Hence 1.7ms vs
   llama.cpp's 1.1ms. Irrelevant at ~67s once.

Mitigation: keep `llama-embedding` as a fallback. Cosine 0.999854 proves the
two paths are interchangeable, so an index built with one is valid for the
other.

### Vector storage: sqlite-vec

A flat `[]float32` scanned in Go is *faster* than sqlite-vec — 46ms vs 61ms
over 200k×384 — because `vec0` has no ANN index yet and also does a linear
scan, plus row overhead. Storage is identical (~304MB raw float32 either way).

sqlite-vec still wins here: once `lembed` puts us in CGO-and-SQLite
territory, `vec0` costs nothing extra and removes hand-rolled serialization
and mmap code. 15ms is not worth a bespoke storage layer. One file, one
connection.

### Build requirement

`-tags sqlite_fts5` is mandatory. `mattn/go-sqlite3` omits FTS5 by default
and `create virtual table ... using fts5` fails with `no such module: fts5`.
This is easy to lose and hard to diagnose, so it belongs in the Makefile and
in CI, not in a developer's shell history.

---

## 2. Corpus

Measured, not estimated:

Measured with `pss --stats` over the real corpus (an earlier estimate of
185,595 text blocks was wrong: it came from `wc -l` on jq output, which counts
output *lines*, so multi-line messages inflated it roughly 6x).

| Property | Value |
|---|---|
| Session files | 951 `.jsonl`, all parse cleanly |
| Messages | 91,683 |
| Prose blocks (user+assistant text) | **31,992** (11.8 MB) |
| Chunks at 800 chars | **39,361** |
| Distinct projects | 320 |
| Date range | 2026-02-02 .. 2026-08-12 |
| On-disk total | 200MB |
| Full parse time | 2.2s |

Cross-checked independently with jq: 32,015 text blocks, of which 22 are
whitespace-only and dropped by the parser.

The corpus is 5.8x smaller than first estimated, which moves indexing from
minutes to about a minute — see §5.

### Stored file format

Note `docs/json.md` in the pi package documents the *streaming* event format
(`message_start`, `message_update`, …). Stored session files use a different,
simpler set. Verified across 80 files:

- Line 1 is the header: `{"type":"session","version":3,"id":...,"cwd":...}`
- Then: `message` (5872), `model_change` (82), `thinking_level_change` (80),
  `custom_message` (67)
- `message.role` ∈ `assistant` (2841), `toolResult` (2651), `user` (380)
- `message.content` is **always an array**, never a bare string
- Content block types: `toolCall` (2659), `text` (2047), `thinking` (21)

Implementation notes that follow from this:

- Parse defensively and skip unknown record types; the format has a `version`
  field and will change.
- `cwd` in the header gives the real project path. The directory name is a
  mangled form (`--Users-llimllib-code-git-ls--`); derive display names from
  `cwd`, not the directory.
- Filenames are `<ISO timestamp>_<uuid>.jsonl` — timestamp available without
  opening the file.

### What gets indexed

Only `text` blocks from `user` and `assistant` messages.

Excluded: `toolResult` (the bulk of the bytes, mostly command output and file
dumps — it would swamp the conversation), `toolCall` arguments, and
`thinking`. This is the same reasoning the existing `session-transcript`
skill applies when it clips tool output by default.

If searching tool output later proves necessary, add it as a separate
`kind` column and filter — do not blend it into the prose index.

---

## 3. Chunking

MiniLM's context is 512 tokens. This is a hard failure, not a soft
degradation: a single 514-token line **aborted an entire run** with
`number of tokens in input line (514) exceeds batch size (512)`.

Chunk at **800 chars on word boundaries** (~200 tokens, comfortable margin).
Measured effect: 500 real blocks → 560 chunks, so most blocks pass through
whole.

Chunk boundaries are not search boundaries: a chunk is the embedding unit,
but results are presented and exported as whole sessions.

---

## 4. Schema

One SQLite file at `~/.cache/pi-session-search/index.db`.

```sql
CREATE TABLE sessions (
  id          TEXT PRIMARY KEY,     -- uuid from the header
  path        TEXT NOT NULL UNIQUE, -- absolute path to the .jsonl
  cwd         TEXT NOT NULL,        -- real project path
  project     TEXT NOT NULL,        -- display name, basename of cwd
  started_at  TEXT NOT NULL,        -- ISO8601
  mtime       INTEGER NOT NULL,     -- for incremental reindex
  size        INTEGER NOT NULL,
  n_msgs      INTEGER NOT NULL,
  preview     TEXT NOT NULL         -- first user message, truncated
);

CREATE TABLE chunks (
  id          INTEGER PRIMARY KEY,
  session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  msg_idx     INTEGER NOT NULL,     -- ordinal of source message
  role        TEXT NOT NULL,        -- user | assistant
  body        TEXT NOT NULL
);
CREATE INDEX chunks_session ON chunks(session_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  body, content='chunks', content_rowid='id', tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[384]);

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
-- model name, embedding dim, chunk size, schema version
```

`content=''` makes FTS5 external-content: it indexes `chunks.body` without
storing a second copy. `porter` stemming means `search`/`searching` match —
but note it will never match `query` to `search`, which is exactly why the
semantic half exists.

`meta` records the model and chunk size. If either changes, the index is
invalid and must be rebuilt; the code should detect this and say so rather
than silently mixing vector spaces.

---

## 5. Indexing

```sql
INSERT INTO chunks_vec(rowid, embedding)
  SELECT id, lembed('minilm', body) FROM chunks WHERE id > ?;
```

Embedding happens inside SQLite; vectors never round-trip through Go.

- **Incremental.** Skip files whose `(path, mtime, size)` are unchanged.
  Reindexing after a day's work should touch only a handful of files.
- **Full build:** 39,361 chunks at 1.7ms/embed is **~67 seconds**, in a
  transaction, with progress reported to the TUI. (The design originally
  budgeted 5.3 min against an inflated block count.)
- **Deletions:** sessions whose files vanished are removed; `ON DELETE
  CASCADE` clears chunks, and vec/FTS rows are deleted alongside.
- Run indexing in a goroutine that emits `tea.Msg` progress. The TUI stays
  responsive and searchable against whatever is already indexed.

---

## 6. Hybrid ranking (pluggable, per requirement)

Semantic and lexical scores are not comparable: `vec0` returns L2 distance
(lower is better, unbounded), FTS5 returns BM25 (negative, magnitude scales
with corpus and query length). Normalizing them against each other requires
picking constants that are wrong on the next corpus.

**Reciprocal Rank Fusion** avoids the problem by discarding scores and using
only rank position:

```
RRF(d) = Σ over rankers r:  weight_r / (k + rank_r(d))
```

`k` (conventionally 60) damps the top-rank advantage; larger `k` flattens the
curve. Because only ordering enters the formula, no calibration is needed and
a ranker that returns nothing simply contributes nothing.

Both requirements — pluggable and tunable — are structural:

```go
// A Ranker returns candidate chunk IDs in descending relevance.
type Ranker interface {
    Name() string
    Rank(ctx context.Context, q Query, limit int) ([]ChunkID, error)
}

type FusionConfig struct {
    K       float64            // RRF damping, default 60
    Weights map[string]float64 // per-ranker, default 1.0
    Limit   int                // candidates per ranker, default 100
}

func Fuse(cfg FusionConfig, results map[string][]ChunkID) []Scored
```

`Fuse` is pure — a map of ranked ID lists in, a fused list out. That makes it
directly unit-testable with hand-written rankings and no database, and it
makes swapping in a different fusion strategy (weighted score
normalization, or semantic-only) a one-line change at the call site.

Ships with two rankers, `semantic` and `lexical`. A debug view in the TUI
shows each ranker's rank and the fused score per result, so the weights can
be tuned by observation rather than guesswork — the fastest way to learn
what hybrid retrieval is actually doing.

Session-level score = max over its chunks, with chunk count as tiebreak. A
session that discusses the topic once, well, should beat one that mentions it
in passing three times.

---

## 7. TUI

Bubble Tea, two panes, `lipgloss` styling:

```
┌ search: postgres deadlock during deploy ──────────────────┐
│ › jellyfish/fancy-agent-text   2026-03-31  0.82  42 msgs  │
│   git-ls/add-total-plus-minus  2026-05-08  0.71  18 msgs  │
│   crun                         2026-05-15  0.66   7 msgs  │
├───────────────────────────────────────────────────────────┤
│ matched: "…the migration deadlocked on the users table…"  │
│ user:    we should look at the lock ordering              │
└───────────────────────────────────────────────────────────┘
```

- Query input debounced **150ms** after the last keystroke, so search fires
  once per pause rather than per character.
- Results list with the matching chunk excerpt as context — the excerpt is
  what makes semantic hits trustworthy, since the matched words often are not
  the typed words.
- Preview pane: the matched chunk plus surrounding messages.
- Filters: `/project <name>`, `/since <date>`.
- `enter` exports, `tab` toggles preview, `?` help, `ctrl-r` reindex,
  `ctrl-d` ranking debug view.

Search latency budget: ~2ms to embed the query, ~61ms KNN, plus FTS5 — well
under the ~100ms threshold where typing stops feeling instant.

---

## 8. Export

Reuse rather than reinvent: `~/.local/skills/session-transcript/session-to-markdown.py`
(700 lines) already renders pi JSONL to Markdown, with tool-output clipping,
`--max-chars` budgeting, and thinking blocks.

Shell out to it when present, and fall back to a minimal built-in renderer
when it is not. Rewriting its size-budgeting logic in Go would be a poor use
of effort for a feature that already works.

Export writes `<project>-<date>-<uuid8>.md` to the working directory, then
reports the path.

---

## 9. Layout

```
cmd/pss/main.go         entry, flags (--reindex, --index-only)
internal/session/       JSONL parse; defensive, version-aware
internal/index/         schema, incremental indexing, migrations
internal/search/        Ranker interface, semantic, lexical, Fuse
internal/export/        transcript delegation + fallback
internal/tui/           Bubble Tea model, update, view
```

Dependencies: `bubbletea`, `lipgloss`, `mattn/go-sqlite3`,
`sqlite-vec-go-bindings/cgo`, plus the `lembed0.dylib` at a configured path.

---

## 10. Errors and edge cases

- **Missing dylib or model** → explain what to download and where; do not
  crash. Offer lexical-only search meanwhile, so the tool degrades to
  something still useful.
- **Model/dim mismatch vs `meta`** → refuse to query, prompt for reindex.
  Never compare vectors from different models.
- **Corrupt or partial JSONL line** → skip the line, count it, keep going.
  Sessions are appended live and the last line may be mid-write.
- **Empty index** → prompt to index, with progress.
- **Concurrent pi writing a session** → read-only, WAL mode, tolerate short
  reads.

## 11. Testing

- `Fuse` — pure function, table-driven: weighting, missing rankers, `k`
  effects, ties.
- Chunker — the 800-char boundary and the 512-token limit that motivates it.
- Session parser — golden files including a truncated final line, a bare
  `custom_message`, and an unknown record type.
- Index — build, incremental no-op, file deletion, model-change detection.
- A small labeled query set (starting from the 4 paraphrase cases) as a
  regression check on ranking. Keep it honest: record failures like bare
  `"query"` rather than deleting the case.

## 12. Milestones

1. Parse sessions + build index; `--index-only`, no TUI. Verify counts.
2. Lexical search via FTS5, printed to stdout.
3. Semantic search via lembed + vec0.
4. `Fuse` + both rankers + debug output.
5. Bubble Tea UI.
6. Export.

Each step is independently verifiable from the command line before the TUI
exists, which keeps debugging out of the render loop.

---

## Appendix: sandbox note

Apple's `NLContextualEmbedding` fails inside pi's seatbelt sandbox: it is a
thin client to a system daemon over XPC, and `mach-lookup` is denied by
default. `.pi/sandbox.json` in this repo grants the needed services via
`network.allowMachLookup`.

Now that MiniLM is the chosen model, that entry is **only** needed to
re-run the Apple comparison. Of the six services, five are benign local
model/spell servers; `com.apple.mobileassetd` is privileged
(`MADownloadService.Client`, `allow-nsurlsession-proxy`) and can fetch
Apple-signed assets outside the domain allowlist. It is scoped to this
project deliberately and should not be promoted to the global config.
