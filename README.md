# pss — pi session search

Hybrid semantic + keyword search over pi agent sessions, with Markdown export.
Everything runs locally: no API keys, no network at query time.

## Setup

```bash
make setup    # downloads the embedding model, builds sqlite-lembed (~30s)
make build
./pss --index # ~2 minutes for ~1000 sessions
./pss         # interactive search
```

## Usage

```bash
pss                                  # interactive TUI
pss --search "make things faster"    # one-shot search
pss --search foo --debug             # show per-ranker positions
pss --search foo --semantic          # semantic only
pss --search foo --lexical           # keyword only
pss --index                          # incremental reindex (fast)
pss --index --full                   # rebuild from scratch
pss --export session.jsonl           # render one session to Markdown
pss --stats                          # corpus statistics
```

In the TUI: type to search, `↑`/`↓` to move, `enter` to export, `tab` for the
preview pane, `ctrl+d` for ranking debug, `?` for help. Filter inline with
`/project NAME` and `/since YYYY-MM-DD`.

## How search works

Two independent rankers, combined by Reciprocal Rank Fusion:

- **lexical** — SQLite FTS5 with porter stemming. Finds exact identifiers,
  error strings, filenames. `NLContextualEmbedding` matches literally.
- **semantic** — all-MiniLM-L6-v2 embeddings via sqlite-lembed and sqlite-vec.
  Finds meaning: "make things go faster" matches "Can we do better?" and
  "better performance gains".

Scores from the two are not comparable — FTS5 returns negative BM25, sqlite-vec
returns unbounded L2 distance — so fusion uses only rank position:

```
score(d) = Σ over rankers  weight(r) / (K + rank_r(d))
```

Tune with `--rrf-k`, `--w-semantic`, `--w-lexical`. A weight of 0 disables a
ranker, which is how `--semantic` and `--lexical` are implemented.

## Notes

- `-tags sqlite_fts5` is mandatory; the Makefile handles it.
- Only user and assistant prose is indexed. Tool output is excluded: it is most
  of the bytes on disk and matching it tends to surface a file that was read
  rather than a discussion that happened.
- Export delegates to the `session-transcript` skill when installed, which
  handles tool-output clipping and size budgeting, and falls back to a built-in
  renderer otherwise.
- See `docs/plans/` for the design and the measurements behind these choices,
  and `lembed-bug.md` for two upstream crashes worth knowing about.
