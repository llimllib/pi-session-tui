# pss — pi session search

A TUI for searching pi sessions

Includes local semantic search via [sqlite-vec](https://github.com/asg017/sqlite-vec) and [sqlite-lembed](https://github.com/landrix/sqlite-lembed/), as well as FTS5 keyword search

## Build

```bash
make setup    # downloads the embedding model, builds sqlite-lembed (~30s)
make build
./pss
```

## Indexing

The first time you run `pss`, it builds a vector index in the background (~2 minutes for ~1000 sessions) but is searchable immediately via FTS5, with results filling in as it progresses.

`./pss --index` builds the index up front instead.

## Usage

```bash
pss                                  # interactive TUI
pss --search "make things faster"    # one-shot search
pss --search foo --debug             # show per-ranker positions
pss --search foo --semantic          # semantic only
pss --search foo --lexical           # keyword only
pss --index                          # incremental reindex (fast)
pss --index --watch                  # index, then follow changes
pss --index --full                   # rebuild from scratch
pss --export session.jsonl           # render one session to Markdown
pss --stats                          # corpus statistics
pss --info                           # version, paths, and index status
pss --version
```

In the TUI: type to search, `↑`/`↓` to move, `enter` to export, `tab` for the
preview pane, `ctrl+d` for ranking debug, `?` for help. Filter inline with
`/project NAME` and `/since YYYY-MM-DD`.

The TUI watches the session directory and reindexes in the background, so a
conversation happening in another terminal becomes searchable within a couple of
seconds without restarting. Pass `--no-watch` to disable.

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

## Incremental indexing

Reindexing is cheap because unchanged chunks are reused rather than re-embedded.
Sessions are append-only, so a live session that grew by one exchange only needs
the new text embedded:

| Operation                     | Cost     |
| ----------------------------- | -------- |
| Full build (~40k chunks)      | ~2 min   |
| Nothing changed               | ~40ms    |
| One large session touched     | ~70ms    |
| Watcher reacting to an append | ~20-70ms |

Watch mode coalesces bursts: pi writes once per message, so events are batched
and reindexed after a two-second lull rather than per write.

If the index was written by an older version of `pss`, it is discarded and
rebuilt automatically -- everything in it is derived from the session files, so
nothing is lost but the rebuild time.

Search stays available during a build because queries run on a second, read-only
SQLite connection. WAL gives that connection a consistent snapshot while the
writer holds a transaction, so results reflect everything committed so far.

## Notes

- `-tags sqlite_fts5` is mandatory; the Makefile handles it.
- Only user and assistant prose is indexed. Tool output is excluded: it is most
  of the bytes on disk and matching it tends to surface a file that was read
  rather than a discussion that happened.
- Export delegates to the `session-transcript` skill when installed, which
  handles tool-output clipping and size budgeting, and falls back to a built-in
  renderer otherwise.
- See `docs/plans/` for the design and the measurements behind these choices
