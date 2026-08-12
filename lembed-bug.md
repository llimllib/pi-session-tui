# Bug report: `lembed()` aborts the process on invalid UTF-8 input

**Repository:** https://github.com/asg017/sqlite-lembed

> **Before filing:** I checked existing issues and PRs. The over-length crash I
> also hit is already covered by #7 / #20 / PR #21 and by the `landrix` fork
> (#24), so it is **not** re-reported here — only summarized at the end for
> context. The UTF-8 crash below appears to be new: no issue or PR mentions it,
> and it is still present in the maintained fork.

---

## Summary

`lembed()` terminates the host process with `SIGABRT` when given text that is not
valid UTF-8. A `std::invalid_argument` thrown inside llama.cpp escapes the
extension, which is C and has no handler, so `std::terminate` is called.

Because `sqlite-lembed` runs in-process, the caller cannot recover, retry, or
skip the offending row. One bad value destroys the entire job, with no indication
of which row was responsible.

## Environment

| | |
|---|---|
| sqlite-lembed | `v0.0.1-alpha.8`, prebuilt `loadable-macos-aarch64` |
| `lembed0.dylib` sha256 | `af84d62dd1ca9ea9f935cbeac04f315c85fd0cc7df40f6a0e92b5286ff03d969` |
| Model | `all-MiniLM-L6-v2` Q8_0 GGUF (384 dims, 512-token context) |
| Model sha256 | `e5ec722e8c82dc4ffaf965175ca472f5da3f97b695590b5b0780bdbfa29bcaf3` |
| OS | macOS 26.6.1, arm64 (Apple Silicon) |
| SQLite | 3.53.1 (system, via Python 3.14 `sqlite3`) |

Also reviewed against `landrix/sqlite-lembed` @ `6e8a83c` (2026-06-19), which
uses current llama.cpp — the relevant code path is unchanged there, so this
almost certainly still applies. I have not run the fork's binary.

## Reproduction

Pure Python, no third-party packages. I originally hit this from Go via
`mattn/go-sqlite3`, but the language is irrelevant; the crash is inside the
extension.

```python
import sqlite3, os

EXT   = os.path.expanduser("~/path/to/lembed0.dylib")
MODEL = os.path.expanduser("~/path/to/all-MiniLM-L6-v2.Q8_0.gguf")

db = sqlite3.connect(":memory:")
db.enable_load_extension(True)
db.load_extension(EXT)
db.execute(
    "INSERT INTO temp.lembed_models(name, model) SELECT 'm', lembed_model_from_file(?)",
    (MODEL,),
)

bad = b"hello \xff\xfe world"      # invalid UTF-8 byte sequence
db.execute("SELECT lembed('m', CAST(? AS TEXT))", (bad,)).fetchone()
print("embedded OK")               # never reached
```

### Observed

```
libc++abi: terminating due to uncaught exception of type std::invalid_argument:
    failed to convert utf8 to codepoint
Abort trap: 6
$ echo $?
134
```

### Expected

`SQLITE_ERROR` with a message such as `input is not valid UTF-8`, leaving the
process alive so the caller can skip the row.

## Cause

llama.cpp's UTF-8 decoding throws `std::invalid_argument` on malformed byte
sequences. `sqlite-lembed.c` is C with no `try`/`catch`, and the SQLite function
callbacks are not `noexcept`-guarded, so the exception unwinds out of the
extension and terminates the process.

Confirmed absent from both upstream and the fork:

```console
$ grep -in "utf8\|try {\|catch" sqlite-lembed.c
882:#define DEFAULT_FLAGS (SQLITE_UTF8 | SQLITE_INNOCUOUS | SQLITE_DETERMINISTIC)
```

The only match is an unrelated flag constant. There is no validation and no
handler on any path into `tokenize()`.

## Suggested fix

Two options, not mutually exclusive:

1. **Validate before tokenizing.** Reject non-well-formed UTF-8 with
   `sqlite3_result_error()`. Keeps the extension in C; roughly ten lines.
2. **Catch at the boundary.** Compile the entry points as C++ (or add a small
   C++ shim) and wrap `tokenize()` / `embed_single()`:

   ```cpp
   try {
       // existing body
   } catch (const std::exception &e) {
       *out_error = sqlite3_mprintf("embedding failed: %s", e.what());
       return SQLITE_ERROR;
   }
   ```

Option 2 is more robust, since it also contains any *other* throwing path in
llama.cpp — this is unlikely to be the only one. Option 1 gives a clearer error
message for the common case. Doing both would be ideal.

The `landrix` fork already added an `out_error` parameter to `embed_single()`
for the over-length case, so the plumbing for a good error message exists; this
would slot into the same mechanism.

## How this arises in practice

No deliberately malformed data is required. Any caller that slices text by
**byte** offset — the obvious way to cut input down to fit a context window —
will eventually split a multi-byte character and hand `lembed()` invalid UTF-8
derived from input that was perfectly valid.

That was my own bug. It only showed up on multi-byte content (CJK, emoji,
box-drawing characters), so it survived my unit tests and first appeared as an
unexplained abort partway through a 40,000-row indexing job. A returned error
would have made it a one-line fix instead of a debugging session.

Note the interaction with the over-length crash: the recommended workaround for
that is to pre-split long input, and byte-oriented splitting is exactly what
triggers this bug. The two failure modes feed each other.

## Related: the over-length crash (already reported)

I independently hit the 512-token overflow before finding the existing reports.
Recording my measurements here only in case the precise boundary is useful for a
regression test — **this needs no new issue**, it is #7 / #20, fixed by PR #21
and in the `landrix` fork.

The boundary is exact, with `all-MiniLM-L6-v2` (512-token context):

| Input | Tokens | Result |
|---|---|---|
| `'{"k":"v"},' * 51` (510 chars) | 512 | embeds fine |
| `'{"k":"v"},' * 52` (520 chars) | 522 | `SIGSEGV` (exit 139), silent — empty stderr |

One point that may be worth adding to the docs regardless: a **character** limit
cannot prevent this, because token density varies about 5x with content.
Measured with `lembed_tokenize_json` on this model:

| Input | Chars | Tokens | Chars/token |
|---|---|---|---|
| English prose | 800 | 162 | 4.9 |
| Dense JSON (`{"k":"v"},` repeated) | 800 | 802 | 1.0 |
| Dense punctuation (`{` repeated) | 800 | 802 | 1.0 |
| CJK (`日` repeated) | 1200 | 402 | 3.0 |

A limit that is safe for prose is 5x over the token limit for JSON. Usefully,
`lembed_tokenize_json()` does **not** crash on over-length input, so callers can
count tokens first and split accordingly. That is the workaround I adopted, and
it is worth documenting for anyone on the current release.

---

## Aside: thanks, and a note on the fork

This is a genuinely useful project — being able to embed in SQL alongside
`sqlite-vec` made my indexing pipeline dramatically simpler than shelling out to
`llama.cpp`. Vectors match the `llama.cpp` CLI to cosine **0.999854**, so the
implementation is clearly correct.

Also, in case it is helpful: #24 offers a maintained fork with PRs #19 and #21
already merged, and #21 looks like a clean fix for the over-length crash
(dynamic batch sizing, bounds check, plus the `tokens` leak in `embed_single`).
Merging it would remove the sharpest edge for new users. I would be glad to test
patches for either bug.
