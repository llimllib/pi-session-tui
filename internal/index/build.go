package index

import (
	"context"
	"database/sql"
	"fmt"
	"time"

	"github.com/llimllib/pi-session-search/internal/session"
)

// Progress reports indexing state to a caller (the TUI or the CLI).
type Progress struct {
	Total    int    // session files discovered
	Done     int    // files examined
	Indexed  int    // files parsed and written
	Skipped  int    // unchanged since last run
	Failed   int    // unparseable
	Chunks   int    // chunks written this run
	Current  string // file being worked on
	Finished bool
	Err      error
}

// BuildOptions configures a Build run.
type BuildOptions struct {
	Dir        string         // session directory
	ChunkChars int            // 0 uses session.MaxChunkChars
	Full       bool           // reindex everything, ignoring mtime/size
	OnProgress func(Progress) // optional, called as work proceeds
	Embedder   Embedder       // optional; nil means lexical-only
}

// Embedder turns chunk bodies into vectors. Defined here as an interface so
// that indexing does not depend on a particular embedding backend, and so a
// lexical-only build needs no embedding support at all.
type Embedder interface {
	// EmbedInto writes vectors for the given chunk rowids. Implementations may
	// batch. Called inside the indexing transaction.
	EmbedInto(ctx context.Context, tx *sql.Tx, chunkIDs []int64) error
	Name() string
	Dim() int
}

// Build indexes sessions incrementally.
//
// A session is reindexed when its (mtime, size) differ from what is stored.
// That is cheap and catches every real edit: pi appends to sessions, so any new
// message changes both. Files that vanished are removed from the index.
func Build(ctx context.Context, d *DB, opts BuildOptions) (Progress, error) {
	if opts.Dir == "" {
		opts.Dir = session.DefaultDir()
	}
	if opts.ChunkChars <= 0 {
		opts.ChunkChars = session.MaxChunkChars
	}

	report := func(p Progress) {
		if opts.OnProgress != nil {
			opts.OnProgress(p)
		}
	}

	// Refuse to mix vectors from different models in one index.
	if opts.Embedder != nil {
		if err := d.checkEmbedder(opts.Embedder, opts.Full); err != nil {
			return Progress{Err: err}, err
		}
	}

	files, err := session.Discover(opts.Dir)
	if err != nil {
		return Progress{Err: err}, fmt.Errorf("discover %s: %w", opts.Dir, err)
	}

	known, err := d.knownFiles()
	if err != nil {
		return Progress{Err: err}, err
	}

	p := Progress{Total: len(files)}
	seen := make(map[string]bool, len(files))

	for _, f := range files {
		if err := ctx.Err(); err != nil {
			return p, err
		}
		seen[f.Path] = true
		p.Done++
		p.Current = f.Path

		if !opts.Full {
			if prev, ok := known[f.Path]; ok &&
				prev.mtime == f.ModTime.UnixNano() && prev.size == f.Size {
				p.Skipped++
				report(p)
				continue
			}
		}

		s, err := session.Parse(f.Path)
		if err != nil {
			p.Failed++
			report(p)
			continue
		}

		n, err := d.upsertSession(ctx, s, opts)
		if err != nil {
			return p, fmt.Errorf("index %s: %w", f.Path, err)
		}
		p.Indexed++
		p.Chunks += n
		report(p)
	}

	// Drop sessions whose files are gone.
	for path := range known {
		if !seen[path] {
			if err := d.deleteByPath(path); err != nil {
				return p, err
			}
		}
	}

	if opts.Embedder != nil {
		if err := d.SetMeta(MetaEmbedModel, opts.Embedder.Name()); err != nil {
			return p, err
		}
		if err := d.SetMeta(MetaEmbedDim, fmt.Sprint(opts.Embedder.Dim())); err != nil {
			return p, err
		}
	}

	p.Finished = true
	p.Current = ""
	report(p)
	return p, nil
}

type fileState struct {
	mtime int64
	size  int64
}

func (d *DB) knownFiles() (map[string]fileState, error) {
	rows, err := d.sql.Query(`SELECT path, mtime, size FROM sessions`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]fileState{}
	for rows.Next() {
		var p string
		var st fileState
		if err := rows.Scan(&p, &st.mtime, &st.size); err != nil {
			return nil, err
		}
		out[p] = st
	}
	return out, rows.Err()
}

// upsertSession replaces a session and its chunks in one transaction, so a
// failure mid-write cannot leave a session with half its chunks.
func (d *DB) upsertSession(ctx context.Context, s *session.Session, opts BuildOptions) (int, error) {
	tx, err := d.sql.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()

	// A file may have been renamed, or an id reused; clear both keys.
	if err := deleteChunksTx(tx, s.ID); err != nil {
		return 0, err
	}
	if _, err := tx.Exec(`DELETE FROM sessions WHERE id = ? OR path = ?`, s.ID, s.Path); err != nil {
		return 0, err
	}

	if _, err := tx.Exec(`
		INSERT INTO sessions(id, path, cwd, project, started_at, mtime, size, n_msgs, preview)
		VALUES(?,?,?,?,?,?,?,?,?)`,
		s.ID, s.Path, s.CWD, s.Project(),
		s.StartedAt.UTC().Format(time.RFC3339),
		s.ModTime.UnixNano(), s.Size, len(s.Messages), s.Preview(200),
	); err != nil {
		return 0, err
	}

	chunks := s.Chunks(opts.ChunkChars)
	if len(chunks) == 0 {
		return 0, tx.Commit()
	}

	// Enforce the model's token limit before anything reaches the embedder.
	// sqlite-lembed segfaults on over-length input rather than erroring, so a
	// single dense JSON blob in a session would otherwise kill the whole index
	// build. Character-based chunking cannot predict this: 800 chars of prose is
	// 162 tokens, but 800 chars of dense punctuation is 802.
	//
	// Counting runs through tx, not the pooled *sql.DB: a query on a second
	// connection would block on the lock this transaction holds and deadlock.
	if tcf, ok := opts.Embedder.(interface {
		TokenCounterFor(*sql.Tx) session.TokenCounter
	}); ok {
		tc := tcf.TokenCounterFor(tx)
		var safe []session.TextBlock
		for _, c := range chunks {
			pieces, err := session.SplitToTokenLimit(tc, []string{c.Text}, session.MaxTokens)
			if err != nil {
				return 0, fmt.Errorf("token check: %w", err)
			}
			for _, p := range pieces {
				safe = append(safe, session.TextBlock{MsgIdx: c.MsgIdx, Role: c.Role, Text: p})
			}
		}
		chunks = safe
	}
	if len(chunks) == 0 {
		return 0, tx.Commit()
	}

	insChunk, err := tx.PrepareContext(ctx,
		`INSERT INTO chunks(session_id, msg_idx, role, body) VALUES(?,?,?,?)`)
	if err != nil {
		return 0, err
	}
	defer insChunk.Close()

	insFTS, err := tx.PrepareContext(ctx,
		`INSERT INTO chunks_fts(rowid, body) VALUES(?, ?)`)
	if err != nil {
		return 0, err
	}
	defer insFTS.Close()

	ids := make([]int64, 0, len(chunks))
	for _, c := range chunks {
		res, err := insChunk.ExecContext(ctx, s.ID, c.MsgIdx, c.Role, c.Text)
		if err != nil {
			return 0, err
		}
		id, err := res.LastInsertId()
		if err != nil {
			return 0, err
		}
		// External-content FTS5 requires explicit index maintenance.
		if _, err := insFTS.ExecContext(ctx, id, c.Text); err != nil {
			return 0, err
		}
		ids = append(ids, id)
	}

	if opts.Embedder != nil {
		if err := opts.Embedder.EmbedInto(ctx, tx, ids); err != nil {
			return 0, fmt.Errorf("embed: %w", err)
		}
	}

	return len(ids), tx.Commit()
}

// deleteChunksTx removes a session's chunks along with their FTS and vector
// rows.
//
// Neither chunks_fts (external-content) nor chunks_vec cascades from the chunks
// table, so both must be maintained by hand. A stale row in either produces
// search hits pointing at chunks that no longer exist.
func deleteChunksTx(tx *sql.Tx, sessionID string) error {
	rows, err := tx.Query(`SELECT id, body FROM chunks WHERE session_id = ?`, sessionID)
	if err != nil {
		return err
	}
	type row struct {
		id   int64
		body string
	}
	var all []row
	for rows.Next() {
		var r row
		if err := rows.Scan(&r.id, &r.body); err != nil {
			rows.Close()
			return err
		}
		all = append(all, r)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return err
	}
	if len(all) == 0 {
		return nil
	}

	// Present only when built with the semantic driver.
	hasVec := tableExistsTx(tx, "chunks_vec")

	for _, r := range all {
		if _, err := tx.Exec(`INSERT INTO chunks_fts(chunks_fts, rowid, body) VALUES('delete', ?, ?)`,
			r.id, r.body); err != nil {
			return err
		}
		if hasVec {
			if _, err := tx.Exec(`DELETE FROM chunks_vec WHERE rowid = ?`, r.id); err != nil {
				return err
			}
		}
	}
	_, err = tx.Exec(`DELETE FROM chunks WHERE session_id = ?`, sessionID)
	return err
}

func tableExistsTx(tx *sql.Tx, name string) bool {
	var n int
	if err := tx.QueryRow(
		`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?`, name).Scan(&n); err != nil {
		return false
	}
	return n > 0
}

func (d *DB) deleteByPath(path string) error {
	tx, err := d.sql.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	var id string
	err = tx.QueryRow(`SELECT id FROM sessions WHERE path = ?`, path).Scan(&id)
	if err == sql.ErrNoRows {
		return tx.Rollback()
	}
	if err != nil {
		return err
	}
	if err := deleteChunksTx(tx, id); err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM sessions WHERE id = ?`, id); err != nil {
		return err
	}
	return tx.Commit()
}

// checkEmbedder refuses to add vectors from one model to an index built with
// another. Cosine similarity between different models' vectors is meaningless,
// and the failure would be silent: plausible-looking but wrong rankings.
func (d *DB) checkEmbedder(e Embedder, full bool) error {
	return d.checkEmbedderName(e.Name(), full)
}

// checkEmbedderName holds the logic, separated so it can be tested without
// constructing a real embedding backend.
func (d *DB) checkEmbedderName(name string, full bool) error {
	prev, err := d.Meta(MetaEmbedModel)
	if err != nil {
		return err
	}
	if prev == "" || full || prev == name {
		return nil
	}
	return fmt.Errorf("index was built with model %q, now using %q: rebuild with --full", prev, name)
}
