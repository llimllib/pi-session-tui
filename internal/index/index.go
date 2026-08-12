// Package index builds and queries the SQLite search index.
//
// One file holds everything: session metadata, chunk text, an FTS5 index for
// lexical search, and (added in a later milestone) a sqlite-vec table for
// semantic search. Keeping them in one database means a chunk's text, its
// keyword index, and its vector cannot drift apart.
package index

import (
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/llimllib/pi-session-search/internal/session"
)

// SchemaVersion is bumped whenever the layout changes in a way that makes an
// existing index unusable. Open refuses to use a database written by a
// different version rather than failing in confusing ways later.
const SchemaVersion = 2

// Meta keys. The embedding model and chunk size are recorded because an index
// built with different values is silently wrong: vectors from two models are
// not comparable, and changing chunk size changes what a match means.
const (
	MetaSchemaVersion = "schema_version"
	MetaChunkChars    = "chunk_chars"
	MetaEmbedModel    = "embed_model"
	MetaEmbedDim      = "embed_dim"
)

const schema = `
CREATE TABLE IF NOT EXISTS sessions (
  id          TEXT PRIMARY KEY,
  path        TEXT NOT NULL UNIQUE,
  cwd         TEXT NOT NULL,
  project     TEXT NOT NULL,
  started_at  TEXT NOT NULL,
  mtime       INTEGER NOT NULL,
  size        INTEGER NOT NULL,
  n_msgs      INTEGER NOT NULL,
  preview     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_project ON sessions(project);
CREATE INDEX IF NOT EXISTS sessions_started ON sessions(started_at);

-- AUTOINCREMENT is required, not cosmetic. A plain INTEGER PRIMARY KEY reuses
-- rowids freed by DELETE, and chunks_vec is keyed by chunk id. Incremental
-- reindexing keeps unchanged chunks and inserts only new ones, so a recycled id
-- would collide with a surviving vector: "UNIQUE constraint failed on
-- chunks_vec primary key". AUTOINCREMENT guarantees ids are never reused.
CREATE TABLE IF NOT EXISTS chunks (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  msg_idx     INTEGER NOT NULL,
  role        TEXT NOT NULL,
  body        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_session ON chunks(session_id);

-- External-content FTS5: indexes chunks.body without storing a second copy.
-- porter stemming matches search/searching/searches. It will never match
-- "query" to "search"; that is what the semantic ranker is for.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  body,
  content='chunks',
  content_rowid='id',
  tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
`

// DB is an open search index.
type DB struct {
	sql  *sql.DB
	path string
}

// DefaultPath is where the index lives.
func DefaultPath() string {
	if dir, err := os.UserCacheDir(); err == nil {
		return filepath.Join(dir, "pi-session-search", "index.db")
	}
	return "pss-index.db"
}

// Open opens or creates the index at path.
//
// The driver name is a parameter so that a later milestone can register a
// driver with the sqlite-vec extension attached without this package importing
// CGO bindings that lexical-only use does not need.
func Open(path, driver string) (*DB, error) {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
	}

	// WAL keeps reads working while indexing writes, so the TUI can search a
	// partially built index. busy_timeout avoids spurious SQLITE_BUSY.
	dsn := path + "?_journal_mode=WAL&_busy_timeout=5000&_foreign_keys=on"
	sdb, err := sql.Open(driver, dsn)
	if err != nil {
		return nil, err
	}
	if err := sdb.Ping(); err != nil {
		sdb.Close()
		return nil, fmt.Errorf("open %s: %w", path, err)
	}

	db := &DB{sql: sdb, path: path}
	if err := db.init(); err != nil {
		sdb.Close()
		return nil, err
	}
	return db, nil
}

func (d *DB) init() error {
	if _, err := d.sql.Exec(schema); err != nil {
		return fmt.Errorf("create schema: %w", err)
	}

	got, err := d.Meta(MetaSchemaVersion)
	if err != nil {
		return err
	}
	switch got {
	case "":
		if err := d.SetMeta(MetaSchemaVersion, strconv.Itoa(SchemaVersion)); err != nil {
			return err
		}
		return d.SetMeta(MetaChunkChars, strconv.Itoa(session.MaxChunkChars))
	case strconv.Itoa(SchemaVersion):
		return nil
	default:
		return fmt.Errorf("index at %s has schema version %s, this build expects %d: delete it and reindex",
			d.path, got, SchemaVersion)
	}
}

// Close closes the database.
func (d *DB) Close() error { return d.sql.Close() }

// SQL exposes the underlying handle for packages that need it.
func (d *DB) SQL() *sql.DB { return d.sql }

// Path returns the index file path.
func (d *DB) Path() string { return d.path }

// Meta reads a metadata value, returning "" when absent.
func (d *DB) Meta(key string) (string, error) {
	var v string
	err := d.sql.QueryRow(`SELECT value FROM meta WHERE key = ?`, key).Scan(&v)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return v, err
}

// SetMeta writes a metadata value.
func (d *DB) SetMeta(key, value string) error {
	_, err := d.sql.Exec(
		`INSERT INTO meta(key, value) VALUES(?, ?)
		 ON CONFLICT(key) DO UPDATE SET value = excluded.value`, key, value)
	return err
}

// EnsureVectorTable creates the sqlite-vec table for embeddings.
//
// Separate from the base schema because vec0 is only available when the
// semantic driver is in use. A lexical-only build must not fail to open an
// index just because it cannot create this table.
func (d *DB) EnsureVectorTable(dim int) error {
	_, err := d.sql.Exec(fmt.Sprintf(
		`CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[%d])`, dim))
	if err != nil {
		return fmt.Errorf("create vector table: %w", err)
	}
	return nil
}

// HasVectors reports whether the index contains embeddings, so callers can tell
// an un-embedded index from a missing model and give a useful message.
func (d *DB) HasVectors() (bool, error) {
	var n int
	err := d.sql.QueryRow(
		`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='chunks_vec'`).Scan(&n)
	if err != nil || n == 0 {
		return false, err
	}
	if err := d.sql.QueryRow(`SELECT COUNT(*) FROM chunks_vec`).Scan(&n); err != nil {
		return false, nil // table exists but is unreadable without the extension
	}
	return n > 0, nil
}

// Stats summarizes index contents.
type Stats struct {
	Sessions int
	Chunks   int
	Projects int
	Vectors  int
}

// Stats reads current counts. Vectors is -1 when the vector table is not
// readable, which distinguishes "no semantic index" from "zero chunks".
func (d *DB) Stats() (Stats, error) {
	var s Stats
	err := d.sql.QueryRow(`
		SELECT (SELECT COUNT(*) FROM sessions),
		       (SELECT COUNT(*) FROM chunks),
		       (SELECT COUNT(DISTINCT project) FROM sessions)`).
		Scan(&s.Sessions, &s.Chunks, &s.Projects)
	if err != nil {
		return s, err
	}
	s.Vectors = -1
	if err := d.sql.QueryRow(`SELECT COUNT(*) FROM chunks_vec`).Scan(&s.Vectors); err != nil {
		s.Vectors = -1
	}
	return s, nil
}
