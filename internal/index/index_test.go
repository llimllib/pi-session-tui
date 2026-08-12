package index

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const hdr = `{"type":"session","version":3,"id":"%s","timestamp":"2026-03-31T12:26:01.076Z","cwd":"/Users/me/code/%s"}`

// writeCorpus creates a session directory with one file per spec entry.
func writeCorpus(t *testing.T, specs map[string][]string) string {
	t.Helper()
	dir := t.TempDir()
	sub := filepath.Join(dir, "--Users-me-code-proj--")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	for id, msgs := range specs {
		lines := []string{strings.Replace(strings.Replace(hdr, "%s", id, 1), "%s", "proj", 1)}
		lines = append(lines, msgs...)
		p := filepath.Join(sub, id+".jsonl")
		if err := os.WriteFile(p, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func userMsg(text string) string {
	return `{"type":"message","message":{"role":"user","content":[{"type":"text","text":"` + text + `"}]}}`
}

func openTest(t *testing.T) *DB {
	t.Helper()
	if err := CheckFTS5(); err != nil {
		t.Fatalf("build lacks FTS5 (use -tags sqlite_fts5): %v", err)
	}
	db, err := Open(filepath.Join(t.TempDir(), "i.db"), DriverName)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func TestBuildAndStats(t *testing.T) {
	dir := writeCorpus(t, map[string][]string{
		"s1": {userMsg("how do I center a div"), userMsg("use flexbox")},
		"s2": {userMsg("the database deadlocked during deploy")},
	})
	db := openTest(t)

	p, err := Build(context.Background(), db, BuildOptions{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if p.Indexed != 2 || p.Failed != 0 {
		t.Errorf("indexed=%d failed=%d, want 2/0", p.Indexed, p.Failed)
	}
	if !p.Finished {
		t.Error("progress not marked finished")
	}

	st, err := db.Stats()
	if err != nil {
		t.Fatal(err)
	}
	if st.Sessions != 2 {
		t.Errorf("sessions = %d, want 2", st.Sessions)
	}
	if st.Chunks != 3 {
		t.Errorf("chunks = %d, want 3", st.Chunks)
	}
}

// The second run must do no work when nothing changed. This is what keeps
// reindexing cheap enough to run on every launch.
func TestBuildIncremental(t *testing.T) {
	dir := writeCorpus(t, map[string][]string{"s1": {userMsg("hello world")}})
	db := openTest(t)
	ctx := context.Background()

	if _, err := Build(ctx, db, BuildOptions{Dir: dir}); err != nil {
		t.Fatal(err)
	}
	p, err := Build(ctx, db, BuildOptions{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if p.Skipped != 1 || p.Indexed != 0 {
		t.Errorf("second run: skipped=%d indexed=%d, want 1/0", p.Skipped, p.Indexed)
	}

	// --full ignores mtime and reindexes anyway.
	p, err = Build(ctx, db, BuildOptions{Dir: dir, Full: true})
	if err != nil {
		t.Fatal(err)
	}
	if p.Indexed != 1 || p.Skipped != 0 {
		t.Errorf("full run: indexed=%d skipped=%d, want 1/0", p.Indexed, p.Skipped)
	}
}

// Appending to a session must update it, not duplicate it.
func TestBuildDetectsChange(t *testing.T) {
	dir := writeCorpus(t, map[string][]string{"s1": {userMsg("first message")}})
	db := openTest(t)
	ctx := context.Background()

	if _, err := Build(ctx, db, BuildOptions{Dir: dir}); err != nil {
		t.Fatal(err)
	}

	p := filepath.Join(dir, "--Users-me-code-proj--", "s1.jsonl")
	f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	f.WriteString(userMsg("second message") + "\n")
	f.Close()
	// Ensure mtime differs even on coarse-grained filesystems.
	future := time.Now().Add(2 * time.Second)
	os.Chtimes(p, future, future)

	if _, err := Build(ctx, db, BuildOptions{Dir: dir}); err != nil {
		t.Fatal(err)
	}
	st, _ := db.Stats()
	if st.Sessions != 1 {
		t.Errorf("sessions = %d, want 1 (updated, not duplicated)", st.Sessions)
	}
	if st.Chunks != 2 {
		t.Errorf("chunks = %d, want 2", st.Chunks)
	}
}

// A deleted session file must leave no trace, including in the FTS index.
func TestBuildRemovesDeleted(t *testing.T) {
	dir := writeCorpus(t, map[string][]string{
		"s1": {userMsg("keep this one")},
		"s2": {userMsg("delete this unique_marker_xyz")},
	})
	db := openTest(t)
	ctx := context.Background()

	if _, err := Build(ctx, db, BuildOptions{Dir: dir}); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir, "--Users-me-code-proj--", "s2.jsonl")); err != nil {
		t.Fatal(err)
	}
	if _, err := Build(ctx, db, BuildOptions{Dir: dir}); err != nil {
		t.Fatal(err)
	}

	st, _ := db.Stats()
	if st.Sessions != 1 || st.Chunks != 1 {
		t.Errorf("sessions=%d chunks=%d, want 1/1", st.Sessions, st.Chunks)
	}

	// External-content FTS5 needs explicit deletion; a stale row here would
	// produce search hits pointing at chunks that no longer exist.
	var n int
	err := db.SQL().QueryRow(
		`SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '"unique_marker_xyz"'`).Scan(&n)
	if err != nil {
		t.Fatal(err)
	}
	if n != 0 {
		t.Errorf("FTS index still has %d row(s) for the deleted session", n)
	}
}

// Reindexing must not leave duplicate FTS rows behind.
func TestFTSStaysConsistent(t *testing.T) {
	dir := writeCorpus(t, map[string][]string{"s1": {userMsg("consistency marker_abc")}})
	db := openTest(t)
	ctx := context.Background()

	for i := 0; i < 3; i++ {
		if _, err := Build(ctx, db, BuildOptions{Dir: dir, Full: true}); err != nil {
			t.Fatal(err)
		}
	}
	var n int
	if err := db.SQL().QueryRow(
		`SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '"marker_abc"'`).Scan(&n); err != nil {
		t.Fatal(err)
	}
	if n != 1 {
		t.Errorf("after 3 full rebuilds, FTS has %d rows for one chunk, want 1", n)
	}
}

func TestMeta(t *testing.T) {
	db := openTest(t)
	if v, err := db.Meta("nope"); err != nil || v != "" {
		t.Errorf("missing key: got %q, %v", v, err)
	}
	if err := db.SetMeta("k", "v1"); err != nil {
		t.Fatal(err)
	}
	if err := db.SetMeta("k", "v2"); err != nil {
		t.Fatal(err)
	}
	if v, _ := db.Meta("k"); v != "v2" {
		t.Errorf("meta = %q, want v2 (upsert)", v)
	}
	if v, _ := db.Meta(MetaSchemaVersion); v != "1" {
		t.Errorf("schema_version = %q, want 1", v)
	}
}

// Mixing vectors from two models is silently wrong, so it must be refused.
func TestEmbedderMismatchRefused(t *testing.T) {
	db := openTest(t)
	if err := db.SetMeta(MetaEmbedModel, "model-a"); err != nil {
		t.Fatal(err)
	}
	if err := db.checkEmbedderName("model-b", false); err == nil {
		t.Error("expected refusal when switching models without --full")
	}
	if err := db.checkEmbedderName("model-b", true); err != nil {
		t.Errorf("--full should permit a model change: %v", err)
	}
	if err := db.checkEmbedderName("model-a", false); err != nil {
		t.Errorf("same model should be permitted: %v", err)
	}
}

// An index with no recorded model accepts any model.
func TestEmbedderFirstUse(t *testing.T) {
	db := openTest(t)
	if err := db.checkEmbedderName("anything", false); err != nil {
		t.Errorf("fresh index should accept any model: %v", err)
	}
}

func TestSchemaVersionMismatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "i.db")
	db, err := Open(path, DriverName)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.SetMeta(MetaSchemaVersion, "999"); err != nil {
		t.Fatal(err)
	}
	db.Close()

	if _, err := Open(path, DriverName); err == nil {
		t.Error("expected Open to refuse an index from a different schema version")
	}
}
