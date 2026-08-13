package search

import (
	"context"
	"database/sql"
	"sort"
	"strings"
)

// SessionResult is a search hit rolled up to the session that contains it.
type SessionResult struct {
	SessionID string
	Project   string
	CWD       string
	Path      string
	StartedAt string
	Preview   string
	NumMsgs   int

	Score     float64
	NumChunks int // matching chunks in this session
	BestChunk ChunkID
	BestText  string         // the matching chunk, for display
	Ranks     map[string]int // per-ranker position of BestChunk
}

// Date returns the session start date as YYYY-MM-DD.
func (r SessionResult) Date() string {
	if len(r.StartedAt) >= 10 {
		return r.StartedAt[:10]
	}
	return r.StartedAt
}

// SearchSessions runs a query and returns results grouped by session.
//
// A session's score is the best score among its chunks rather than the sum: a
// session that discusses the topic once, well, should outrank one that mentions
// it three times in passing. Chunk count is reported separately and breaks ties.
func (e *Engine) SearchSessions(ctx context.Context, db *sql.DB, q Query, limit int) ([]SessionResult, error) {
	if db == nil {
		return nil, nil
	}
	hits, err := e.Search(ctx, q)
	if err != nil {
		return nil, err
	}
	if len(hits) == 0 {
		return nil, nil
	}

	byChunk := make(map[ChunkID]Scored, len(hits))
	args := make([]any, 0, len(hits))
	for _, h := range hits {
		byChunk[h.ID] = h
		args = append(args, int64(h.ID))
	}

	rows, err := db.QueryContext(ctx, `
		SELECT c.id, c.body, s.id, s.project, s.cwd, s.path, s.started_at, s.preview, s.n_msgs
		FROM chunks c JOIN sessions s ON s.id = c.session_id
		WHERE c.id IN (`+placeholders(len(args))+`)`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	bySession := map[string]*SessionResult{}
	for rows.Next() {
		var (
			chunkID ChunkID
			body    string
			r       SessionResult
		)
		if err := rows.Scan(&chunkID, &body, &r.SessionID, &r.Project, &r.CWD,
			&r.Path, &r.StartedAt, &r.Preview, &r.NumMsgs); err != nil {
			return nil, err
		}
		cur, ok := bySession[r.SessionID]
		if !ok {
			cp := r
			cur = &cp
			bySession[r.SessionID] = cur
		}
		cur.NumChunks++
		if sc := byChunk[chunkID]; sc.Score > cur.Score {
			cur.Score = sc.Score
			cur.BestChunk = chunkID
			cur.BestText = body
			cur.Ranks = sc.Ranks
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := make([]SessionResult, 0, len(bySession))
	for _, r := range bySession {
		out = append(out, *r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		if out[i].NumChunks != out[j].NumChunks {
			return out[i].NumChunks > out[j].NumChunks
		}
		return out[i].SessionID < out[j].SessionID
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func placeholders(n int) string {
	if n == 0 {
		return "NULL"
	}
	return strings.TrimSuffix(strings.Repeat("?,", n), ",")
}

// Context returns messages surrounding a chunk, so a hit can be read in place
// rather than only as an isolated excerpt.
type ContextMessage struct {
	Role    string
	Text    string
	IsMatch bool
}

// ChunkContext returns the matching chunk plus up to n neighbouring chunks from
// the same session on either side.
func ChunkContext(ctx context.Context, db *sql.DB, id ChunkID, n int) ([]ContextMessage, error) {
	var sessionID string
	var msgIdx int
	err := db.QueryRowContext(ctx,
		`SELECT session_id, msg_idx FROM chunks WHERE id = ?`, id).Scan(&sessionID, &msgIdx)
	if err != nil {
		return nil, err
	}

	rows, err := db.QueryContext(ctx, `
		SELECT id, role, body FROM chunks
		WHERE session_id = ? AND msg_idx BETWEEN ? AND ?
		ORDER BY msg_idx, id`, sessionID, msgIdx-n, msgIdx+n)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []ContextMessage
	for rows.Next() {
		var cid ChunkID
		var role, body string
		if err := rows.Scan(&cid, &role, &body); err != nil {
			return nil, err
		}
		out = append(out, ContextMessage{Role: role, Text: body, IsMatch: cid == id})
	}
	return out, rows.Err()
}
