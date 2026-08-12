package session

import "strings"

// MaxChunkChars is the chunking limit, in characters.
//
// all-MiniLM-L6-v2 has a 512-token context. Exceeding it is a hard failure, not
// a soft degradation: during prototyping a single 514-token line aborted an
// entire embedding run with
//
//	number of tokens in input line (514) exceeds batch size (512)
//
// At roughly 4 characters per token, 800 characters is about 200 tokens, which
// leaves comfortable margin for text that tokenizes badly (code, JSON, long
// identifiers, CJK). Measured against real sessions, 500 prose blocks produced
// 560 chunks, so most blocks pass through whole.
const MaxChunkChars = 800

// Chunk splits text into pieces of at most MaxChunkChars, preferring word
// boundaries. A single word longer than the limit is split at the limit, since
// leaving it whole would risk the context overflow this function exists to
// prevent.
//
// Input is assumed whitespace-collapsed (see collapse); Prose does that.
func Chunk(text string, limit int) []string {
	if limit <= 0 {
		limit = MaxChunkChars
	}
	if text == "" {
		return nil
	}
	if len(text) <= limit {
		return []string{text}
	}

	var out []string
	var b strings.Builder

	flush := func() {
		if b.Len() > 0 {
			out = append(out, b.String())
			b.Reset()
		}
	}

	for _, w := range strings.Fields(text) {
		// A word that cannot fit on its own line: hard-split it.
		for len(w) > limit {
			flush()
			out = append(out, w[:limit])
			w = w[limit:]
		}
		switch {
		case b.Len() == 0:
			b.WriteString(w)
		case b.Len()+1+len(w) <= limit:
			b.WriteByte(' ')
			b.WriteString(w)
		default:
			flush()
			b.WriteString(w)
		}
	}
	flush()
	return out
}

// Chunks expands a session's prose into embeddable units, preserving the
// message index and role of each source block.
func (s *Session) Chunks(limit int) []TextBlock {
	var out []TextBlock
	for _, p := range s.Prose() {
		for _, c := range Chunk(p.Text, limit) {
			out = append(out, TextBlock{MsgIdx: p.MsgIdx, Role: p.Role, Text: c})
		}
	}
	return out
}
