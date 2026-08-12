// Command pss searches pi agent sessions.
//
// Milestone 1: parse and report. No index or TUI yet, so parsing can be
// verified against the real corpus from the command line.
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/llimllib/pi-session-search/internal/session"
)

func main() {
	dir := flag.String("dir", session.DefaultDir(), "session directory")
	stats := flag.Bool("stats", false, "parse every session and report corpus statistics")
	limit := flag.Int("limit", 0, "parse at most N sessions (0 = all)")
	verbose := flag.Bool("v", false, "report per-file parse problems")
	flag.Parse()

	if !*stats {
		fmt.Fprintln(os.Stderr, "usage: pss --stats [--dir D] [--limit N] [-v]")
		os.Exit(2)
	}
	if err := runStats(*dir, *limit, *verbose); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func runStats(dir string, limit int, verbose bool) error {
	t0 := time.Now()
	files, err := session.Discover(dir)
	if err != nil {
		return err
	}
	if limit > 0 && limit < len(files) {
		files = files[:limit]
	}
	fmt.Printf("discovered %d session files in %v\n", len(files), time.Since(t0).Round(time.Millisecond))

	var (
		ok, failed, skippedLines int
		msgs, proseBlocks        int
		chunks                   int
		proseBytes               int64
		maxChunk                 int
		projects                 = map[string]int{}
		oldest, newest           time.Time
	)

	t1 := time.Now()
	for _, f := range files {
		s, err := session.Parse(f.Path)
		if err != nil {
			failed++
			if verbose {
				fmt.Printf("  FAIL %s: %v\n", f.Path, err)
			}
			continue
		}
		ok++
		skippedLines += s.SkippedLines
		if verbose && s.SkippedLines > 0 {
			fmt.Printf("  skipped %d line(s) in %s\n", s.SkippedLines, f.Path)
		}
		msgs += len(s.Messages)
		projects[s.Project()]++

		for _, p := range s.Prose() {
			proseBlocks++
			proseBytes += int64(len(p.Text))
		}
		for _, c := range s.Chunks(session.MaxChunkChars) {
			chunks++
			if len(c.Text) > maxChunk {
				maxChunk = len(c.Text)
			}
		}
		if !s.StartedAt.IsZero() {
			if oldest.IsZero() || s.StartedAt.Before(oldest) {
				oldest = s.StartedAt
			}
			if s.StartedAt.After(newest) {
				newest = s.StartedAt
			}
		}
	}
	elapsed := time.Since(t1)

	fmt.Printf("\nparsed        %d ok, %d failed in %v\n", ok, failed, elapsed.Round(time.Millisecond))
	fmt.Printf("skipped lines %d (partial writes are expected)\n", skippedLines)
	fmt.Printf("messages      %d\n", msgs)
	fmt.Printf("prose blocks  %d (%.1f MB)\n", proseBlocks, float64(proseBytes)/1e6)
	fmt.Printf("chunks        %d (max %d chars, limit %d)\n", chunks, maxChunk, session.MaxChunkChars)
	fmt.Printf("projects      %d\n", len(projects))
	if !oldest.IsZero() {
		fmt.Printf("date range    %s .. %s\n", oldest.Format("2006-01-02"), newest.Format("2006-01-02"))
	}
	if maxChunk > session.MaxChunkChars {
		return fmt.Errorf("chunk of %d chars exceeds limit %d", maxChunk, session.MaxChunkChars)
	}

	type kv struct {
		name string
		n    int
	}
	top := make([]kv, 0, len(projects))
	for k, v := range projects {
		top = append(top, kv{k, v})
	}
	sort.Slice(top, func(i, j int) bool {
		if top[i].n != top[j].n {
			return top[i].n > top[j].n
		}
		return top[i].name < top[j].name
	})
	fmt.Println("\ntop projects:")
	for _, e := range top[:min(10, len(top))] {
		fmt.Printf("  %4d  %s\n", e.n, e.name)
	}
	return nil
}
