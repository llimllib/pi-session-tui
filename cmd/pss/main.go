// Command pss searches pi agent sessions.
//
// Milestones 1-2: parse sessions, build a SQLite index, and search it
// lexically. Everything is exercised from the command line before a TUI
// exists, so failures are debuggable outside a render loop.
package main

import (
	"context"
	"database/sql"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/llimllib/pi-session-search/internal/embed"
	"github.com/llimllib/pi-session-search/internal/export"
	"github.com/llimllib/pi-session-search/internal/index"
	"github.com/llimllib/pi-session-search/internal/search"
	"github.com/llimllib/pi-session-search/internal/session"
	"github.com/llimllib/pi-session-search/internal/tui"
)

// Version is the release version. Overridable at build time with
//
//	go build -ldflags "-X main.Version=$(git describe --tags)"
//
// so a development build can identify itself without editing source.
var Version = "0.1"

func main() {
	var (
		dir      = flag.String("dir", session.DefaultDir(), "session directory")
		dbPath   = flag.String("db", index.DefaultPath(), "index database path")
		doStats  = flag.Bool("stats", false, "parse sessions and report corpus statistics")
		doIndex  = flag.Bool("index", false, "build or update the index")
		full     = flag.Bool("full", false, "with --index, reindex every session")
		query    = flag.String("search", "", "search the index")
		project  = flag.String("project", "", "restrict search to a project")
		since    = flag.String("since", "", "restrict search to sessions on or after this date (YYYY-MM-DD)")
		limit    = flag.Int("n", 10, "number of results")
		showRank = flag.Bool("debug", false, "show per-ranker positions and fused scores")
		limitN   = flag.Int("limit", 0, "with --stats, parse at most N sessions")
		verbose  = flag.Bool("v", false, "report per-file parse problems")
		lexOnly  = flag.Bool("lexical", false, "disable semantic ranking")
		semOnly  = flag.Bool("semantic", false, "disable lexical ranking")
		rrfK     = flag.Float64("rrf-k", 60, "RRF damping constant: smaller favors top ranks")
		wSem     = flag.Float64("w-semantic", 1, "weight for the semantic ranker")
		wLex     = flag.Float64("w-lexical", 1, "weight for the lexical ranker")
		doExport = flag.String("export", "", "export a session file to Markdown and exit")
		doWatch  = flag.Bool("watch", false, "with --index, keep running and reindex as sessions change")
		noWatch  = flag.Bool("no-watch", false, "in the TUI, do not watch for session changes")
		doInfo   = flag.Bool("info", false, "print version, file locations, and index status")
		doVer    = flag.Bool("version", false, "print the version and exit")
	)
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "pss - search pi agent sessions")
		fmt.Fprintln(os.Stderr, "\nusage:")
		fmt.Fprintln(os.Stderr, "  pss                                interactive search (default)")
		fmt.Fprintln(os.Stderr, "  pss --index [--full] [--lexical]   build or update the index")
		fmt.Fprintln(os.Stderr, "  pss --index --watch                index, then follow changes")
		fmt.Fprintln(os.Stderr, "  pss --search QUERY [-n N] [--debug]")
		fmt.Fprintln(os.Stderr, "  pss --export SESSION.jsonl         render one session to Markdown")
		fmt.Fprintln(os.Stderr, "  pss --stats                        corpus statistics")
		fmt.Fprintln(os.Stderr, "  pss --info                         paths, config, and index status")
		fmt.Fprintln(os.Stderr, "  pss --version")
		fmt.Fprintln(os.Stderr, "\nflags:")
		flag.PrintDefaults()
	}
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	var err error
	switch {
	case *doVer:
		fmt.Printf("pss %s\n", Version)
	case *doInfo:
		err = runInfo(*dir, *dbPath)
	case *doStats:
		err = runStats(*dir, *limitN, *verbose)
	case *doIndex:
		err = runIndex(ctx, *dir, *dbPath, *full, *lexOnly, *doWatch)
	case *query != "":
		fusion := search.DefaultFusion()
		fusion.K = *rrfK
		fusion.Weights = map[string]float64{"semantic": *wSem, "lexical": *wLex}
		if *lexOnly {
			fusion.Weights["semantic"] = 0
		}
		if *semOnly {
			fusion.Weights["lexical"] = 0
		}
		err = runSearch(ctx, *dbPath, search.Query{
			Text: *query, Project: *project, Since: *since,
		}, *limit, *showRank, fusion)
	case *doExport != "":
		err = runExport(ctx, *doExport)
	default:
		// No subcommand: run the interactive UI.
		fusion := search.DefaultFusion()
		fusion.K = *rrfK
		fusion.Weights = map[string]float64{"semantic": *wSem, "lexical": *wLex}
		if *lexOnly {
			fusion.Weights["semantic"] = 0
		}
		if *semOnly {
			fusion.Weights["lexical"] = 0
		}
		err = runTUI(ctx, *dir, *dbPath, fusion, !*noWatch)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

// staleReset records whether the last openIndex call discarded an index written
// by an older schema version, so the UI can say why it is indexing.
var staleReset bool

// openIndex opens the index, attaching semantic support when available.
//
// Semantic search is optional by design: if the extension or model is missing,
// the index still opens and lexical search still works. A keyword search is
// useful, and reporting what to install beats refusing to run.
// runTUI starts the interactive interface.
func runTUI(ctx context.Context, dir, dbPath string, fusion search.FusionConfig, watch bool) error {
	wantSemantic := fusion.Weights["semantic"] != 0
	db, emb, err := openIndex(dbPath, wantSemantic)
	if err != nil {
		return err
	}
	defer db.Close()

	st, err := db.Stats()
	if err != nil {
		return err
	}

	// Queries run on a second, read-only connection so they are not queued behind
	// the writer while a build or a watcher reindex holds it. WAL gives the reader
	// a consistent snapshot, so results reflect everything committed so far.
	readDB := db
	readEmb := emb
	if rdb, rerr := index.OpenReader(dbPath, driverFor(emb != nil)); rerr == nil {
		defer rdb.Close()
		readDB = rdb
		if emb != nil {
			// The reader connection needs its own model registration, since
			// lembed scopes the loaded model to a connection.
			if re, eerr := embed.New(rdb.SQL(), embed.DefaultPaths()); eerr == nil {
				readEmb = re
			}
		}
	}

	rankers := []search.Ranker{&search.Lexical{DB: readDB.SQL()}}
	semanticOn := false
	if readEmb != nil && wantSemantic {
		// Include the semantic ranker even on an empty index: vectors appear as
		// indexing proceeds, and a ranker returning nothing costs nothing.
		rankers = append(rankers, &search.Semantic{DB: readDB.SQL(), Embedder: readEmb})
		semanticOn = true
	}

	// Closed when the index is ready for the watcher to take over.
	indexDone := make(chan struct{})

	opts := tui.Options{SemanticOn: semanticOn}
	if st.Chunks == 0 {
		// Nothing to search yet: build in the background rather than exiting
		// with instructions. The index is derived data, so this is always safe.
		opts.IndexReason = "Building the search index for the first time."
		if staleReset {
			opts.IndexReason = "Index format changed, so it is being rebuilt."
		}
		bopts := index.BuildOptions{Dir: dir}
		if emb != nil {
			bopts.Embedder = emb
		}
		opts.StartIndexing = func(report func(index.Progress)) error {
			defer close(indexDone)
			bopts.OnProgress = report
			_, err := index.Build(ctx, db, bopts)
			return err
		}
	} else {
		close(indexDone)
	}

	model, err := tui.New(readDB, &search.Engine{Rankers: rankers, Fusion: fusion}, opts)
	if err != nil {
		return err
	}

	p := tea.NewProgram(model, tea.WithAltScreen(), tea.WithContext(ctx))

	// Watch in the background so a session finished in another terminal becomes
	// searchable without a restart.
	//
	// Started only after any initial build finishes. The writer handle is pinned
	// to one connection and the embedding model is not safe for concurrent use,
	// so a watcher writing while a build is running would serialize badly at best
	// and previously segfaulted the process.
	if watch {
		bopts := index.BuildOptions{Dir: dir}
		if emb != nil {
			bopts.Embedder = emb
		}
		wctx, cancel := context.WithCancel(ctx)
		defer cancel()
		go func() {
			<-indexDone // closed immediately when no initial build is needed
			w, werr := index.NewWatcher(db, bopts)
			if werr != nil {
				return
			}
			defer w.Close()
			w.Run(wctx, func(ev index.WatchEvent) {
				p.Send(tui.IndexUpdatedMsg{
					Files:  len(ev.Files),
					Chunks: ev.Chunks,
					Err:    ev.Err,
				})
			})
		}()
	}

	_, err = p.Run()
	return err
}

// runExport renders a single session file to Markdown.
// driverFor names the driver matching the current semantic capability.
func driverFor(semantic bool) string {
	if semantic {
		return index.SemanticDriverName
	}
	return index.DriverName
}

func runExport(ctx context.Context, sessionPath string) error {
	r, err := export.Session(ctx, sessionPath, export.Options{MaxOutputLines: 20})
	if err != nil {
		return err
	}
	via := "built-in renderer"
	if r.UsedScript != "" {
		via = r.UsedScript
	}
	fmt.Printf("wrote %s (%d bytes) via %s\n", r.Path, r.Bytes, via)
	return nil
}

func openIndex(path string, wantSemantic bool) (*index.DB, *embed.Embedder, error) {
	if err := index.CheckFTS5(); err != nil {
		return nil, nil, err
	}

	if !wantSemantic {
		db, reset, err := index.OpenOrReset(path, index.DriverName)
		if reset {
			fmt.Fprintln(os.Stderr, "note: index rebuilt for a new schema version")
		}
		return db, nil, err
	}

	paths := embed.DefaultPaths()
	if err := paths.Check(); err != nil {
		fmt.Fprintf(os.Stderr, "note: %v\n      continuing with lexical search only\n\n", err)
		db, err := index.Open(path, index.DriverName)
		return db, nil, err
	}
	if err := index.RegisterSemanticDriver(paths.Extension); err != nil {
		return nil, nil, err
	}
	db, reset, err := index.OpenOrReset(path, index.SemanticDriverName)
	if err != nil {
		return nil, nil, err
	}
	if reset {
		staleReset = true
	}
	if err := db.EnsureVectorTable(embed.Dim); err != nil {
		db.Close()
		return nil, nil, err
	}
	emb, err := embed.New(db.SQL(), paths)
	if err != nil {
		fmt.Fprintf(os.Stderr, "note: %v\n      continuing with lexical search only\n\n", err)
		return db, nil, nil
	}
	return db, emb, nil
}

func runIndex(ctx context.Context, dir, dbPath string, full, lexOnly, watch bool) error {
	db, emb, err := openIndex(dbPath, !lexOnly)
	if err != nil {
		return err
	}
	defer db.Close()

	fmt.Printf("index: %s\n", db.Path())
	if emb != nil {
		fmt.Printf("model: %s (%d dims) via lembed %s\n", emb.Name(), emb.Dim(), emb.Version())
		if !emb.IsPatchedFork() {
			fmt.Fprintln(os.Stderr,
				"warning: this lembed build crashes the process on over-length or\n"+
					"         malformed input. Run 'make setup' to install the patched fork.")
		}
	} else {
		fmt.Println("model: none (lexical index only)")
	}

	opts := index.BuildOptions{Dir: dir, Full: full}
	if emb != nil {
		opts.Embedder = emb
	}

	start := time.Now()
	last := time.Now()
	opts.OnProgress = func(p index.Progress) {
		// Throttle so progress output does not dominate the work. Only redraw in
		// place on a terminal; piping to a file or another process otherwise
		// accumulates thousands of partial lines.
		if !p.Finished && time.Since(last) < 100*time.Millisecond {
			return
		}
		last = time.Now()
		if !isTTY(os.Stdout) {
			return
		}
		fmt.Printf("\r  %d/%d files  %d indexed  %d skipped  %d failed  %d chunks    ",
			p.Done, p.Total, p.Indexed, p.Skipped, p.Failed, p.Chunks)
	}

	p, err := index.Build(ctx, db, opts)
	fmt.Println()
	if err != nil {
		return err
	}

	st, err := db.Stats()
	if err != nil {
		return err
	}
	fmt.Printf("done in %v\n", time.Since(start).Round(time.Millisecond))
	fmt.Printf("  sessions %d, chunks %d, projects %d", st.Sessions, st.Chunks, st.Projects)
	if st.Vectors >= 0 {
		fmt.Printf(", vectors %d", st.Vectors)
	}
	fmt.Println()
	if p.Failed > 0 {
		fmt.Printf("  %d file(s) failed to parse\n", p.Failed)
	}

	if !watch {
		return nil
	}

	w, err := index.NewWatcher(db, opts)
	if err != nil {
		return err
	}
	defer w.Close()
	fmt.Printf("\nwatching %s for changes (ctrl-c to stop)\n", dir)
	return w.Run(ctx, func(ev index.WatchEvent) {
		if ev.Err != nil {
			fmt.Fprintf(os.Stderr, "  watch error: %v\n", ev.Err)
			return
		}
		names := make([]string, 0, len(ev.Files))
		for _, f := range ev.Files {
			names = append(names, filepath.Base(f))
		}
		fmt.Printf("  reindexed %d file(s), +%d chunks in %v: %s\n",
			len(ev.Files), ev.Chunks, ev.Elapsed.Round(time.Millisecond),
			strings.Join(names, ", "))
	})
}

// sessionHit aggregates chunk hits up to the session that contains them.
type sessionHit struct {
	Project   string
	StartedAt string
	Preview   string
	Path      string
	Score     float64
	Chunks    int
	BestChunk search.ChunkID
	Ranks     map[string]int
}

func runSearch(ctx context.Context, dbPath string, q search.Query, limit int, debug bool, fusion search.FusionConfig) error {
	wantSemantic := fusion.Weights["semantic"] != 0
	db, emb, err := openIndex(dbPath, wantSemantic)
	if err != nil {
		return err
	}
	defer db.Close()

	st, err := db.Stats()
	if err != nil {
		return err
	}
	if st.Chunks == 0 {
		return fmt.Errorf("index is empty: run 'pss --index' first")
	}

	// Normalize a YYYY-MM-DD filter to the RFC3339 form stored in the index.
	if q.Since != "" && len(q.Since) == 10 {
		q.Since += "T00:00:00Z"
	}

	rankers := []search.Ranker{&search.Lexical{DB: db.SQL()}}
	if emb != nil && wantSemantic {
		if st.Vectors <= 0 {
			fmt.Fprintln(os.Stderr, "note: index has no embeddings; run 'pss --index' to add them")
		} else {
			rankers = append(rankers, &search.Semantic{DB: db.SQL(), Embedder: emb})
		}
	}

	eng := &search.Engine{Rankers: rankers, Fusion: fusion}

	t0 := time.Now()
	hits, err := eng.Search(ctx, q)
	if err != nil {
		return err
	}
	elapsed := time.Since(t0)

	if len(hits) == 0 {
		fmt.Printf("no results for %q (%v)\n", q.Text, elapsed.Round(time.Microsecond))
		return nil
	}

	sessions, order, err := groupBySession(ctx, db.SQL(), hits)
	if err != nil {
		return err
	}

	fmt.Printf("%d chunk hits in %d sessions for %q (%v)\n\n",
		len(hits), len(order), q.Text, elapsed.Round(time.Microsecond))

	for i, id := range order {
		if i >= limit {
			break
		}
		h := sessions[id]
		date := h.StartedAt
		if len(date) >= 10 {
			date = date[:10]
		}
		fmt.Printf("%2d. %-34s %s  score %.4f  (%d chunk%s)\n",
			i+1, truncate(h.Project, 34), date, h.Score, h.Chunks, plural(h.Chunks))

		ex, err := search.Excerpt(ctx, db.SQL(), h.BestChunk, q.Text, 24)
		if err == nil && ex != "" {
			fmt.Printf("    %s\n", truncate(collapse(ex), 100))
		}
		if debug {
			fmt.Printf("    ranks=%v  chunk=%d\n", h.Ranks, h.BestChunk)
			fmt.Printf("    %s\n", h.Path)
		}
		fmt.Println()
	}
	return nil
}

// groupBySession rolls chunk-level scores up to sessions.
//
// A session's score is the best score among its chunks, not the sum: a session
// that discusses the topic once, well, should outrank one that mentions it in
// passing several times. Chunk count is reported separately and used only to
// break ties.
func groupBySession(ctx context.Context, db *sql.DB, hits []search.Scored) (map[string]*sessionHit, []string, error) {
	byChunk := make(map[search.ChunkID]search.Scored, len(hits))
	idList := make([]any, 0, len(hits))
	for _, h := range hits {
		byChunk[h.ID] = h
		idList = append(idList, int64(h.ID))
	}

	rows, err := db.QueryContext(ctx, `
		SELECT c.id, s.id, s.project, s.started_at, s.preview, s.path
		FROM chunks c JOIN sessions s ON s.id = c.session_id
		WHERE c.id IN (`+placeholders(len(idList))+`)`, idList...)
	if err != nil {
		return nil, nil, err
	}
	defer rows.Close()

	out := map[string]*sessionHit{}
	for rows.Next() {
		var chunkID search.ChunkID
		var sid, project, started, preview, path string
		if err := rows.Scan(&chunkID, &sid, &project, &started, &preview, &path); err != nil {
			return nil, nil, err
		}
		sc := byChunk[chunkID]
		h, ok := out[sid]
		if !ok {
			h = &sessionHit{Project: project, StartedAt: started, Preview: preview, Path: path}
			out[sid] = h
		}
		h.Chunks++
		if sc.Score > h.Score {
			h.Score = sc.Score
			h.BestChunk = chunkID
			h.Ranks = sc.Ranks
		}
	}
	if err := rows.Err(); err != nil {
		return nil, nil, err
	}

	order := make([]string, 0, len(out))
	for id := range out {
		order = append(order, id)
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := out[order[i]], out[order[j]]
		if a.Score != b.Score {
			return a.Score > b.Score
		}
		if a.Chunks != b.Chunks {
			return a.Chunks > b.Chunks
		}
		return order[i] < order[j]
	})
	return out, order, nil
}

func placeholders(n int) string {
	if n == 0 {
		return "NULL"
	}
	return strings.TrimSuffix(strings.Repeat("?,", n), ",")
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
		chunks, maxChunk         int
		proseBytes               int64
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

	fmt.Printf("\nparsed        %d ok, %d failed in %v\n", ok, failed, time.Since(t1).Round(time.Millisecond))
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

// runInfo reports where everything lives and what state it is in.
//
// Read-only on purpose: it must not create the index or its directory, since
// "tell me about my install" should never change the install. That means
// stat-ing the database before opening it, because index.Open creates one.
func runInfo(dir, dbPath string) error {
	fmt.Printf("pss %s\n", Version)
	fmt.Printf("  go            %s %s/%s\n", runtime.Version(), runtime.GOOS, runtime.GOARCH)
	if exe, err := os.Executable(); err == nil {
		fmt.Printf("  binary        %s\n", exe)
	}

	fmt.Println("\npaths:")
	fmt.Printf("  sessions      %s%s\n", dir, presence(dir))
	fmt.Printf("  index         %s%s\n", dbPath, presence(dbPath))
	paths := embed.DefaultPaths()
	fmt.Printf("  extension     %s%s\n", paths.Extension, presence(paths.Extension))
	fmt.Printf("  model         %s%s\n", paths.Model, presence(paths.Model))
	if s := export.FindScript(); s != "" {
		fmt.Printf("  transcript    %s\n", s)
	} else {
		fmt.Printf("  transcript    (not installed, using built-in renderer)\n")
	}

	fmt.Println("\nconfig:")
	fmt.Printf("  schema        version %d\n", index.SchemaVersion)
	fmt.Printf("  chunk size    %d chars, %d token limit\n", session.MaxChunkChars, session.MaxTokens)
	fmt.Printf("  embed model   %s (%d dims)\n", embed.ModelName, embed.Dim)
	if err := index.CheckFTS5(); err != nil {
		fmt.Printf("  fts5          MISSING: %v\n", err)
	} else {
		fmt.Printf("  fts5          available\n")
	}
	if err := paths.Check(); err != nil {
		fmt.Printf("  semantic      unavailable: %v\n", err)
	} else {
		fmt.Printf("  semantic      available\n")
	}
	for _, e := range []string{"PSS_DATA_DIR", "PSS_TRANSCRIPT_SCRIPT"} {
		if v := os.Getenv(e); v != "" {
			fmt.Printf("  %-13s %s (from environment)\n", strings.ToLower(e), v)
		}
	}

	fmt.Println("\nindex:")
	fi, err := os.Stat(dbPath)
	if err != nil {
		fmt.Println("  not built yet; it is created on first run")
		return nil
	}
	fmt.Printf("  size          %.1f MB\n", float64(fi.Size())/1e6)
	fmt.Printf("  modified      %s\n", fi.ModTime().Format(time.RFC3339))

	// Read-only so a stale or concurrently-written index is reported rather than
	// rebuilt underneath the user.
	driver := index.DriverName
	if paths.Check() == nil {
		if err := index.RegisterSemanticDriver(paths.Extension); err == nil {
			driver = index.SemanticDriverName
		}
	}
	db, err := index.OpenReader(dbPath, driver)
	if err != nil {
		fmt.Printf("  unreadable:   %v\n", err)
		return nil
	}
	defer db.Close()

	if v, err := db.Meta(index.MetaSchemaVersion); err == nil && v != "" {
		status := ""
		if v != strconv.Itoa(index.SchemaVersion) {
			status = fmt.Sprintf(" (stale, expects %d; will rebuild)", index.SchemaVersion)
		}
		fmt.Printf("  schema        %s%s\n", v, status)
	}
	if v, err := db.Meta(index.MetaEmbedModel); err == nil && v != "" {
		dim, _ := db.Meta(index.MetaEmbedDim)
		fmt.Printf("  built with    %s (%s dims)\n", v, dim)
	}
	st, err := db.Stats()
	if err != nil {
		fmt.Printf("  unreadable:   %v\n", err)
		return nil
	}
	fmt.Printf("  sessions      %d\n", st.Sessions)
	fmt.Printf("  chunks        %d\n", st.Chunks)
	fmt.Printf("  projects      %d\n", st.Projects)
	if st.Vectors < 0 {
		fmt.Printf("  vectors       none (lexical index only)\n")
	} else {
		fmt.Printf("  vectors       %d\n", st.Vectors)
	}
	return nil
}

// presence annotates a path with whether it exists, since most install problems
// are a missing file at a path that looks right.
func presence(path string) string {
	if _, err := os.Stat(path); err != nil {
		return "  (missing)"
	}
	return ""
}

func collapse(s string) string { return strings.Join(strings.Fields(s), " ") }

// isTTY reports whether f is a terminal, so progress can use carriage returns
// there and stay quiet when redirected.
func isTTY(f *os.File) bool {
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	if n <= 1 {
		return string(r[:n])
	}
	return string(r[:n-1]) + "…"
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}
