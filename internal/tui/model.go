// Package tui implements the interactive search interface.
package tui

import (
	"context"
	"database/sql"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"

	"github.com/llimllib/pi-session-search/internal/export"
	"github.com/llimllib/pi-session-search/internal/index"
	"github.com/llimllib/pi-session-search/internal/search"
)

// debounce is how long to wait after the last keystroke before searching.
//
// Searching per keystroke would run a query for every prefix of a word, and the
// semantic ranker embeds the query text each time. Waiting for a pause means one
// search per intent rather than one per character, and at ~60ms per search the
// result still appears effectively instantly.
const debounce = 150 * time.Millisecond

// resultLimit caps how many sessions are fetched. More than this cannot be
// usefully scanned by eye, and a lower limit keeps the roll-up cheap.
const resultLimit = 200

type mode int

const (
	modeSearch mode = iota // typing a query
	modeBrowse             // navigating results
)

// Model is the Bubble Tea model.
type Model struct {
	db     *sql.DB
	engine *search.Engine
	idx    *index.DB

	input   textinput.Model
	mode    mode
	results []search.SessionResult
	cursor  int
	offset  int // first visible result, for scrolling

	// Filters, set with /project and /since.
	project string
	since   string

	width  int
	height int

	showPreview bool
	showDebug   bool
	showHelp    bool

	searching bool
	queryID   int // increments per search; stale results are discarded
	lastQuery string
	elapsed   time.Duration
	err       error
	status    string
	statusOK  bool

	preview []search.ContextMessage

	startIndex    func(func(index.Progress)) error
	indexProgress chan index.Progress

	semanticOn bool
	stats      index.Stats

	// indexUpdates counts files reindexed by the watcher this session, shown as
	// a hint that the corpus is live.
	indexUpdates int

	// Background indexing state. Search stays available throughout: SQLite in
	// WAL mode lets readers query while a writer holds a transaction, and
	// indexing commits once per session, so results appear as they are indexed.
	indexing    bool
	indexProg   index.Progress
	indexReason string // why indexing started, shown to the user
	// lastAutoSearch throttles automatic re-searching during a build.
	lastAutoSearch time.Time
}

// Options configures the interface.
type Options struct {
	SemanticOn bool
	// IndexReason is non-empty when the index needs building at startup, e.g.
	// because it was rebuilt for a new schema version. Shown to the user.
	IndexReason string
	// StartIndexing runs a full index build, reporting progress. When set, the
	// UI starts it immediately and stays usable while it runs.
	StartIndexing func(func(index.Progress)) error
}

// New builds the initial model.
func New(idx *index.DB, engine *search.Engine, opts Options) (Model, error) {
	st, err := idx.Stats()
	if err != nil {
		return Model{}, err
	}

	in := textinput.New()
	in.Placeholder = "search your sessions…"
	in.Prompt = ""
	in.Focus()
	in.CharLimit = 500

	return Model{
		db:            idx.SQL(),
		engine:        engine,
		idx:           idx,
		input:         in,
		mode:          modeSearch,
		showPreview:   true,
		semanticOn:    opts.SemanticOn,
		stats:         st,
		indexing:      opts.StartIndexing != nil,
		indexReason:   opts.IndexReason,
		startIndex:    opts.StartIndexing,
		indexProgress: make(chan index.Progress, 4),
	}, nil
}

func (m Model) Init() tea.Cmd {
	if m.startIndex != nil {
		return tea.Batch(textinput.Blink, m.runIndexing())
	}
	return textinput.Blink
}

// runIndexing builds the index in the background.
//
// Progress arrives through a channel drained by a polling command rather than
// Program.Send, so the model stays the single owner of its state.
func (m Model) runIndexing() tea.Cmd {
	prog := m.indexProgress
	fn := m.startIndex
	idx := m.idx
	return tea.Batch(
		func() tea.Msg {
			err := fn(func(p index.Progress) {
				// Non-blocking: dropping intermediate progress is fine, the
				// final report always lands via indexFinishedMsg.
				select {
				case prog <- p:
				default:
				}
			})
			st, _ := idx.Stats()
			return indexFinishedMsg{stats: st, err: err}
		},
		waitForProgress(prog),
	)
}

// waitForProgress blocks until the next progress report, then reschedules.
func waitForProgress(ch chan index.Progress) tea.Cmd {
	return func() tea.Msg {
		p, ok := <-ch
		if !ok {
			return nil
		}
		return indexProgressMsg{p: p}
	}
}

// --- messages ---

// anyQueryID marks a searchDoneMsg as always current, bypassing the staleness
// check. Used only by tests, which cannot reliably predict the live query id.
const anyQueryID = -1

type searchDoneMsg struct {
	id      int
	query   string
	results []search.SessionResult
	elapsed time.Duration
	err     error
}

type debounceMsg struct {
	id    int
	query string
}

type previewMsg struct {
	chunk   search.ChunkID
	context []search.ContextMessage
	err     error
}

type exportDoneMsg struct {
	result export.Result
	err    error
}

type clearStatusMsg struct{ seq int }

// indexProgressMsg carries background indexing progress.
type indexProgressMsg struct{ p index.Progress }

// indexFinishedMsg reports that background indexing ended.
type indexFinishedMsg struct {
	stats index.Stats
	err   error
}

// IndexUpdatedMsg reports that the background watcher reindexed files. Exported
// because the watcher lives outside this package and sends it via Program.Send.
type IndexUpdatedMsg struct {
	Files  int
	Chunks int
	Err    error
}

// --- commands ---

func (m Model) runSearch(id int, q search.Query) tea.Cmd {
	if m.db == nil || m.engine == nil {
		return func() tea.Msg {
			return searchDoneMsg{id: id, query: q.Text}
		}
	}
	return func() tea.Msg {
		start := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		res, err := m.engine.SearchSessions(ctx, m.db, q, resultLimit)
		return searchDoneMsg{
			id: id, query: q.Text, results: res,
			elapsed: time.Since(start), err: err,
		}
	}
}

func waitDebounce(id int, query string) tea.Cmd {
	return tea.Tick(debounce, func(time.Time) tea.Msg {
		return debounceMsg{id: id, query: query}
	})
}

func (m Model) loadPreview(chunk search.ChunkID) tea.Cmd {
	if m.db == nil {
		return nil
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		cm, err := search.ChunkContext(ctx, m.db, chunk, 2)
		return previewMsg{chunk: chunk, context: cm, err: err}
	}
}

func exportSession(path string) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		r, err := export.Session(ctx, path, export.Options{MaxOutputLines: 20})
		return exportDoneMsg{result: r, err: err}
	}
}

func clearStatusAfter(seq int, d time.Duration) tea.Cmd {
	return tea.Tick(d, func(time.Time) tea.Msg { return clearStatusMsg{seq: seq} })
}

// query builds a search.Query from the current input and filters.
func (m Model) query() search.Query {
	q := search.Query{Text: parseQueryText(m.input.Value()), Project: m.project}
	if m.since != "" {
		s := m.since
		if len(s) == 10 {
			s += "T00:00:00Z"
		}
		q.Since = s
	}
	return q
}

// parseQueryText strips inline filter commands from the query string, so typing
// "/project foo bar" searches for "bar" within project foo.
func parseQueryText(s string) string {
	var kept []string
	fields := strings.Fields(s)
	for i := 0; i < len(fields); i++ {
		switch fields[i] {
		case "/project", "/since":
			i++ // skip the value too
		default:
			kept = append(kept, fields[i])
		}
	}
	return strings.Join(kept, " ")
}

// parseFilters extracts /project and /since values from the input.
func parseFilters(s string) (project, since string) {
	fields := strings.Fields(s)
	for i := 0; i < len(fields)-1; i++ {
		switch fields[i] {
		case "/project":
			project = fields[i+1]
		case "/since":
			since = fields[i+1]
		}
	}
	return
}

// newTestInput builds a text input matching the one New configures, for tests
// that construct a Model directly.
func newTestInput() textinput.Model {
	in := textinput.New()
	in.Prompt = ""
	in.CharLimit = 500
	in.Width = 60
	in.Focus() // without focus the input ignores key messages
	return in
}
