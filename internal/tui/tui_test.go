package tui

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/llimllib/pi-session-search/internal/index"
	"github.com/llimllib/pi-session-search/internal/search"
)

// newTestModel builds a model with canned results and no database, so view and
// key handling can be tested without an index.
func newTestModel(results []search.SessionResult) Model {
	m := Model{
		mode:        modeSearch,
		showPreview: true,
		semanticOn:  true,
		width:       100,
		height:      30,
		results:     results,
		stats:       index.Stats{Sessions: 951, Chunks: 39474},
	}
	m.input = newTestInput()
	return m
}

func sampleResults(n int) []search.SessionResult {
	out := make([]search.SessionResult, n)
	for i := range out {
		out[i] = search.SessionResult{
			SessionID: string(rune('a'+i)) + "-session",
			Project:   "proj/branch",
			CWD:       "/Users/me/code/proj/branch",
			Path:      "/tmp/session.jsonl",
			StartedAt: "2026-03-31T12:00:00Z",
			Preview:   "how do I center a div",
			NumMsgs:   42,
			Score:     1.0 / float64(i+1),
			NumChunks: i + 1,
			BestChunk: search.ChunkID(i + 1),
			BestText:  "some matching text here",
			Ranks:     map[string]int{"lexical": i + 1, "semantic": i + 2},
		}
	}
	return out
}

// View must emit exactly the terminal height.
//
// Regression: the result list budgeted its space in results while each result
// renders two lines, so with any results on screen View emitted 34 lines into a
// 24-line terminal. Bubble Tea does not clip, so the terminal scrolled and the
// header and search input were pushed off the top -- the UI still worked but
// looked like it had lost its input box.
func TestViewIsExactlyTerminalHeight(t *testing.T) {
	for _, size := range [][2]int{
		{100, 24}, {100, 30}, {80, 24}, {120, 40}, {60, 20},
		{40, 12}, {30, 10}, {20, 8}, {100, 6}, {100, 3},
	} {
		for _, nres := range []int{0, 1, 3, 50, 200} {
			for _, preview := range []bool{true, false} {
				for _, help := range []bool{true, false} {
					m := newTestModel(sampleResults(nres))
					m.width, m.height = size[0], size[1]
					m.showPreview = preview
					m.showHelp = help
					m.input.SetValue("github")
					m.lastQuery = "github"
					if nres > 0 {
						m.preview = []search.ContextMessage{
							{Role: "user", Text: "a question about deploys"},
							{Role: "assistant", Text: "an answer", IsMatch: true},
							{Role: "user", Text: "a follow-up"},
						}
					}
					got := len(strings.Split(m.View(), "\n"))
					if got != size[1] {
						t.Errorf("%dx%d res=%d preview=%v help=%v: View emitted %d lines, want %d",
							size[0], size[1], nres, preview, help, got, size[1])
					}
				}
			}
		}
	}
}

// The same must hold while a background index build is running.
func TestViewHeightWhileIndexing(t *testing.T) {
	for _, h := range []int{24, 30, 10} {
		m := newTestModel(nil)
		m.width, m.height = 100, h
		m.indexing = true
		m.indexReason = "Index format changed, so it is being rebuilt."
		m.indexProg = index.Progress{Done: 300, Total: 954}
		if got := len(strings.Split(m.View(), "\n")); got != h {
			t.Errorf("height %d while indexing: got %d lines", h, got)
		}
	}
}

// View must never panic and must respect the terminal width, at any size. A
// panic here would take down the whole UI.
func TestViewDoesNotPanicAtAnySize(t *testing.T) {
	for _, size := range [][2]int{
		{100, 30}, {80, 24}, {40, 10}, {20, 8}, {200, 60}, {10, 5}, {1, 1},
	} {
		for _, nres := range []int{0, 1, 5, 200} {
			m := newTestModel(sampleResults(nres))
			m.width, m.height = size[0], size[1]
			m.input.SetValue("test query")
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("View panicked at %dx%d with %d results: %v",
							size[0], size[1], nres, r)
					}
				}()
				out := m.View()
				for i, line := range strings.Split(out, "\n") {
					if w := visibleWidth(line); w > size[0] {
						t.Errorf("%dx%d res=%d: line %d is %d cols, want <= %d\n  %q",
							size[0], size[1], nres, i, w, size[0], line)
					}
				}
			}()
		}
	}
}

func TestViewStates(t *testing.T) {
	tests := []struct {
		name    string
		setup   func(*Model)
		wantSub string
	}{
		{"empty query shows guidance", func(m *Model) {}, "Search 951 sessions"},
		{"no results", func(m *Model) {
			m.input.SetValue("zzz")
			m.results = nil
			m.lastQuery = "zzz"
		}, "no results"},
		{"error is shown", func(m *Model) {
			m.input.SetValue("x")
			m.err = errTest{}
		}, "error:"},
		{"help screen", func(m *Model) {
			m.showHelp = true
		}, "keys"},
		{"lexical-only warns", func(m *Model) {
			m.semanticOn = false
		}, "Semantic search unavailable"},
		{"status message replaces footer", func(m *Model) {
			m.status = "exported foo.md"
			m.statusOK = true
		}, "exported foo.md"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := newTestModel(nil)
			tc.setup(&m)
			out := m.View()
			if !strings.Contains(stripANSI(out), tc.wantSub) {
				t.Errorf("View() missing %q:\n%s", tc.wantSub, stripANSI(out))
			}
		})
	}
}

type errTest struct{}

func (errTest) Error() string { return "boom" }

// Typing must not search immediately; it must schedule a debounce, and only the
// latest keystroke's timer may fire a search.
func TestTypingDebounces(t *testing.T) {
	m := newTestModel(nil)
	before := m.queryID

	updated, cmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'a'}})
	m = updated.(Model)
	if cmd == nil {
		t.Fatal("typing produced no command; expected a debounce timer")
	}
	if m.queryID == before {
		t.Error("queryID did not advance on input change")
	}
	if m.searching {
		t.Error("search started immediately; should wait for the debounce")
	}

	// A stale debounce must be ignored.
	stale, _ := m.Update(debounceMsg{id: before, query: "a"})
	if stale.(Model).searching {
		t.Error("stale debounce started a search")
	}
}

// Results from a superseded query must be discarded, or a slow earlier search
// would overwrite a newer one.
func TestStaleResultsDiscarded(t *testing.T) {
	m := newTestModel(nil)
	m.queryID = 5

	updated, _ := m.Update(searchDoneMsg{id: 3, results: sampleResults(2)})
	if got := len(updated.(Model).results); got != 0 {
		t.Errorf("stale results were applied: %d results", got)
	}

	updated, _ = m.Update(searchDoneMsg{id: 5, results: sampleResults(2)})
	if got := len(updated.(Model).results); got != 2 {
		t.Errorf("current results were dropped: %d results", got)
	}
}

func TestCursorNavigation(t *testing.T) {
	m := newTestModel(sampleResults(10))
	m.mode = modeBrowse

	// Cursor must clamp at both ends rather than wrapping or going negative.
	for i := 0; i < 20; i++ {
		u, _ := m.Update(tea.KeyMsg{Type: tea.KeyDown})
		m = u.(Model)
	}
	if m.cursor != 9 {
		t.Errorf("cursor = %d after 20 downs, want 9 (clamped)", m.cursor)
	}
	for i := 0; i < 20; i++ {
		u, _ := m.Update(tea.KeyMsg{Type: tea.KeyUp})
		m = u.(Model)
	}
	if m.cursor != 0 {
		t.Errorf("cursor = %d after 20 ups, want 0 (clamped)", m.cursor)
	}
}

// Arrow keys while typing should move to the results rather than requiring an
// explicit mode switch.
func TestArrowFromInputEntersBrowse(t *testing.T) {
	m := newTestModel(sampleResults(3))
	if m.mode != modeSearch {
		t.Fatal("expected to start in search mode")
	}
	u, _ := m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m = u.(Model)
	if m.mode != modeBrowse {
		t.Error("down arrow did not switch to browse mode")
	}
	if m.cursor != 1 {
		t.Errorf("cursor = %d, want 1", m.cursor)
	}
}

func TestScrollOffsetFollowsCursor(t *testing.T) {
	m := newTestModel(sampleResults(100))
	m.mode = modeBrowse
	rows := m.visibleRows()

	for i := 0; i < 50; i++ {
		u, _ := m.Update(tea.KeyMsg{Type: tea.KeyDown})
		m = u.(Model)
	}
	if m.cursor < m.offset || m.cursor >= m.offset+rows {
		t.Errorf("cursor %d outside visible window [%d,%d)", m.cursor, m.offset, m.offset+rows)
	}
}

func TestFilterParsing(t *testing.T) {
	for _, tc := range []struct {
		in          string
		text        string
		proj, since string
	}{
		{"hello world", "hello world", "", ""},
		{"/project foo", "", "foo", ""},
		{"/project foo bar", "bar", "foo", ""},
		{"bar /project foo", "bar", "foo", ""},
		{"/since 2026-01-01 deadlock", "deadlock", "", "2026-01-01"},
		{"/project a /since 2026-02-02 query text", "query text", "a", "2026-02-02"},
		{"/project", "", "", ""}, // incomplete filter is ignored
	} {
		if got := parseQueryText(tc.in); got != tc.text {
			t.Errorf("parseQueryText(%q) = %q, want %q", tc.in, got, tc.text)
		}
		p, s := parseFilters(tc.in)
		if p != tc.proj || s != tc.since {
			t.Errorf("parseFilters(%q) = (%q,%q), want (%q,%q)", tc.in, p, s, tc.proj, tc.since)
		}
	}
}

func TestQuestionMarkSearchableWhileTyping(t *testing.T) {
	m := newTestModel(nil)
	m.mode = modeSearch
	u, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'?'}})
	if u.(Model).showHelp {
		t.Error("? opened help while typing; it should be part of the query")
	}

	m2 := newTestModel(nil)
	m2.mode = modeBrowse
	u2, _ := m2.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'?'}})
	if !u2.(Model).showHelp {
		t.Error("? did not open help in browse mode")
	}
}

func TestEnterBehaviour(t *testing.T) {
	// From the input, Enter switches to browsing rather than exporting, so a
	// stray Enter cannot write a file unexpectedly.
	m := newTestModel(sampleResults(3))
	u, cmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = u.(Model)
	if m.mode != modeBrowse {
		t.Error("enter from input did not enter browse mode")
	}
	if cmd != nil {
		t.Error("enter from input started a command; expected only a mode change")
	}

	// From browse mode it exports.
	u, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if cmd == nil {
		t.Error("enter in browse mode did not start an export")
	}
	if !strings.Contains(u.(Model).status, "export") {
		t.Errorf("status = %q, want an export message", u.(Model).status)
	}
}

func TestTruncate(t *testing.T) {
	for _, tc := range []struct {
		in   string
		n    int
		want string
	}{
		{"hello", 10, "hello"},
		{"hello", 5, "hello"},
		{"hello world", 8, "hello w…"},
		{"日本語テキスト", 4, "日本語…"},
		{"anything", 0, ""},
		{"anything", 1, "…"},
	} {
		if got := truncate(tc.in, tc.n); got != tc.want {
			t.Errorf("truncate(%q,%d) = %q, want %q", tc.in, tc.n, got, tc.want)
		}
	}
}

func TestRanksStringDeterministic(t *testing.T) {
	r := map[string]int{"semantic": 3, "lexical": 1}
	first := ranksString(r)
	for i := 0; i < 20; i++ {
		if got := ranksString(r); got != first {
			t.Fatalf("ranksString nondeterministic: %q vs %q", first, got)
		}
	}
	if !strings.Contains(first, "lex:1") || !strings.Contains(first, "sem:3") {
		t.Errorf("ranksString = %q, want both rankers", first)
	}
}
