package tui

import (
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/exp/teatest"
	"github.com/hinshun/vt10x"

	"github.com/llimllib/pi-session-search/internal/search"
)

// screen renders a model through a real terminal emulator.
//
// Calling View() directly checks the string a section produced, but not what a
// terminal would actually display: cursor moves, clears, and scrolling all
// happen after View returns. The height bug that pushed the search box off
// screen was invisible to string assertions -- the string was fine, the terminal
// scrolled. vt10x replays the escape sequences into a screen buffer, so tests
// can assert on what the user sees.
type screen struct {
	term vt10x.Terminal
	w, h int
}

func newScreen(w, h int) *screen {
	return &screen{term: vt10x.New(vt10x.WithSize(w, h)), w: w, h: h}
}

func (s *screen) feed(b []byte) { s.term.Write(b) }

// lines returns the visible screen, trailing spaces trimmed.
func (s *screen) lines() []string {
	out := make([]string, s.h)
	for row := 0; row < s.h; row++ {
		var b strings.Builder
		for col := 0; col < s.w; col++ {
			b.WriteRune(s.term.Cell(col, row).Char)
		}
		out[row] = strings.TrimRight(b.String(), " ")
	}
	return out
}

func (s *screen) String() string { return strings.Join(s.lines(), "\n") }

// renderScreen runs a model through Bubble Tea and returns the final screen.
//
// Results are injected with searchDoneMsg rather than typed into a live search,
// because these tests have no database. Typing alone would leave the model in
// its "no results" state and the layout under test would never be exercised --
// which is exactly how an early version of this test passed against the buggy
// layout it was written to catch.
func renderScreen(t *testing.T, m Model, w, h int, keys string, results []search.SessionResult) *screen {
	t.Helper()
	tm := teatest.NewTestModel(t, m, teatest.WithInitialTermSize(w, h))
	if keys != "" {
		tm.Type(keys)
	}
	if results != nil {
		// Wait out the debounce first. Otherwise its timer fires after this
		// injection, runs a search against the nil test database, and overwrites
		// the results with an empty set -- leaving a "no results" screen that
		// silently skips the layout under test.
		time.Sleep(debounce + 150*time.Millisecond)
		// Results carry the query id they answer, and a stale id is discarded by
		// design. Rather than guess how far typing advanced it -- brittle, and it
		// silently produced an empty screen that made this test pass against the
		// very bug it exists to catch -- use the sentinel id that matches any
		// query. See searchDoneMsg.id and Update.
		tm.Send(searchDoneMsg{
			id:      anyQueryID,
			query:   keys,
			results: results,
			elapsed: time.Millisecond,
		})
	}
	// Give the program a moment to process input and render.
	time.Sleep(300 * time.Millisecond)
	tm.Send(tea.QuitMsg{})
	tm.WaitFinished(t, teatest.WithFinalTimeout(3*time.Second))

	sc := newScreen(w, h)
	out := tm.FinalOutput(t)
	buf := make([]byte, 1<<20)
	n, _ := out.Read(buf)
	sc.feed(buf[:n])
	return sc
}

// The search input must stay on screen. Regression for the layout bug where the
// result list budgeted space in results rather than lines, emitting 34 lines
// into a 24-row terminal, scrolling the header and input box out of view.
func TestSearchInputStaysVisible(t *testing.T) {
	for _, size := range [][2]int{{100, 24}, {80, 24}, {120, 40}, {100, 14}} {
		m := newTestModel(sampleResults(50))
		m.preview = []search.ContextMessage{
			{Role: "user", Text: "a question"},
			{Role: "assistant", Text: "an answer", IsMatch: true},
		}
		sc := renderScreen(t, m, size[0], size[1], "github", sampleResults(50))

		lines := sc.lines()
		// The prompt must appear in the top three rows, where the header puts it.
		found := -1
		for i, l := range lines {
			if strings.Contains(l, "›") {
				found = i
				break
			}
		}
		if found < 0 {
			t.Errorf("%dx%d: search prompt is not on screen:\n%s", size[0], size[1], sc)
			continue
		}
		if found > 2 {
			t.Errorf("%dx%d: prompt is at row %d, expected within the first 3 rows "+
				"(the view scrolled):\n%s", size[0], size[1], found+1, sc)
		}
		// The title must be on the first row.
		if !strings.Contains(lines[0], "pi session search") && size[1] > 6 {
			t.Errorf("%dx%d: row 1 is %q, expected the title", size[0], size[1], lines[0])
		}
	}
}

// Typed text must reach the input and appear next to the prompt.
func TestTypedTextAppears(t *testing.T) {
	sc := renderScreen(t, newTestModel(nil), 100, 24, "deadlock", nil)
	if !strings.Contains(sc.String(), "deadlock") {
		t.Errorf("typed text is not visible on screen:\n%s", sc)
	}
}

// Nothing may be rendered past the last row.
func TestNoContentBelowLastRow(t *testing.T) {
	const w, h = 100, 24
	m := newTestModel(sampleResults(200))
	sc := renderScreen(t, m, w, h, "github", sampleResults(200))
	if got := len(sc.lines()); got != h {
		t.Fatalf("screen has %d rows, want %d", got, h)
	}
	// The footer belongs on the last row; if the view overflowed it would have
	// scrolled off and the last row would hold a result instead.
	last := sc.lines()[h-1]
	if last != "" && !strings.Contains(last, "·") && !strings.Contains(last, "sessions") {
		t.Errorf("last row is %q, expected the status footer", last)
	}
}
