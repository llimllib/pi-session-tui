package tui

import (
	"fmt"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/llimllib/pi-session-search/internal/search"
)

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {

	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		m.input.Width = maxInt(4, msg.Width-4)
		return m, nil

	case tea.KeyMsg:
		return m.handleKey(msg)

	case debounceMsg:
		// Only the most recent keystroke's timer may start a search.
		if msg.id != m.queryID || msg.query != m.input.Value() {
			return m, nil
		}
		q := m.query()
		if q.Text == "" && q.Project == "" && q.Since == "" {
			m.results, m.searching = nil, false
			return m, nil
		}
		m.searching = true
		return m, m.runSearch(msg.id, q)

	case searchDoneMsg:
		// Discard results from a superseded query. anyQueryID bypasses the check,
		// which lets tests inject results without racing the debounce.
		if msg.id != m.queryID && msg.id != anyQueryID {
			return m, nil
		}
		m.searching = false
		m.elapsed = msg.elapsed
		m.lastQuery = msg.query
		m.err = msg.err
		m.results = msg.results
		m.cursor, m.offset = 0, 0
		m.preview = nil
		if len(m.results) > 0 && m.showPreview {
			return m, m.loadPreview(m.results[0].BestChunk)
		}
		return m, nil

	case previewMsg:
		if msg.err == nil && m.cursorChunk() == msg.chunk {
			m.preview = msg.context
		}
		return m, nil

	case exportDoneMsg:
		if msg.err != nil {
			m.status, m.statusOK = "export failed: "+msg.err.Error(), false
		} else {
			m.status = "exported " + msg.result.Path
			m.statusOK = true
		}
		m.queryID++
		return m, clearStatusAfter(m.queryID, 6*time.Second)

	case indexProgressMsg:
		m.indexProg = msg.p
		// Refresh counts so the footer tracks the build, and keep listening.
		if m.idx != nil {
			if st, err := m.idx.Stats(); err == nil {
				m.stats = st
			}
		}
		cmds := []tea.Cmd{waitForProgress(m.indexProgress)}
		// Re-run the active query as the corpus grows, so results fill in while
		// indexing proceeds. Throttled: re-searching on every progress report
		// would run hundreds of queries during a full build.
		if m.input.Value() != "" && !m.searching &&
			time.Since(m.lastAutoSearch) > 2*time.Second {
			m.lastAutoSearch = time.Now()
			m.queryID++
			m.searching = true
			cmds = append(cmds, m.runSearch(m.queryID, m.query()))
		}
		return m, tea.Batch(cmds...)

	case indexFinishedMsg:
		m.indexing = false
		m.stats = msg.stats
		if msg.err != nil {
			m.status, m.statusOK = "indexing failed: "+msg.err.Error(), false
		} else {
			m.status = fmt.Sprintf("indexed %d sessions · %d chunks",
				msg.stats.Sessions, msg.stats.Chunks)
			m.statusOK = true
		}
		m.queryID++
		cmds := []tea.Cmd{clearStatusAfter(m.queryID, 5*time.Second)}
		// Re-run the query so everything indexed after it ran is included.
		if m.input.Value() != "" {
			m.queryID++
			m.searching = true
			cmds = append(cmds, m.runSearch(m.queryID, m.query()))
		}
		return m, tea.Batch(cmds...)

	case IndexUpdatedMsg:
		if msg.Err != nil {
			return m, nil // transient watch errors are not worth interrupting for
		}
		// Refresh the counts shown in the footer and empty state.
		if m.idx != nil {
			if st, err := m.idx.Stats(); err == nil {
				m.stats = st
			}
		}
		m.indexUpdates += msg.Files
		// Re-run the current query so new sessions appear without retyping.
		if m.input.Value() != "" && !m.searching {
			m.queryID++
			m.searching = true
			return m, m.runSearch(m.queryID, m.query())
		}
		return m, nil

	case clearStatusMsg:
		if msg.seq == m.queryID {
			m.status = ""
		}
		return m, nil
	}

	return m, nil
}

func (m Model) handleKey(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch msg.String() {

	case "ctrl+c":
		return m, tea.Quit

	case "esc":
		switch {
		case m.showHelp:
			m.showHelp = false
		case m.mode == modeBrowse:
			m.mode = modeSearch
			m.input.Focus()
		default:
			return m, tea.Quit
		}
		return m, nil

	case "?":
		// Only a help toggle when not typing, so "?" remains searchable.
		if m.mode == modeBrowse {
			m.showHelp = !m.showHelp
			return m, nil
		}

	case "tab":
		m.showPreview = !m.showPreview
		if m.showPreview && len(m.results) > 0 {
			return m, m.loadPreview(m.cursorChunk())
		}
		return m, nil

	case "ctrl+d":
		m.showDebug = !m.showDebug
		return m, nil

	case "up", "ctrl+p":
		return m.moveCursor(-1)

	case "down", "ctrl+n":
		return m.moveCursor(1)

	case "pgup":
		return m.moveCursor(-m.visibleRows())

	case "pgdown":
		return m.moveCursor(m.visibleRows())

	case "enter":
		if len(m.results) == 0 {
			return m, nil
		}
		// From the input, Enter moves to browsing; from browsing it exports.
		if m.mode == modeSearch {
			m.mode = modeBrowse
			m.input.Blur()
			return m, nil
		}
		m.status, m.statusOK = "exporting…", true
		return m, exportSession(m.results[m.cursor].Path)
	}

	// Everything else edits the query, which also returns focus to the input.
	if m.mode == modeBrowse {
		switch msg.String() {
		case "j":
			return m.moveCursor(1)
		case "k":
			return m.moveCursor(-1)
		case "g":
			m.cursor, m.offset = 0, 0
			return m, m.previewCmd()
		case "G":
			m.cursor = maxInt(0, len(m.results)-1)
			m.clampOffset()
			return m, m.previewCmd()
		case "/":
			m.mode = modeSearch
			m.input.Focus()
			return m, nil
		case "q":
			return m, tea.Quit
		}
		return m, nil
	}

	prev := m.input.Value()
	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)

	if m.input.Value() != prev {
		m.project, m.since = parseFilters(m.input.Value())
		m.queryID++
		return m, tea.Batch(cmd, waitDebounce(m.queryID, m.input.Value()))
	}
	return m, cmd
}

func (m Model) moveCursor(delta int) (tea.Model, tea.Cmd) {
	if len(m.results) == 0 {
		return m, nil
	}
	// Arrow keys navigate results even while typing, which avoids a mode switch
	// for the common case of picking the second or third hit.
	if m.mode == modeSearch {
		m.mode = modeBrowse
		m.input.Blur()
	}
	m.cursor = clamp(m.cursor+delta, 0, len(m.results)-1)
	m.clampOffset()
	return m, m.previewCmd()
}

func (m *Model) clampOffset() {
	rows := m.visibleRows()
	if m.cursor < m.offset {
		m.offset = m.cursor
	}
	if m.cursor >= m.offset+rows {
		m.offset = m.cursor - rows + 1
	}
	if m.offset < 0 {
		m.offset = 0
	}
}

func (m Model) previewCmd() tea.Cmd {
	if !m.showPreview || len(m.results) == 0 {
		return nil
	}
	return m.loadPreview(m.cursorChunk())
}

func (m Model) cursorChunk() search.ChunkID {
	if len(m.results) == 0 {
		return 0
	}
	return m.results[m.cursor].BestChunk
}

func clamp(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
