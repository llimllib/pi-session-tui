package tui

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
)

// Layout accounting.
//
// View must emit exactly m.height lines. Emitting more makes the terminal
// scroll, which pushes the header and the input box off the top of the screen --
// the UI still works but appears to have lost its search box.
//
// Each result occupies resultLines lines (metadata, then the matching excerpt),
// so the number of results that fit is the available line budget divided by
// resultLines. Conflating the two is what caused that overflow.
const (
	headerLines = 3 // title, input, blank
	footerLines = 1 // status line
	resultLines = 2 // per result: metadata + excerpt
	minResults  = 1
)

// bodyLines is the vertical budget for the result list, after fixed chrome and
// the preview pane.
func (m Model) bodyLines() int {
	n := m.height - headerLines - footerLines
	if m.showPreview {
		n -= m.previewHeight()
	}
	if n < resultLines {
		return resultLines
	}
	return n
}

// visibleRows is how many results fit on screen.
func (m Model) visibleRows() int {
	return maxInt(minResults, m.bodyLines()/resultLines)
}

// previewHeight includes the divider line.
func (m Model) previewHeight() int {
	// Never take so much that no result is visible.
	budget := m.height - headerLines - footerLines - resultLines
	h := clamp(m.height/3, 5, 13)
	if h > budget {
		h = budget
	}
	if h < 0 {
		h = 0
	}
	return h
}

func (m Model) View() string {
	if m.width == 0 || m.height == 0 {
		return "loading…"
	}

	var sections []string
	if m.showHelp {
		sections = []string{m.helpView()}
	} else {
		sections = []string{m.headerView(), m.resultsView()}
		if m.showPreview {
			sections = append(sections, m.previewView())
		}
		sections = append(sections, m.footerView())
	}

	return fitHeight(strings.Join(sections, "\n"), m.height)
}

// fitHeight forces output to exactly h lines.
//
// Bubble Tea does not clip: any extra line makes the terminal scroll, which
// pushes the header and the search input off the top of the screen. Rather than
// trust every section to budget perfectly -- one off-by-one anywhere breaks the
// whole view -- this enforces the invariant in one place.
//
// The footer is kept when clipping is needed, because it carries the status and
// key hints. Excess is dropped from just above it, which is the padded region of
// the result list or the preview.
func fitHeight(s string, h int) string {
	if h <= 0 {
		return ""
	}
	lines := strings.Split(strings.TrimSuffix(s, "\n"), "\n")
	switch {
	case len(lines) == h:
		// exact
	case len(lines) < h:
		for len(lines) < h {
			lines = append(lines, "")
		}
	default:
		// Keep the first h-1 lines and the last line (the footer).
		keep := append([]string{}, lines[:h-1]...)
		lines = append(keep, lines[len(lines)-1])
	}
	return strings.Join(lines, "\n")
}

func (m Model) headerView() string {
	var badges []string
	if m.semanticOn {
		badges = append(badges, "hybrid")
	} else {
		badges = append(badges, "lexical")
	}
	if m.project != "" {
		badges = append(badges, "project:"+m.project)
	}
	if m.since != "" {
		badges = append(badges, "since:"+m.since)
	}

	if m.indexing {
		p := m.indexProg
		if p.Total > 0 {
			badges = append(badges,
				fmt.Sprintf("indexing %d%%", p.Done*100/p.Total))
		} else {
			badges = append(badges, "indexing")
		}
	}

	title := "pi session search"
	right := strings.Join(badges, " · ")

	var head string
	switch {
	case m.width < 20:
		head = styleTitle.Render(truncate(title, m.width))
	case m.width < len(title)+len(right)+2:
		// No room for both: the badges matter more than the title.
		head = styleMeta.Render(truncate(right, m.width))
	default:
		gap := m.width - len(title) - len(right)
		head = styleTitle.Render(title) + strings.Repeat(" ", gap) + styleMeta.Render(right)
	}

	prompt := stylePrompt.Render("› ") + m.input.View()
	return head + "\n" + truncateStyled(prompt, m.width)
}

func (m Model) resultsView() string {
	if m.err != nil {
		return styleErr.Render(truncate("error: "+m.err.Error(), m.width))
	}
	if m.input.Value() == "" {
		return m.emptyStateView()
	}
	if m.searching && len(m.results) == 0 {
		return styleMeta.Render(truncate("  searching…", m.width))
	}
	if len(m.results) == 0 {
		return styleMeta.Render(
			truncate(fmt.Sprintf("  no results for %q", m.lastQuery), m.width))
	}

	rows := m.visibleRows()
	end := minInt(m.offset+rows, len(m.results))

	var out []string
	for i := m.offset; i < end; i++ {
		out = append(out, strings.Split(m.resultRow(i, i == m.cursor), "\n")...)
	}
	// Pad to the full budget in lines, so the layout does not jump as the result
	// count changes, and trim in case a row rendered more lines than expected.
	budget := m.bodyLines()
	for len(out) < budget {
		out = append(out, "")
	}
	return strings.Join(out[:budget], "\n")
}

// resultRow renders one result as two lines: metadata, then the matching text.
//
// Every line is truncated to the terminal width. Overflow wraps in the terminal
// and corrupts the layout, which is worse than losing the tail of a project name.
func (m Model) resultRow(i int, selected bool) string {
	r := m.results[i]
	w := m.width

	// Below this there is no room for two columns; show just the project.
	if w < 24 {
		mark := "  "
		if selected {
			mark = "❯ "
		}
		line1 := truncate(mark+r.Project, w)
		line2 := truncate("  "+collapse(r.BestText), w)
		if selected {
			return styleSelected.Render(padRight(line1, w)) + "\n" + styleExcerpt.Render(line2)
		}
		return line1 + "\n" + styleExcerpt.Render(line2)
	}

	meta := fmt.Sprintf("%s  %3d msg", r.Date(), r.NumMsgs)
	if m.showDebug {
		meta = fmt.Sprintf("%s  %.4f  %s", r.Date(), r.Score, ranksString(r.Ranks))
	}
	if len(meta) > w-12 {
		meta = r.Date() // drop the counts before sacrificing the name
	}

	// 2 for the cursor, 2 minimum gap between columns.
	projWidth := w - len(meta) - 4
	proj := truncate(r.Project, maxInt(6, projWidth))

	gap := w - lipgloss.Width(proj) - len(meta) - 2
	if gap < 1 {
		gap = 1
	}

	body := proj + strings.Repeat(" ", gap) + meta
	excerpt := collapse(r.BestText)
	if excerpt == "" {
		excerpt = r.Preview
	}
	line2 := "    " + styleExcerpt.Render(truncate(excerpt, maxInt(4, w-4)))

	if selected {
		return styleCursor.Render("❯ ") + styleSelected.Render(padRight(body, w-2)) + "\n" + line2
	}
	return "  " + styleProject.Render(proj) + strings.Repeat(" ", gap) +
		styleDate.Render(meta) + "\n" + line2
}

func (m Model) previewView() string {
	h := m.previewHeight()
	div := styleDivider.Render(strings.Repeat("─", maxInt(1, m.width)))

	if len(m.results) == 0 {
		return div + "\n" + strings.Repeat("\n", maxInt(0, h-1))
	}
	r := m.results[m.cursor]

	var b strings.Builder
	b.WriteString(div + "\n")
	b.WriteString(styleMeta.Render(truncate(r.CWD, m.width)) + "\n")

	used := 2
	if len(m.preview) == 0 {
		b.WriteString(styleExcerpt.Render(truncate(collapse(r.BestText), m.width)) + "\n")
		used++
	}
	for _, cm := range m.preview {
		if used >= h {
			break
		}
		label := "assistant"
		if cm.Role == "user" {
			label = "user"
		}
		marker := ""
		if cm.IsMatch {
			marker = "▸ "
		}
		// Budget: marker + "label: " + text, all within the width.
		avail := m.width - len(marker) - len(label) - 2
		if avail < 4 {
			// Too narrow for a label; show the text alone.
			b.WriteString(styleExcerpt.Render(truncate(collapse(cm.Text), m.width)) + "\n")
			used++
			continue
		}
		text := truncate(collapse(cm.Text), avail)
		line := marker + label + ": " + text
		if cm.IsMatch {
			line = styleMatchLine.Render(marker) + styleRole.Render(label+": ") +
				styleMatchLine.Render(text)
		} else {
			line = styleRole.Render(label+": ") + styleExcerpt.Render(text)
		}
		b.WriteString(line + "\n")
		used++
	}
	for ; used < h; used++ {
		b.WriteString("\n")
	}
	return b.String()
}

func (m Model) footerView() string {
	if m.status != "" {
		st := styleErr
		if m.statusOK {
			st = styleOK
		}
		return st.Render(truncate(m.status, m.width))
	}

	var left string
	switch {
	case m.searching:
		left = "searching…"
	case len(m.results) > 0:
		left = fmt.Sprintf("%d session%s in %s",
			len(m.results), plural(len(m.results)), m.elapsed.Round(time.Microsecond))
		if m.cursor > 0 || len(m.results) > m.visibleRows() {
			left += fmt.Sprintf("  ·  %d/%d", m.cursor+1, len(m.results))
		}
	case m.indexing:
		p := m.indexProg
		if p.Total > 0 {
			left = fmt.Sprintf("indexing %d/%d files · %d chunks · searchable now",
				p.Done, p.Total, m.stats.Chunks)
		} else {
			left = "indexing…"
		}
	default:
		left = fmt.Sprintf("%d sessions · %d chunks", m.stats.Sessions, m.stats.Chunks)
	}
	if m.indexUpdates > 0 {
		left += fmt.Sprintf("  ·  +%d updated", m.indexUpdates)
	}

	hint := "↑↓ move · enter export · tab preview · ? help"
	if m.mode == modeSearch {
		hint = "type to search · ↑↓ results · esc quit"
	}

	gap := m.width - len(left) - lipgloss.Width(hint)
	if gap < 2 {
		return styleStatus.Render(truncate(left, m.width))
	}
	return styleStatus.Render(left) + strings.Repeat(" ", gap) + styleHelp.Render(hint)
}

func (m Model) emptyStateView() string {
	rows := m.visibleRows()
	w := m.width

	if m.indexing {
		lines := []string{""}
		if m.indexReason != "" {
			lines = append(lines,
				styleMeta.Render(truncate("  "+m.indexReason, w)), "")
		}
		p := m.indexProg
		if p.Total > 0 {
			lines = append(lines,
				styleOK.Render(truncate(fmt.Sprintf("  Indexing %d of %d sessions…",
					p.Done, p.Total), w)),
				styleMeta.Render(truncate(progressBar(p.Done, p.Total, minInt(40, w-4)), w)))
		} else {
			lines = append(lines, styleOK.Render(truncate("  Starting…", w)))
		}
		lines = append(lines, "",
			styleMeta.Render(truncate("  You can search already; results improve", w)),
			styleMeta.Render(truncate("  as indexing proceeds.", w)))
		for len(lines) < rows {
			lines = append(lines, "")
		}
		return strings.Join(lines[:rows], "\n")
	}

	lines := []string{
		"",
		styleMeta.Render(truncate(fmt.Sprintf("  Search %d sessions (%d chunks).",
			m.stats.Sessions, m.stats.Chunks), w)),
		"",
	}
	if m.semanticOn {
		lines = append(lines,
			styleMeta.Render(truncate("  Hybrid: keywords for exact terms,", w)),
			styleMeta.Render(truncate("  embeddings for meaning.", w)))
	} else {
		lines = append(lines,
			styleErr.Render(truncate("  Semantic search unavailable.", w)),
			styleMeta.Render(truncate("  Run 'make setup' to enable it.", w)))
	}
	lines = append(lines, "",
		styleMeta.Render(truncate("  Filters: /project NAME  /since DATE", w)))

	for len(lines) < rows {
		lines = append(lines, "")
	}
	return strings.Join(lines[:rows], "\n")
}

func (m Model) helpView() string {
	rows := [][2]string{
		{"type", "edit the query; search runs after a short pause"},
		{"↑ ↓ ctrl+p ctrl+n", "move between results"},
		{"j / k", "move between results (browse mode)"},
		{"g / G", "jump to first / last result"},
		{"pgup / pgdn", "page through results"},
		{"enter", "input: browse results; browse: export to Markdown"},
		{"tab", "toggle the preview pane"},
		{"ctrl+d", "toggle ranking debug"},
		{"/", "return to the query input"},
		{"/project NAME", "restrict to one project"},
		{"/since YYYY-MM-DD", "restrict by date"},
		{"?", "toggle this help (browse mode)"},
		{"esc", "close help, leave browse mode, or quit"},
		{"ctrl+c, q", "quit"},
	}

	var b strings.Builder
	b.WriteString(styleTitle.Render(truncate("pi session search — keys", m.width)) + "\n\n")
	for _, r := range rows {
		key := r[0]
		// Badge padding costs two columns; keep the whole line within the width.
		avail := m.width - len(key) - 5
		if avail < 4 {
			b.WriteString(truncate("  "+key, m.width) + "\n")
			continue
		}
		b.WriteString("  " + styleBadge.Render(key) + " " +
			styleMeta.Render(truncate(r[1], avail)) + "\n")
	}
	b.WriteString("\n" + styleHelp.Render(truncate("  press ? or esc to return", m.width)) + "\n")
	return b.String()
}

// ranksString renders per-ranker positions deterministically.
func ranksString(ranks map[string]int) string {
	if len(ranks) == 0 {
		return ""
	}
	names := make([]string, 0, len(ranks))
	for k := range ranks {
		names = append(names, k)
	}
	sort.Strings(names)
	parts := make([]string, 0, len(names))
	for _, n := range names {
		parts = append(parts, fmt.Sprintf("%s:%d", n[:3], ranks[n]))
	}
	return strings.Join(parts, " ")
}

func collapse(s string) string { return strings.Join(strings.Fields(s), " ") }

func truncate(s string, n int) string {
	if n <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	if n == 1 {
		return "…"
	}
	return string(r[:n-1]) + "…"
}

func padRight(s string, n int) string {
	if d := n - lipgloss.Width(s); d > 0 {
		return s + strings.Repeat(" ", d)
	}
	return s
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// stripANSI removes styling so a selected row can be re-rendered with a
// background applied uniformly.
func stripANSI(s string) string {
	var b strings.Builder
	inEsc := false
	for _, r := range s {
		switch {
		case r == '\x1b':
			inEsc = true
		case inEsc && r == 'm':
			inEsc = false
		case !inEsc:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// truncateStyled clips a string that already contains ANSI styling, by measuring
// visible width. Used for the text input, whose view we do not control.
func truncateStyled(s string, n int) string {
	if lipgloss.Width(stripANSI(s)) <= n {
		return s
	}
	return truncate(stripANSI(s), n)
}

// visibleWidth returns the display width of a line, ignoring ANSI styling.
// Used by tests to assert the view never exceeds the terminal width.
func visibleWidth(s string) int {
	return lipgloss.Width(stripANSI(s))
}

// progressBar renders a simple bar, indented to match surrounding text.
func progressBar(done, total, width int) string {
	if width < 6 || total <= 0 {
		return ""
	}
	inner := width - 2
	filled := done * inner / total
	if filled > inner {
		filled = inner
	}
	return "  [" + strings.Repeat("=", filled) + strings.Repeat(" ", inner-filled) + "]"
}
