package tui

import "github.com/charmbracelet/lipgloss"

// Adaptive colors so the UI is legible on light and dark terminals.
var (
	colAccent = lipgloss.AdaptiveColor{Light: "#5A4FCF", Dark: "#A78BFA"}
	colDim    = lipgloss.AdaptiveColor{Light: "#6B7280", Dark: "#9CA3AF"}
	colFaint  = lipgloss.AdaptiveColor{Light: "#9CA3AF", Dark: "#6B7280"}
	colMatch  = lipgloss.AdaptiveColor{Light: "#B45309", Dark: "#FBBF24"}
	colErr    = lipgloss.AdaptiveColor{Light: "#B91C1C", Dark: "#F87171"}
	colOK     = lipgloss.AdaptiveColor{Light: "#047857", Dark: "#34D399"}
)

var (
	styleTitle = lipgloss.NewStyle().Bold(true).Foreground(colAccent)

	stylePrompt = lipgloss.NewStyle().Foreground(colAccent).Bold(true)

	styleProject = lipgloss.NewStyle().Bold(true)

	styleDate = lipgloss.NewStyle().Foreground(colDim)

	styleMeta = lipgloss.NewStyle().Foreground(colFaint)

	styleExcerpt = lipgloss.NewStyle().Foreground(colDim)

	styleSelected = lipgloss.NewStyle().
			Background(lipgloss.AdaptiveColor{Light: "#EDE9FE", Dark: "#312E81"}).
			Bold(true)

	styleCursor = lipgloss.NewStyle().Foreground(colAccent).Bold(true)

	styleHelp = lipgloss.NewStyle().Foreground(colFaint)

	styleErr = lipgloss.NewStyle().Foreground(colErr)

	styleOK = lipgloss.NewStyle().Foreground(colOK)

	styleMatchLine = lipgloss.NewStyle().Foreground(colMatch)

	styleRole = lipgloss.NewStyle().Bold(true).Foreground(colAccent)

	styleDivider = lipgloss.NewStyle().Foreground(colFaint)

	styleStatus = lipgloss.NewStyle().Foreground(colDim)

	styleBadge = lipgloss.NewStyle().
			Foreground(lipgloss.AdaptiveColor{Light: "#FFFFFF", Dark: "#1F2937"}).
			Background(colAccent).
			Padding(0, 1).
			Bold(true)
)
