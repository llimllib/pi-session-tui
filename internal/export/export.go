// Package export renders a pi session to Markdown.
//
// When the session-transcript skill is installed, its script does the work. That
// script already handles tool-output clipping, size budgeting, and thinking
// blocks -- around 700 lines of behaviour that would be a poor use of effort to
// reimplement. A built-in renderer covers the case where it is absent.
package export

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/llimllib/pi-session-search/internal/session"
)

// scriptCandidates are searched in order for the transcript renderer.
func scriptCandidates() []string {
	var out []string
	if p := os.Getenv("PSS_TRANSCRIPT_SCRIPT"); p != "" {
		out = append(out, p)
	}
	if home, err := os.UserHomeDir(); err == nil {
		out = append(out,
			filepath.Join(home, ".local", "skills", "session-transcript", "session-to-markdown.py"),
			filepath.Join(home, ".claude", "skills", "session-transcript", "session-to-markdown.py"),
			filepath.Join(home, ".pi", "agent", "skills", "session-transcript", "session-to-markdown.py"),
		)
	}
	return out
}

// FindScript returns the transcript script path, or "" when none is installed.
func FindScript() string {
	for _, p := range scriptCandidates() {
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			return p
		}
	}
	return ""
}

// Options configures an export.
type Options struct {
	// MaxOutputLines clips tool output. 0 means unlimited. Tool output typically
	// dwarfs the conversation, so the script's default of 20 is usually right.
	MaxOutputLines int
	// Thinking includes thinking blocks.
	Thinking bool
	// OutDir is where the file is written; defaults to the working directory.
	OutDir string
}

// Result describes a completed export.
type Result struct {
	Path       string
	Bytes      int
	UsedScript string // "" when the built-in renderer was used
}

// Session exports one session to a Markdown file.
func Session(ctx context.Context, sessionPath string, opts Options) (Result, error) {
	s, err := session.Parse(sessionPath)
	if err != nil {
		return Result{}, err
	}

	outPath := filepath.Join(opts.OutDir, Filename(s))

	if script := FindScript(); script != "" {
		if err := runScript(ctx, script, sessionPath, outPath, opts); err == nil {
			fi, statErr := os.Stat(outPath)
			if statErr == nil {
				return Result{Path: outPath, Bytes: int(fi.Size()), UsedScript: script}, nil
			}
		}
		// Fall through to the built-in renderer: a missing python3, or a script
		// whose flags have changed, should not block an export.
	}

	md := Render(s)
	if err := os.WriteFile(outPath, []byte(md), 0o644); err != nil {
		return Result{}, err
	}
	return Result{Path: outPath, Bytes: len(md)}, nil
}

func runScript(ctx context.Context, script, sessionPath, outPath string, opts Options) error {
	args := []string{script, sessionPath, "-o", outPath}
	if opts.MaxOutputLines > 0 {
		args = append(args, "-n", fmt.Sprint(opts.MaxOutputLines))
	}
	if opts.Thinking {
		args = append(args, "--thinking")
	}
	cmd := exec.CommandContext(ctx, "python3", args...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("%s: %v: %s", filepath.Base(script), err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

// Filename builds a descriptive, filesystem-safe name for a session export.
func Filename(s *session.Session) string {
	project := sanitizeName(s.Project())
	date := s.StartedAt.Format("2006-01-02")
	if s.StartedAt.IsZero() {
		date = time.Now().Format("2006-01-02")
	}
	short := s.ID
	if len(short) > 8 {
		short = short[:8]
	}
	return fmt.Sprintf("%s-%s-%s.md", project, date, short)
}

// sanitizeName makes a project name safe for a filename. Project names contain
// a slash (parent/basename), which would otherwise be read as a directory.
func sanitizeName(s string) string {
	repl := func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9':
			return r
		case r == '-', r == '_', r == '.':
			return r
		default:
			return '-'
		}
	}
	out := strings.Map(repl, s)
	for strings.Contains(out, "--") {
		out = strings.ReplaceAll(out, "--", "-")
	}
	out = strings.Trim(out, "-.")
	if out == "" {
		return "session"
	}
	return out
}

// Render is the built-in Markdown renderer, used when the transcript script is
// unavailable.
//
// Deliberately minimal: it emits the conversation and notes tool calls without
// their output. Tool results are the bulk of a session's bytes and reproducing
// the script's clipping logic here would duplicate work for little gain.
func Render(s *session.Session) string {
	var b strings.Builder

	fmt.Fprintf(&b, "# %s\n\n", s.Project())
	fmt.Fprintf(&b, "- **Session:** `%s`\n", s.ID)
	fmt.Fprintf(&b, "- **Directory:** `%s`\n", s.CWD)
	if !s.StartedAt.IsZero() {
		fmt.Fprintf(&b, "- **Started:** %s\n", s.StartedAt.Format(time.RFC1123))
	}
	fmt.Fprintf(&b, "- **Messages:** %d\n\n", len(s.Messages))
	b.WriteString("---\n\n")

	for _, m := range s.Messages {
		switch m.Role {
		case session.RoleUser:
			b.WriteString("## User\n\n")
		case session.RoleAssistant:
			b.WriteString("## Assistant\n\n")
		default:
			continue // tool results omitted; see the doc comment
		}
		for _, blk := range m.Content {
			switch blk.Type {
			case session.BlockText:
				if t := strings.TrimSpace(blk.Text); t != "" {
					b.WriteString(t)
					b.WriteString("\n\n")
				}
			case session.BlockToolCall:
				b.WriteString("_[tool call]_\n\n")
			}
		}
	}

	if s.SkippedLines > 0 {
		fmt.Fprintf(&b, "---\n\n_%d unparseable line(s) skipped._\n", s.SkippedLines)
	}
	return b.String()
}
