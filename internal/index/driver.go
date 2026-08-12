package index

// Driver registration.
//
// Two build requirements are enforced here rather than left to a developer's
// shell history:
//
//   - -tags sqlite_fts5: mattn/go-sqlite3 omits FTS5 by default, and without it
//     the schema fails at runtime with "no such module: fts5".
//   - sqlite-vec is linked in via the Go bindings; sqlite-lembed is loaded at
//     runtime from a dylib, because it is distributed as a prebuilt binary.

import (
	"database/sql"
	"fmt"
	"sync"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
	"github.com/mattn/go-sqlite3"
)

// DriverName is the driver for lexical-only use.
const DriverName = "sqlite3"

// SemanticDriverName is the driver with sqlite-vec and sqlite-lembed attached.
const SemanticDriverName = "sqlite3_semantic"

var (
	regOnce sync.Once
	regErr  error
)

// RegisterSemanticDriver registers a driver that loads the sqlite-lembed
// extension from extPath, with sqlite-vec linked in.
//
// Registration is process-global and can only happen once, hence sync.Once:
// database/sql panics on a duplicate driver name. Callers may invoke this more
// than once with the same path; the first call wins.
func RegisterSemanticDriver(extPath string) error {
	regOnce.Do(func() {
		// sqlite-vec registers itself as an auto-extension on every new
		// connection. macOS deprecates process-global auto extensions, but the
		// mechanism still works and is what the bindings provide.
		sqlite_vec.Auto()

		sql.Register(SemanticDriverName, &sqlite3.SQLiteDriver{
			Extensions: []string{extPath},
		})
	})
	return regErr
}

// CheckFTS5 verifies the binary was built with FTS5 support, so that a missing
// build tag is reported clearly at startup instead of as a schema error.
func CheckFTS5() error {
	db, err := sql.Open(DriverName, ":memory:")
	if err != nil {
		return err
	}
	defer db.Close()
	if _, err := db.Exec(`CREATE VIRTUAL TABLE t USING fts5(x)`); err != nil {
		return fmt.Errorf("this binary lacks FTS5 support (build with -tags sqlite_fts5): %w", err)
	}
	return nil
}
