package index

// Driver registers the SQLite driver used by the index.
//
// Isolated in its own file with the sqlite_fts5 build tag documented in the
// Makefile: mattn/go-sqlite3 omits FTS5 by default, and without it the schema
// fails at runtime with "no such module: fts5".

import (
	"database/sql"
	"fmt"

	_ "github.com/mattn/go-sqlite3"
)

// DriverName is the driver Open should be given for lexical-only use.
const DriverName = "sqlite3"

// CheckFTS5 verifies the binary was built with FTS5 support, so the failure is
// reported clearly at startup rather than as a confusing schema error.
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
