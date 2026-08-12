package embed

import "runtime"

// extensionFile is the sqlite-lembed shared library name for this platform.
//
// sqlite-lembed publishes prebuilt binaries for macOS (arm64, x86_64), Linux
// x86_64, and Windows. Only the filename differs; the SQL interface is the same.
func extensionFile() string {
	switch runtime.GOOS {
	case "darwin":
		return "lembed0.dylib"
	case "windows":
		return "lembed0.dll"
	default:
		return "lembed0.so"
	}
}
