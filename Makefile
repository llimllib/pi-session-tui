# -tags sqlite_fts5 is mandatory, not optional.
#
# mattn/go-sqlite3 omits FTS5 from its default build. Without this tag,
# "create virtual table ... using fts5" fails at runtime with the unhelpful
# error "no such module: fts5". Keeping the tag here (and nowhere else) means
# it cannot be lost to shell history.
TAGS := sqlite_fts5
GO   := go

BIN  := pss

# Stamped into the binary so a build from a working tree can be identified.
# Falls back to the source default when git is unavailable.
VERSION  := $(shell git describe --tags --dirty 2>/dev/null)
LDFLAGS  := $(if $(VERSION),-X main.Version=$(VERSION),)

.PHONY: all build test vet fmt check clean stats screenshot

all: build

build:
	$(GO) build -tags '$(TAGS)' -ldflags '$(LDFLAGS)' -o $(BIN) ./cmd/pss

test:
	$(GO) test -tags '$(TAGS)' ./...

vet:
	$(GO) vet -tags '$(TAGS)' ./...

fmt:
	gofmt -l -w .

# Fails if anything is unformatted, so CI catches it.
check: vet
	@out=$$(gofmt -l .); if [ -n "$$out" ]; then echo "unformatted:"; echo "$$out"; exit 1; fi
	$(GO) test -tags '$(TAGS)' ./...

stats: build
	./$(BIN) --stats

clean:
	rm -f $(BIN)

# Installs semantic search dependencies: the embedding model and the
# sqlite-lembed extension.
#
# We build sqlite-lembed from the landrix fork rather than using upstream's
# prebuilt binary. Upstream v0.0.1-alpha.8 has two bugs that kill the host
# process instead of returning an error:
#
#   - input over 512 tokens overflows a fixed-size batch (SIGSEGV, silent)
#   - invalid UTF-8 escapes as an uncaught C++ exception (SIGABRT)
#
# The fork (PRs #19 + #21 merged) bound-checks token count and ships a newer
# llama.cpp that tolerates malformed UTF-8. It also builds with Metal, which
# upstream's prebuilt binary lacked. Build takes ~15s.
DATA_DIR := $(HOME)/.local/share/pi-session-search
MODEL    := $(DATA_DIR)/all-MiniLM-L6-v2.Q8_0.gguf
EXT      := $(DATA_DIR)/lembed0.dylib

LEMBED_REPO := https://github.com/landrix/sqlite-lembed
LEMBED_SRC  := $(DATA_DIR)/src/sqlite-lembed
MODEL_URL   := https://huggingface.co/leliuga/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2.Q8_0.gguf?download=true

.PHONY: setup setup-check
setup: $(MODEL) $(EXT) setup-check

$(MODEL):
	@mkdir -p $(DATA_DIR)
	curl -fsSL -o $@ "$(MODEL_URL)"

# Built statically so the result is one self-contained file: a shared build
# leaves lembed0.dylib at 69KB with @rpath deps on six sibling libggml dylibs.
$(EXT):
	@mkdir -p $(DATA_DIR)/src
	test -d $(LEMBED_SRC) || git clone --depth 1 $(LEMBED_REPO) $(LEMBED_SRC)
	cd $(LEMBED_SRC) && git submodule update --init --depth 1 vendor/llama.cpp
	cd $(LEMBED_SRC) && cmake -B build -DCMAKE_BUILD_TYPE=Release \
		-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF
	cd $(LEMBED_SRC) && cmake --build build -j8
	cp $(LEMBED_SRC)/build/bin/lembed0.dylib $@

# Fails if the installed extension is the crashing upstream build.
setup-check:
	@python3 -c "import sqlite3,sys; \
	 d=sqlite3.connect(':memory:'); d.enable_load_extension(True); \
	 d.load_extension('$(EXT)'); \
	 v=d.execute('select lembed_version()').fetchone()[0]; \
	 print('lembed:', v); \
	 sys.exit(0 if 'landrix' in v else 1)" \
	 || (echo "ERROR: $(EXT) is not the patched fork; run 'rm $(EXT) && make setup'" && exit 1)
	@ls -lh $(DATA_DIR)/*.gguf $(DATA_DIR)/*.dylib

# Prints what the real binary displays, for debugging layout.
# Requires: pip install -r requirements-dev.txt
screenshot: build
	python3 scripts/screenshot.py $(ARGS)
