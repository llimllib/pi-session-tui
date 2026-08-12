# -tags sqlite_fts5 is mandatory, not optional.
#
# mattn/go-sqlite3 omits FTS5 from its default build. Without this tag,
# "create virtual table ... using fts5" fails at runtime with the unhelpful
# error "no such module: fts5". Keeping the tag here (and nowhere else) means
# it cannot be lost to shell history.
TAGS := sqlite_fts5
GO   := go

BIN  := pss

.PHONY: all build test vet fmt check clean stats

all: check build

build:
	$(GO) build -tags '$(TAGS)' -o $(BIN) ./cmd/pss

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

# Downloads the embedding model and the sqlite-lembed extension.
# Both are gitignored binaries, ~27MB total.
DATA_DIR := $(HOME)/.local/share/pi-session-search
MODEL    := $(DATA_DIR)/all-MiniLM-L6-v2.Q8_0.gguf
EXT      := $(DATA_DIR)/lembed0.dylib

LEMBED_VERSION := 0.0.1-alpha.8
LEMBED_URL := https://github.com/asg017/sqlite-lembed/releases/download/v$(LEMBED_VERSION)/sqlite-lembed-$(LEMBED_VERSION)-loadable-macos-aarch64.tar.gz
MODEL_URL  := https://huggingface.co/leliuga/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2.Q8_0.gguf?download=true

.PHONY: setup
setup: $(MODEL) $(EXT)
	@echo "semantic search ready:"
	@ls -lh $(DATA_DIR)

$(MODEL):
	@mkdir -p $(DATA_DIR)
	curl -fsSL -o $@ "$(MODEL_URL)"

$(EXT):
	@mkdir -p $(DATA_DIR)
	curl -fsSL "$(LEMBED_URL)" | tar xz -C $(DATA_DIR) lembed0.dylib
