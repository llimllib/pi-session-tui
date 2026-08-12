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
