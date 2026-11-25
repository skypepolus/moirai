ANANKE ?= ../ananke
CC ?= cc
CFLAGS ?= -O2
CFLAGS += -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=200809L -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE -I$(ANANKE)/include
LDLIBS = -lpthread
SRC = src/main.c src/coord.c src/wire.c src/json.c src/buf.c
HDR = $(wildcard src/*.h) $(ANANKE)/include/moirae_wire.h

.PHONY: all test clean
all: build/moirai

build/moirai: $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDLIBS)

test: build/moirai
	python3 tests/test_gateway.py
	python3 tests/test_terminal.py
	python3 tests/test_ownership.py
	python3 -m unittest discover -s tests -p test_processes.py
	python3 -m unittest discover -s tests -p test_resources.py
	python3 -m unittest discover -s tests -p test_pressure.py
	python3 -m unittest discover -s tests -p test_mcp_orchestration.py
	python3 -m unittest discover -s tests -p test_maintenance.py
	python3 -m unittest discover -s tests -p test_history.py
	python3 -m unittest discover -s tests -p test_history_vectors.py
	python3 -m unittest discover -s tests -p test_history_evidence.py
	python3 -m unittest discover -s tests -p test_compaction.py
	python3 -m unittest discover -s tests -p test_history_mcp.py
	python3 -m unittest discover -s tests -p test_history_memory.py
	python3 -m unittest discover -s tests -p test_mcp.py
	MOIRAI_BIN=build/moirai python3 tests/test_gateway.py

clean:
	rm -rf build
