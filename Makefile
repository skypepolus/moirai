ANANKE ?= ../ananke
CC ?= cc
CFLAGS ?= -O2
CFLAGS += -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=200809L -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE -I$(ANANKE)/include
LDLIBS = -lpthread -lsqlite3
C_BUILD_CC = $(if $(findstring Darwin,$(shell uname -s)),xcrun --sdk macosx clang,$(CC))
SRC = src/main.c src/coord.c src/wire.c src/json.c src/buf.c src/mcp.c src/schema.c src/registry.c src/wordpiece.c src/history.c src/proc.c src/engine_gc.c src/compaction.c $(TOKENIZER_SRC)
HDR = $(wildcard src/*.h) $(ANANKE)/include/moirae_wire.h
TOKENIZER_SRC = $(ANANKE)/src/ananke_bpe.c

.PHONY: all test release-check benchmark clean ci-fast ci-sanitize asan tsan check-tables live
all: build/moirai build/moirai-reflection

build/moirai-token-count: src/token_count.c $(TOKENIZER_SRC) $(ANANKE)/include/ananke_tokenizer.h $(ANANKE)/include/ananke_vocab.h
	@mkdir -p build
	$(CC) $(CFLAGS) src/token_count.c $(TOKENIZER_SRC) -o $@

build/moirai-reflection: src/reflection_mcp.c src/json.c src/buf.c $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) src/reflection_mcp.c src/json.c src/buf.c -o $@ -lm

build/moirai: $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDLIBS)

PYTHON ?= python3
CLIENT_TEST_SRC = tests/test_mcp_client.c src/mcp.c src/proc.c src/schema.c src/json.c src/buf.c

build/test_mcp_client: $(CLIENT_TEST_SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(CLIENT_TEST_SRC) -o $@

test: build/moirai build/test_mcp_client
	state=$$(mktemp -d) && ./build/test_mcp_client "$(PYTHON)" "$(CURDIR)/tests/fake_mcp.py" "$$state"; status=$$?; rm -rf "$$state"; exit $$status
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
	python3 -m unittest tests.test_parity tests.test_engine_gc tests.test_template_tokens tests.test_compaction_parity
	python3 -m unittest tests.test_registry_parity tests.test_wordpiece_parity tests.test_history_native
	python3 -m unittest tests.test_reflection_mcp

release-check:
	python3 -m moirai --config moirai.qwen.json --check-config
	python3 -m unittest tests.test_gateway.GatewayTests.test_non_loopback_config_requires_authentication_and_origins
	python3 -m unittest tests.test_gateway.GatewayTests.test_authentication_and_origin_allowlist_are_enforced
	python3 -m unittest tests.test_gateway.GatewayTests.test_non_managed_continue_tool_round_trip_reuses_session
	python3 -m unittest tests.test_gateway.GatewayTests.test_stream_disconnect_drains_all_generation_events
	python3 -m unittest discover -s tests -p 'test_mcp_orchestration.py'
	mkdir -p build
	$(C_BUILD_CC) $(CFLAGS) $(SRC) -o build/moirai $(LDLIBS)
	./build/moirai --config moirai.qwen.json --check-config
	MOIRAI_BIN=build/moirai python3 tests/test_gateway.py
	python3 -m unittest tests.test_parity tests.test_engine_gc tests.test_template_tokens tests.test_compaction_parity
	$(C_BUILD_CC) $(CFLAGS) src/token_count.c $(TOKENIZER_SRC) -o build/moirai-token-count

benchmark:
	$(C_BUILD_CC) $(CFLAGS) $(SRC) -o build/moirai $(LDLIBS)
	python3 benchmarks/benchmark_gateways.py \
	  --workloads health,readiness,chat,reuse,stream,large,tool,mcp,history,disconnect \
	  --warmup 3 --runs 10 --output benchmarks/results/synthetic.jsonl
	python3 benchmarks/analyze_gateways.py \
	  --noise-percent 10 benchmarks/results/synthetic.jsonl \
	  > benchmarks/results/synthetic-report.json

clean:
	rm -rf build

# ---- continuous integration ---------------------------------------------------
# ci-fast needs no model weights: tests that need them skip themselves.
# live needs real weights and is run by hand or on a self-hosted runner.

ASAN_FLAGS = -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined
TSAN_FLAGS = -g -O1 -fno-omit-frame-pointer -fsanitize=thread

build/asan/moirai: $(SRC) $(HDR)
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(ASAN_FLAGS) $(SRC) -o $@ $(LDLIBS)

build/asan/test_mcp_client: $(CLIENT_TEST_SRC) $(HDR)
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(ASAN_FLAGS) $(CLIENT_TEST_SRC) -o $@

build/tsan/moirai: $(SRC) $(HDR)
	@mkdir -p build/tsan
	$(CC) $(CFLAGS) $(TSAN_FLAGS) $(SRC) -o $@ $(LDLIBS)

asan: build/asan/moirai build/asan/test_mcp_client
	state=$$(mktemp -d) && ./build/asan/test_mcp_client "$(PYTHON)" "$(CURDIR)/tests/fake_mcp.py" "$$state"; status=$$?; rm -rf "$$state"; exit $$status
	MOIRAI_BIN=build/asan/moirai $(PYTHON) tests/test_gateway.py
	MOIRAI_BIN=build/asan/moirai $(PYTHON) -m unittest tests.test_parity tests.test_registry_parity tests.test_engine_gc tests.test_compaction_parity
	MOIRAI_SANITIZE=asan $(PYTHON) -m unittest tests.test_reflection_mcp tests.test_wordpiece_parity tests.test_history_native

tsan: build/tsan/moirai
	TSAN_OPTIONS=halt_on_error=1:exitcode=66 MOIRAI_BIN=build/tsan/moirai $(PYTHON) tests/test_gateway.py
	TSAN_OPTIONS=halt_on_error=1:exitcode=66 MOIRAI_BIN=build/tsan/moirai $(PYTHON) -m unittest tests.test_parity
	TSAN_OPTIONS=halt_on_error=1:exitcode=66 MOIRAI_SANITIZE=tsan $(PYTHON) -m unittest tests.test_history_native.ConcurrentSearchTests

# The committed Unicode tables must match what the generator writes. Different
# Python Unicode versions legitimately differ, so those are skipped, not failed.
check-tables:
	@mkdir -p build
	@$(PYTHON) tools/gen_wordpiece_tables.py build/wordpiece_tables.check.h
	@if [ "$$(head -1 src/wordpiece_tables.h)" != "$$(head -1 build/wordpiece_tables.check.h)" ]; then \
	  echo "check-tables skipped: this Python's Unicode version differs from the committed tables"; \
	elif cmp -s src/wordpiece_tables.h build/wordpiece_tables.check.h; then \
	  echo "wordpiece tables are up to date"; \
	else echo "src/wordpiece_tables.h is stale: run tools/gen_wordpiece_tables.py"; exit 1; fi

ci-fast: test check-tables

ci-sanitize: asan tsan

# Real-model evaluations: Granite through the C gateway (history search and the
# reflection scratchpad). Fails if any case fails. Needs weights under ~/.moirae.
live: build/moirai build/moirai-reflection
	@mkdir -p benchmarks/results
	$(PYTHON) tests/e2e_granite.py --repeat 2 --output benchmarks/results/live-granite-$$(date +%Y%m%d-%H%M%S).jsonl
