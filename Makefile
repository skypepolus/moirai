ANANKE ?= ../ananke
CC ?= cc
CFLAGS ?= -O2
CFLAGS += -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=200809L -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE -I$(ANANKE)/include
LDLIBS = -lpthread -lsqlite3
C_BUILD_CC = $(if $(findstring Darwin,$(shell uname -s)),xcrun --sdk macosx clang,$(CC))
SRC = src/main.c src/coord.c src/wire.c src/json.c src/buf.c src/mcp.c src/schema.c src/registry.c src/wordpiece.c src/history.c
HDR = $(wildcard src/*.h) $(ANANKE)/include/moirae_wire.h
TOKENIZER_SRC = $(ANANKE)/src/ananke_bpe.c

.PHONY: all test release-check benchmark clean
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
CLIENT_TEST_SRC = tests/test_mcp_client.c src/mcp.c src/schema.c src/json.c src/buf.c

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
	python3 -m unittest tests.test_parity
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
	python3 -m unittest tests.test_parity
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
