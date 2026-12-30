ANANKE ?= ../ananke
CC ?= cc
CFLAGS ?= -O2
CFLAGS += -std=c99 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=200809L -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE -I$(ANANKE)/include -Ithird_party/sqlite
LDLIBS = -lpthread
SQLITE_SRC = third_party/sqlite/sqlite3.c
SQLITE_HDR = third_party/sqlite/sqlite3.h
C_BUILD_CC = $(if $(findstring Darwin,$(shell uname -s)),xcrun --sdk macosx clang,$(CC))
SRC = src/main.c src/coord.c src/wire.c src/json.c src/buf.c src/mcp.c src/schema.c src/registry.c src/wordpiece.c src/history.c src/proc.c src/engine_gc.c src/compaction.c src/retrieval.c src/images.c src/settings.c src/events.c src/wakeups.c src/qwen_tools.c src/muse_tools.c src/conversations.c src/conversation_fork.c src/approvals.c src/native.c src/ipc.c src/supervisor.c $(TOKENIZER_SRC) $(SQLITE_SRC)
HDR = $(wildcard src/*.h) $(ANANKE)/include/moirae_wire.h $(SQLITE_HDR)
TOKENIZER_SRC = $(ANANKE)/src/ananke_bpe.c

.PHONY: all test release-check benchmark clean ci-fast ci-sanitize asan tsan check-tables live fuzz
all: build/moirai build/moirai-reflection build/moirai-timers build/moirai-clock build/moirai-proxy build/moirai-chat

build/moirai-token-count: src/token_count.c $(TOKENIZER_SRC) $(ANANKE)/include/ananke_tokenizer.h $(ANANKE)/include/ananke_vocab.h
	@mkdir -p build
	$(CC) $(CFLAGS) src/token_count.c $(TOKENIZER_SRC) -o $@

build/moirai-reflection: src/reflection_mcp.c src/json.c src/buf.c $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) src/reflection_mcp.c src/json.c src/buf.c -o $@ -lm

build/moirai-timers: src/timers_mcp.c src/json.c src/buf.c $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) src/timers_mcp.c src/json.c src/buf.c -o $@ -lm

build/moirai-clock: src/clock_mcp.c src/json.c src/buf.c $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) src/clock_mcp.c src/json.c src/buf.c -o $@ -lm

build/moirai: $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDLIBS)

PYTHON ?= python3
CLIENT_TEST_SRC = tests/test_mcp_client.c src/mcp.c src/proc.c src/schema.c src/json.c src/buf.c
CHATFRAME_TEST_SRC = tests/test_chatframe.c src/chatframe.c

build/test_mcp_client: $(CLIENT_TEST_SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) $(CLIENT_TEST_SRC) -o $@

build/test_chatframe: $(CHATFRAME_TEST_SRC) src/*.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(CHATFRAME_TEST_SRC) -o $@

test: build/moirai build/moirai-proxy build/moirai-chat build/moirai-timers build/moirai-clock build/test_mcp_client build/test_chatframe
	state=$$(mktemp -d) && ./build/test_mcp_client "$(PYTHON)" "$(CURDIR)/tests/fake_mcp.py" "$$state"; status=$$?; rm -rf "$$state"; exit $$status
	./build/test_chatframe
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
	python3 -m unittest discover -s tests -p test_filehash.py
	python3 -m unittest discover -s tests -p test_paths.py
	python3 -m unittest discover -s tests -p test_history_evidence.py
	python3 -m unittest discover -s tests -p test_compaction.py
	python3 -m unittest discover -s tests -p test_retrieval.py
	python3 -m unittest discover -s tests -p test_history_mcp.py
	python3 -m unittest discover -s tests -p test_history_memory.py
	python3 -m unittest discover -s tests -p test_mcp.py
	MOIRAI_BIN=build/moirai python3 tests/test_gateway.py
	python3 -m unittest tests.test_parity tests.test_engine_gc tests.test_template_tokens tests.test_compaction_parity
	python3 -m unittest tests.test_registry_parity tests.test_wordpiece_parity tests.test_history_native
	python3 -m unittest tests.test_reflection_mcp tests.test_timers_mcp tests.test_clock_mcp tests.test_wakeups tests.test_images
	python3 -m unittest tests.test_model_registry tests.test_chat_template_oracle
	python3 -m unittest tests.test_settings tests.test_settings_parity tests.test_tool_events tests.test_qwen_tools
	python3 -m unittest tests.test_conversations_api tests.test_chat_client tests.test_client_tools tests.test_client_tool_framing tests.test_managed_client_tools tests.test_approvals tests.test_dashboard_socket tests.test_switch
	python3 -m unittest tests.test_benchmarks
	python3 -m unittest tests.test_chat_c
	python3 -m unittest tests.test_native tests.test_native_recorded tests.test_proxy
	python3 -m unittest tests.test_proxy_c
	TEST_PROXY_PROGRAM=c python3 -m unittest tests.test_proxy
	TEST_PROXY_GATEWAY=c python3 -m unittest tests.test_proxy
	python3 tests/check_fixture_leaks.py
release-check:
	python3 -m moirai --config moirai.qwen.json --check-config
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

# ---- installing under $MOIRAI_PATH ----------------------------------------------
# Copies what is already built (it never builds) to $(PREFIX)/bin: the gateway and its MCP servers, and the chat
# client, which is Python (standard library only), and the C OpenAI proxy: the client's sources go to
# $(PREFIX)/lib/moirai-chat/moirai_chat; binaries moirai-chat (a launcher) and moirai-proxy go to $(PREFIX)/bin.
# install-proxy-python remains for reference-implementation parity tests.
# PREFIX is $MOIRAI_PATH when that is set (an absolute path; empty means the default), else .moirai under
# $MYTH_OF_ER_HOME (the suite's stand-in for $HOME), else ~/.moirai.
PREFIX ?= $(if $(MOIRAI_PATH),$(MOIRAI_PATH),$(if $(MYTH_OF_ER_HOME),$(MYTH_OF_ER_HOME)/.moirai,$(HOME)/.moirai))
INSTALLED = moirai moirai-reflection moirai-timers moirai-clock
CLIENT_PY = moirai/chat.py moirai/client_tools.py moirai/native_client.py moirai/native_wire.py
CLIENT_DIR = $(PREFIX)/lib/moirai-chat/moirai_chat
PROXY_PY = moirai/proxy.py moirai/native_wire.py
PROXY_DIR = $(PREFIX)/lib/moirai-proxy/moirai_proxy

.PHONY: install install-client install-client-python install-proxy install-proxy-python uninstall
install: install-client install-proxy
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@for f in $(INSTALLED); do test -x "build/$$f" || { echo "build/$$f is not built: run make all"; exit 1; }; done
	@mkdir -p "$(PREFIX)/bin"
	@for f in $(INSTALLED); do install -m 755 "build/$$f" "$(PREFIX)/bin/$$f" && echo "installed $(PREFIX)/bin/$$f"; done

build/moirai-chat: src/chat.c src/chatframe.c src/json.c src/buf.c src/web.c src/*.h
	@mkdir -p build
	$(CC) $(CFLAGS) src/chat.c src/chatframe.c src/json.c src/buf.c src/web.c $(LDLIBS) -o $@

install-client: build/moirai-chat
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@mkdir -p "$(PREFIX)/bin"
	@install -m 755 build/moirai-chat "$(PREFIX)/bin/moirai-chat" && echo "installed $(PREFIX)/bin/moirai-chat"
	@rm -rf "$(CLIENT_DIR)"

install-client-python:
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@rm -rf "$(CLIENT_DIR)"
	@mkdir -p "$(CLIENT_DIR)" "$(PREFIX)/bin"
	@install -m 644 $(CLIENT_PY) "$(CLIENT_DIR)/"
	@: > "$(CLIENT_DIR)/__init__.py"
	@install -m 755 moirai-chat.sh "$(PREFIX)/bin/moirai-chat" && echo "installed $(PREFIX)/bin/moirai-chat"

build/moirai-proxy: src/proxy.c src/json.c src/buf.c src/ipc.c src/*.h
	@mkdir -p build
	$(CC) $(CFLAGS) src/proxy.c src/json.c src/buf.c src/ipc.c -o $@

install-proxy: build/moirai-proxy
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@mkdir -p "$(PREFIX)/bin"
	@install -m 755 build/moirai-proxy "$(PREFIX)/bin/moirai-proxy" && echo "installed $(PREFIX)/bin/moirai-proxy"
	@rm -rf "$(PROXY_DIR)" "$(PREFIX)/lib/moirai-proxy/moirai_proxy_main.py"

# Reference implementation, used by Python/C parity work. The normal install uses the C binary above.
install-proxy-python:
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@rm -rf "$(PROXY_DIR)"
	@mkdir -p "$(PROXY_DIR)" "$(PREFIX)/bin"
	@install -m 644 $(PROXY_PY) "$(PROXY_DIR)/"
	@: > "$(PROXY_DIR)/__init__.py"
	@install -m 644 moirai_proxy_main.py "$(PREFIX)/lib/moirai-proxy/"
	@install -m 755 moirai-proxy.sh "$(PREFIX)/bin/moirai-proxy" && echo "installed Python reference $(PREFIX)/bin/moirai-proxy"

# Removes only the files `make install` writes.
uninstall:
	@for f in $(INSTALLED) moirai-chat moirai-proxy; do rm -f "$(PREFIX)/bin/$$f"; done
	@rm -rf "$(CLIENT_DIR)" "$(PROXY_DIR)"
	@rm -f "$(PREFIX)/lib/moirai-proxy/moirai_proxy_main.py"
	@-rmdir "$(PREFIX)/lib/moirai-chat" "$(PREFIX)/lib/moirai-proxy" "$(PREFIX)/lib" 2>/dev/null; true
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

build/asan/test_chatframe: $(CHATFRAME_TEST_SRC) src/*.h
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(ASAN_FLAGS) $(CHATFRAME_TEST_SRC) -o $@

build/tsan/moirai: $(SRC) $(HDR)
	@mkdir -p build/tsan
	$(CC) $(CFLAGS) $(TSAN_FLAGS) $(SRC) -o $@ $(LDLIBS)

asan: build/asan/moirai build/asan/test_mcp_client build/asan/test_chatframe
	state=$$(mktemp -d) && ./build/asan/test_mcp_client "$(PYTHON)" "$(CURDIR)/tests/fake_mcp.py" "$$state"; status=$$?; rm -rf "$$state"; exit $$status
	./build/asan/test_chatframe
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

# ---- fuzzing ------------------------------------------------------------------
# Each harness defines LLVMFuzzerTestOneInput. Without the libFuzzer runtime (Apple's clang has none)
# tests/fuzz/driver.c mutates seed inputs with a fixed generator under ASan and UBSan; with it
# (FUZZ_LIBFUZZER=1) libFuzzer drives them. The tokenizer harnesses need their vocabularies and do
# nothing without them: FUZZ_BPE_VOCAB, FUZZ_WORDPIECE_VOCAB (both default to files under ~/.moirae) and
# FUZZ_RWKV_TOKENIZER. FUZZ_RUNS sets the mutated runs of each harness, FUZZ_SEED the generator's seed.

FUZZ_TARGETS = json schema mcp reflection bpe rwkv wordpiece
FUZZ_RUNS ?= 20000
FUZZ_SEED ?= 1
FUZZ_DRIVER = $(if $(FUZZ_LIBFUZZER),-fsanitize=fuzzer,tests/fuzz/driver.c)
FUZZ_COMPILE = $(CC) $(CFLAGS) $(ASAN_FLAGS) -Wno-unused-function -Itests/fuzz $(FUZZ_DRIVER)

build/fuzz/fuzz_json: tests/fuzz/fuzz_json.c tests/fuzz/driver.c tests/fuzz/fuzz.h src/json.c src/buf.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_json.c src/json.c src/buf.c -o $@ -lm
build/fuzz/fuzz_schema: tests/fuzz/fuzz_schema.c tests/fuzz/driver.c tests/fuzz/fuzz.h src/schema.c src/json.c src/buf.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_schema.c src/schema.c src/json.c src/buf.c -o $@ -lm
build/fuzz/fuzz_mcp: tests/fuzz/fuzz_mcp.c tests/fuzz/driver.c tests/fuzz/fuzz.h src/mcp.c src/schema.c src/json.c src/buf.c src/proc.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_mcp.c src/schema.c src/json.c src/buf.c src/proc.c -o $@ -lm
build/fuzz/fuzz_reflection: tests/fuzz/fuzz_reflection.c tests/fuzz/driver.c tests/fuzz/fuzz.h src/reflection_mcp.c src/json.c src/buf.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_reflection.c src/json.c src/buf.c -o $@ -lm
build/fuzz/fuzz_bpe: tests/fuzz/fuzz_bpe.c tests/fuzz/driver.c tests/fuzz/fuzz.h $(TOKENIZER_SRC) $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_bpe.c $(TOKENIZER_SRC) -o $@
build/fuzz/fuzz_rwkv: tests/fuzz/fuzz_rwkv.c tests/fuzz/driver.c tests/fuzz/fuzz.h $(ANANKE)/src/ananke_rwkv.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_rwkv.c $(ANANKE)/src/ananke_rwkv.c -o $@
build/fuzz/fuzz_wordpiece: tests/fuzz/fuzz_wordpiece.c tests/fuzz/driver.c tests/fuzz/fuzz.h src/wordpiece.c src/buf.c $(HDR)
	@mkdir -p build/fuzz
	$(FUZZ_COMPILE) tests/fuzz/fuzz_wordpiece.c src/wordpiece.c src/buf.c -o $@

fuzz: $(addprefix build/fuzz/fuzz_,$(FUZZ_TARGETS))
	@set -e; for target in $(FUZZ_TARGETS); do \
	  ./build/fuzz/fuzz_$$target -runs=$(FUZZ_RUNS) -seed=$(FUZZ_SEED) $(FUZZ_ARGS); \
	done

# Real-model evaluations: Granite through the C gateway (history search and the
# reflection scratchpad). Fails if any case fails. Needs weights under ~/.moirae.
live: build/moirai build/moirai-reflection
	@mkdir -p benchmarks/results
	$(PYTHON) tests/e2e_granite.py --repeat 2 --output benchmarks/results/live-granite-$$(date +%Y%m%d-%H%M%S).jsonl
