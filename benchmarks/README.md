# Gateway benchmark procedure

Build the C gateway, then collect equivalent fake-Moirae samples:

```bash
make build/moirai CC='xcrun --sdk macosx clang'
python3 benchmarks/benchmark_gateways.py \
  --workloads health,readiness,chat,reuse,stream,large,tool,mcp,history,disconnect \
  --warmup 3 --runs 10 --output benchmarks/results/synthetic.jsonl
python3 benchmarks/analyze_gateways.py \
  --noise-percent 10 benchmarks/results/synthetic.jsonl \
  > benchmarks/results/synthetic-report.json
```

Each row records implementation, workload, iteration, commit, platform and
hardware, total and first-event nanoseconds, gateway RSS, and thread count.
Raw output is kept machine-readable. The analyzer uses deterministic rounded
nearest-rank percentiles and labels differences within the configured noise
threshold as “no material difference.”

These synthetic results isolate equivalent gateway paths behind the OpenAI
proxy (`GatewayFixture`) but intentionally use the fake engine's fixed delays
and do not represent model throughput. Do not compare a current run directly to
the historical Phase 14 HTTP-gateway report, whose gateways listened on TCP
before that interface was removed. For
real-model measurements, use the same gateway/request sequence with the
selected Moirae model, record its own timing output separately, and keep model
startup and steady-state trials distinct.

## Carrying a conversation to another model: recall test

`tests/e2e_recall_transfer.py` asks how much of a long conversation a model still has after it is carried
over, the question behind switching models. It plants seven facts (a pet's name, a door code, a codename, a
constraint, a port, a deadline and one among the last messages as a control) in conversations of about 5K,
10K, 32K and 62K tokens made of pasted documentation, then asks a target model each fact twice per way of
carrying the conversation over: nothing, the whole conversation replayed, a summary written with
Moirai's compaction prompts (by Qwen 2.5 32B Q4_K_M, or by the target itself), the same with a prompt that
asks for every stated detail ("ledger"), and the two earlier messages that best match the question (BM25).
Tables come from `--report`; the raw rows and the summary texts are in `benchmarks/results/recall-transfer-*.jsonl`.
The Qwen 2.5 32B tokenizer counted the sizes; the targets tokenize differently. Facts are scored on the first
line of the reply, because RWKV goes on writing the conversation after its answer.

Facts outside the recent messages that were recalled (of 10, or 12 from 32K tokens), Mamba-Codestral-7B FP16:

| Tokens | none | full replay | summary (32B) | summary (itself) | ledger (32B) | retrieve 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5K | 0 | 10 | 6 | 4 | 4 | 10 |
| 10K | 0 | 8 | 0 | 2 | 2 | 10 |
| 32K | 0 | 10 | 0 | 0 | 0 | 12 |
| 62K | 0 | 2 | 0 | 0 | 0 | 12 |

Seconds to answer a question after full replay: 4, 8, 26 and 52; after a summary or retrieval, about 2.
RWKV-7 1.5B FP16 recalled 2, 0 and 0 facts after full replay at 5K, 10K and 32K tokens (the last was
rejected: its build takes 16,384 tokens), 0 to 4 after a summary, and 4, 6 and 6 after retrieval.

What this shows, and what it does not:

- Summaries keep the gist but not incidental details. They kept at most one of the planted facts from 10K
  tokens up and none from 32K, whoever wrote them (the 32B model was not consistently better than the
  target), and the ledger prompt did not help. A summary that lacks a fact cannot be asked for it; when
  it had the fact, the model used it.
- Full replay holds up to about 32K tokens on Mamba-Codestral and then fails, and it is the slowest.
  On RWKV-7 it fails at once, and its prompt limit rules it out beyond 16K tokens.
- Retrieval of exact messages recalled everything on Mamba and 4 to 6 facts on RWKV, in about two
  seconds. It can mislead: asked for a bicycle's name, Mamba answered with the cat's name, because the
  word "called" retrieved the cat message (the control, 0 of 2 on Mamba).
- Retrieval of exact messages recalled everything on Mamba and 4 to 6 facts on RWKV, in about two
  seconds. It can mislead: asked for a bicycle's name, Mamba answered with the cat's name, because the
  word "called" retrieved the cat message (the control, 0 of 2 on Mamba).
- The questions above share words with the planted sentences, which favours word matching. A second run
  (`recall-transfer-retrieval-*.jsonl`) used `moirai/retrieval.py`: it embeds sentence-sized chunks with
  MiniLM (indexing 62K tokens takes 4 s) and offers the two best messages with 300 characters of context.
  Each mode on Mamba-Codestral, facts recalled:

  | Tokens | questions | words (BM25) | meaning (MiniLM) | both (rank fusion) |
  | ---: | --- | ---: | ---: | ---: |
  | 5K | as planted | 10 of 10 | 10 of 10 | 10 of 10 |
  | 5K | paraphrased | 2 | 6 | 6 |
  | 10K | paraphrased | 0 | 4 | 4 |
  | 32K | paraphrased | 2 of 12 | 6 | 6 |
  | 62K | paraphrased | 2 of 12 | 6 | 6 |

  (As planted, every mode recalled every fact at every size.) A paraphrase shares none of the planted
  sentence's key words ("Which digits unlock the machine room?" for "the door code for the server
  room is 7391"). Offline, the MiniLM search put the right message in the top two for 4 of 6 facts and
  missed "project codename" against "label the effort" and "never modify the billing module" against "part
  of the code base I am not allowed to touch", so about half is the limit of a 22M-parameter embedder.
  The embedder's own 64-token windows from the start of a message scored 4 of 6 even for the planted
  wording, because they mix a one-line remark with the text after it; sentence-sized chunks scored 6 of 6.
- The facts are trivia on purpose, so this says nothing about how well summaries keep goals and
  decisions. One conversation per size, two replies per question and sampling at the models' defaults, so
  differences of one or two facts are noise.

### The same through the gateway: Qwen 2.5 32B to Mamba-Codestral

`tests/e2e_switch_transfer.py` does it for real: a managed conversation on Qwen 2.5 32B Q4_K_M, whose
`compaction` summarizes it as it grows, then paraphrased questions to Mamba-Codestral-7B FP16 as
`transfer`, going back to Qwen between questions so that each one seeds a fresh Mamba session. The
target's budget is smaller than the conversation, so it gets the stored summary and the messages after it,
with or without `retrieval` (hybrid, two messages). Facts recalled, of six:

| Conversation | summary only | summary and retrieval |
| --- | ---: | ---: |
| about 5K tokens (11 turns) | 5 | 5 |
| about 32K tokens (62 turns) | 0 of 3 asked | 4 |

At 5K tokens the source's incremental summaries kept most facts on their own, so retrieval added nothing;
at 32K they kept none of the three asked (it answered "Quillon", a fact from the last messages, for the cat) and
the fourth question's reply was cut off at the engine's limit, which ends a run (a rebuilt session whose
reply is cut off counts as failed, and the conversation then has an incomplete turn). With retrieval the
misses were the two facts the MiniLM search also misses offline (codename, billing). One run of each, so
this shows that the path works end to end and the direction of the difference, not its size.

Two limits came out of getting these runs through. A summary reply that reaches the engine's 512-token
generation cap fails the turn ("compaction summary did not complete normally"); it happened twice in
the runs that were discarded to get these, once for Qwen and once for Mamba. And a target with a small budget
summarizes the rest itself, which Mamba-Codestral did badly. Give a `transfer` target a budget that holds
the summary and the messages after it.

## Experimental alternate allocator

On macOS, set `MOIRAI_C_ALLOCATOR=/absolute/path/to/libproteus-mt3.dylib`
before invoking the runner to interpose the allocator only into the C gateway.
Moirai strips `DYLD_INSERT_LIBRARIES` and `LD_PRELOAD` from all engine, MCP,
and lifecycle helper children.

Proteus `a69eece` required one portability-only inspection patch to build on
Apple arm64: removing an unused x86-only `<immintrin.h>` include. It is not a
product dependency. A 10-run matched trial found no material C latency change
(all medians remained within 6%) and roughly unchanged 2 MiB gateway RSS, so
Moirai does not adopt Proteus unconditionally.
