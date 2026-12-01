# Does Granite use the reflection scratchpad by itself?

`tests/live_reflection_probe.py`, Granite 4.0 H Small Q4_K_M through `build/moirai` (C gateway), the reflection scratchpad
as its one MCP tool, 12 tasks with a draft that is easy to get wrong and 3 controls, 4 system prompts. The gateway decodes
greedily and ignores `temperature`, so the 5 repeats of each run (280 lines in `reflection-probe-granite.jsonl`) are
identical: the sample is 15 runs per condition.

| System prompt | Used the scratchpad (tasks) | Controls | Tasks passed (of 12) | Seconds per task |
|---|---|---|---|---|
| A none | 0 | 0 | 8 | 1.8 |
| B `AGENTS.md` (the standing instruction to refine an answer in a loop; it does not name the tool) | 0 | 0 | 8 | 4.9 |
| C `AGENTS.md` and a rule that names the scratchpad and says when to draft | 0 | 0 | 7 | 5.2 |
| D the rule alone | 1 (a `put` of one draft, no read, no revision) | 0 | 8 | 2.1 |

* The model did not use the scratchpad by itself under any prompt, and did not use it on request when the rule came after
  `AGENTS.md` (C). In D it stored one draft of a two-sentence summary and answered; it never read a draft back or revised.
* `AGENTS.md` changed the answers (7 of 12 tasks differ from A), so it reached the model, but did not change what passed;
  it costs about 3 s of prefill per conversation (the Greek text is many tokens).
* The tasks that fail fail in every condition (25-word blurb, task order, a train arrival sum, a seating puzzle): the model
  gives its first answer and does not check it.
