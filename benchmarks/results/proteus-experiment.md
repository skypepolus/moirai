# Proteus allocator experiment

Repository: `git@github.com:skypepolus/proteus.git`, commit `a69eece`.

The multi-threaded allocator was tested as a C99-gateway-only macOS
interposition. The inspected checkout required removal of an unused
x86-specific `<immintrin.h>` include before it compiled on Apple arm64. No
other source changes were made for this experiment.

Moirai strips `DYLD_INSERT_LIBRARIES` and `LD_PRELOAD` from Moirae, MCP, and
lifecycle helper children, so Proteus applied only to the C gateway process.

Matched 10-run medians with 3 warm-ups:

| Workload | System malloc | Proteus | Change |
| --- | ---: | ---: | ---: |
| chat | 452.997 ms | 467.089 ms | +3.11% |
| health | 0.376 ms | 0.354 ms | -5.95% |
| 64 KiB text | 451.632 ms | 463.341 ms | +2.59% |
| MCP loop | 1420.013 ms | 1377.786 ms | -2.97% |
| reuse | 452.164 ms | 464.403 ms | +2.71% |
| client tool | 399.327 ms | 401.065 ms | +0.44% |

Gateway RSS remained approximately 2.0–2.1 MiB with the system allocator and
Proteus. All observed changes are within the 10% “no material difference”
threshold.

Decision: possible, but **not justified as a default dependency**. Proteus is
worth revisiting only after:

1. upstream Apple arm64 support removes the local portability patch;
2. an integration uses gateway-scoped loading without inherited interposition;
3. a larger repeated run shows a material latency or RSS benefit; and
4. allocator stress plus Moirai release checks pass in the exact configuration.
