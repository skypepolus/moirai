import sys
from tests.test_ownership_dbg import OwnershipTests
from moirai import compaction as C

orig_needed = C.needed
def traced(config, template, messages, limit=None):
    r = orig_needed(config, template, messages, limit)
    print("DBG needed() config=%r limit=%r nmsg=%d -> %r" % (
        {k: v for k, v in (config or {}).items() if k != "retrieval"}, limit, len(messages), r), flush=True)
    return r
C.needed = traced

from moirai import coordinator as CO
orig_maybe = CO.Coordinator._maybe_compact
def traced_maybe(self, model, template, prompt_messages, reuse, config, keep_live=False, client_tools=None):
    print("DBG _maybe_compact model=%r reuse=%r config_none=%s keep_live=%s nmsg=%d" % (
        model, reuse, config is None, keep_live, len(prompt_messages)), flush=True)
    return orig_maybe(self, model, template, prompt_messages, reuse, config,
                      keep_live=keep_live, client_tools=client_tools)
CO.Coordinator._maybe_compact = traced_maybe

class DebugTests(OwnershipTests):
    def test_dbg_live(self):
        self.live_turns(True)
