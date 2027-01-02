"""Install layout of every model Moirae serves, and discovery of what is installed.

Moirae builds one set of executables per model family under
``<prefix>/bin/<family>/``. The table below records those names so Moirai can
list the supported models, report what is missing, and generate a gateway
configuration for exactly the models present on this machine.
"""
from __future__ import annotations

import os

from . import paths
from .chat_templates import CATALOG, capabilities

DEFAULT_PREFIX = "~/.moirae"


def default_prefix():
    """The install prefix: ~/.moirae (kept with its tilde, so a generated configuration is portable),
    or $MOIRAE_PATH, or .moirae under $MYTH_OF_ER_HOME."""
    return paths.moirae_path() if os.environ.get("MOIRAE_PATH") or os.environ.get("MYTH_OF_ER_HOME") else DEFAULT_PREFIX
PRECISION_ORDER = ("q4_k", "q4_k_m", "q8_0", "fp16")
ALL_PRECISIONS = ("fp16", "q8_0", "q4_k_m")
KNOWN_PRECISIONS = ("fp16", "q8_0", "q4_k", "q4_k_m")


def _spec(template, tools_dir, tool_prefix, backend_dir, backend, weights,
          kernels, precisions=ALL_PRECISIONS, **extra):
    spec = {
        "template": template,
        "tools_dir": tools_dir,
        "tools": {
            "session_create": tool_prefix + "_session_create",
            "input_frontend": tool_prefix + "_input_frontend",
            "output_frontend": tool_prefix + "_output_frontend",
            "shutdown": tool_prefix + "_shutdown",
        },
        "backend_dir": backend_dir,
        "backend": backend,
        "weights": weights,
        "kernels": kernels,
        "precisions": tuple(precisions),
    }
    spec.update(extra)
    return spec


MODELS = (
    _spec("qwen2.5-32b", "qwen2.5", "qwen", "qwen2.5/32b", "qwen_backend",
          "qwen_weights_aot.bin", "qwen_kernels.metallib"),
    _spec("qwen2.5-72b", "qwen2.5/72b", "qwen72", "qwen2.5/72b", "qwen72_backend",
          "qwen_weights_aot.bin", "granite_kernels.metallib", ("q8_0", "q4_k_m")),
    _spec("deepseek-r1-distill-qwen-32b", "deepseek-r1-distill-qwen-32b",
          "deepseek", "deepseek-r1-distill-qwen-32b", "deepseek_backend",
          "qwen_weights_aot.bin", "deepseek_kernels.metallib"),
    _spec("deepseek-r1-distill-llama-70b", "deepseek-r1-distill-llama-70b",
          "r1_llama", "deepseek-r1-distill-llama-70b", "r1_llama_backend",
          "qwen_weights_aot.bin", "granite_kernels.metallib", ("q8_0", "q4_k_m")),
    # 123B: only Q4_K_M fits in memory.
    _spec("devstral-2-123b-instruct-2512", "devstral-2-123b-instruct-2512",
          "devstral", "devstral-2-123b-instruct-2512", "devstral_backend",
          "qwen_weights_aot.bin", "granite_kernels.metallib", ("q4_k_m",)),
    _spec("qwen3.8-27b", "qwen3.8-27b", "qwen3_5", "qwen3.8-27b", "qwen3_5_backend",
          "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib"),
    _spec("qwen3.8-27b-512k", "qwen3.8-27b-512k", "qwen3_5",
          "qwen3.8-27b-512k", "qwen3_5_backend",
          "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib", ("q4_k_m",),
          weights_dir="qwen3.8-27b", asset_model="qwen3.8-27b",
          vocabulary="qwen_vocab_aot.bin",
          compaction={"context_tokens": 524288, "reserve_tokens": 262144}),
    _spec("qwen3.8-27b-512k-kivi8-g128", "qwen3.8-27b-512k-kivi8-g128", "qwen3_5",
          "qwen3.8-27b-512k-kivi8-g128", "qwen3_5_backend",
          "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib", ("q4_k_m",),
          weights_dir="qwen3.8-27b", asset_model="qwen3.8-27b",
          vocabulary="qwen_vocab_aot.bin",
          compaction={"context_tokens": 524288, "reserve_tokens": 262144}),
    _spec("qwen3.5-27b", "qwen3.5-27b", "qwen3_5", "qwen3.5-27b", "qwen3_5_backend",
          "qwen3_5_weights_aot.bin", "qwen3_5_kernels.metallib"),
    _spec("muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b", "muse",
          "muse-glimmer-1.5-30b", "muse_glimmer_backend",
          "muse_glimmer_weights_aot.bin", "muse_glimmer_kernels.metallib",
          ("q4_k",), vocabulary="muse_vocab_aot.bin",
          vision="muse_glimmer_vision_aot.bin", precision_tools=True,
          compaction={"context_tokens": 1048576, "reserve_tokens": 524288}),
    _spec("muse-glimmer-1.5-30b-kivi8-g128", "muse-glimmer-1.5-30b-kivi8-g128", "muse",
          "muse-glimmer-1.5-30b-kivi8-g128", "muse_glimmer_backend",
          "muse_glimmer_weights_aot.bin", "muse_glimmer_kernels.metallib",
          ("q4_k",), weights_dir="muse-glimmer-1.5-30b", asset_model="muse-glimmer-1.5-30b",
          vocabulary="muse_vocab_aot.bin", vision="muse_glimmer_vision_aot.bin", precision_tools=True,
          compaction={"context_tokens": 1048576, "reserve_tokens": 524288}),
    # INT8 activations on the INT4 weights, for comparison with Meta's engine: faster prompts, further from
    # the reference than the two profiles above.
    _spec("muse-glimmer-1.5-30b-w4a8", "muse-glimmer-1.5-30b-w4a8", "muse",
          "muse-glimmer-1.5-30b-w4a8", "muse_glimmer_backend",
          "muse_glimmer_weights_aot.bin", "muse_glimmer_kernels.metallib",
          ("q4_k",), weights_dir="muse-glimmer-1.5-30b", asset_model="muse-glimmer-1.5-30b",
          vocabulary="muse_vocab_aot.bin", vision="muse_glimmer_vision_aot.bin", precision_tools=True,
          compaction={"context_tokens": 1048576, "reserve_tokens": 524288}),
    _spec("deepseek-v2-lite-chat", "deepseek-v2-lite-chat", "deepseek_v2",
          "deepseek-v2-lite-chat", "deepseek_v2_backend",
          "deepseek_v2_weights_aot.bin", "deepseek_v2_kernels.metallib"),
    _spec("kanana-2-30b-a3b-instruct", "kanana-2-30b-a3b", "kanana",
          "kanana-2-30b-a3b", "kanana_backend", "kanana_weights_aot.bin", "kanana_kernels.metallib"),
    _spec("granite-4.0-h-small", "granite-4.0-h-small", "granite_h",
          "granite-4.0-h-small", "granite_h_backend", "granite_h_weights_aot.bin", "granite_h_kernels.metallib"),
    _spec("granite-4.2-8b", "granite-4.2/8b", "granite", "granite-4.2/8b",
          "granite_backend", "qwen_weights_aot.bin", "granite_kernels.metallib"),
    _spec("granite-4.2-8b-transmla", "granite-4.2/8b-transmla", "granite",
          "granite-4.2/8b-transmla", "granite_backend",
          "qwen_weights_aot.bin", "granite_kernels.metallib", ("fp16",),
          weights_dir="granite-4.2/8b-transmla",
          asset_model="granite-4.2-8b",
          vocabulary="qwen_vocab_aot.bin"),
    _spec("granite-4.2-30b", "granite-4.2/30b", "granite", "granite-4.2/30b",
          "granite_backend", "qwen_weights_aot.bin", "granite_kernels.metallib"),
    _spec("granite-4.2-30b-512k", "granite-4.2/30b-512k", "granite",
          "granite-4.2/30b-512k", "granite_backend", "qwen_weights_aot.bin",
          "granite_kernels.metallib", ("q4_k_m",),
          weights_dir="granite-4.2/30b", asset_model="granite-4.2-30b",
          vocabulary="qwen_vocab_aot.bin",
          compaction={"context_tokens": 524288, "reserve_tokens": 262144}),
    _spec("granite-4.2-30b-512k-kivi8-g128", "granite-4.2/30b-512k-kivi8-g128", "granite",
          "granite-4.2/30b-512k-kivi8-g128", "granite_backend", "qwen_weights_aot.bin",
          "granite_kernels.metallib", ("q4_k_m",),
          weights_dir="granite-4.2/30b", asset_model="granite-4.2-30b",
          vocabulary="qwen_vocab_aot.bin",
          compaction={"context_tokens": 524288, "reserve_tokens": 262144}),
    _spec("mamba-codestral-7b", "mamba-codestral-7b", "codestral",
          "mamba-codestral-7b", "codestral_backend", "granite_h_weights_aot.bin",
          "granite_h_kernels.metallib"),
    _spec("zamba2-7b-instruct", "zamba2-7b-instruct", "zamba2",
          "zamba2-7b-instruct", "zamba2_backend", "granite_h_weights_aot.bin",
          "granite_h_kernels.metallib"),
    _spec("jamba-v0.1", "jamba-v0.1", "jamba", "jamba-v0.1", "jamba_backend",
          "granite_h_weights_aot.bin", "granite_h_kernels.metallib",
          ("q8_0", "q4_k_m")),
    # Ternary models ship a single weight format, built into fp16/.
    _spec("bitnet-b1.58-2b-4t", "bitnet-b1.58-2b-4t", "bitnet",
          "bitnet-b1.58-2b-4t", "bitnet_backend", "bitnet_weights_aot.bin",
          "bitnet_kernels.metallib", ("fp16",), single_precision=True),
    _spec("falcon3-10b-instruct-1.58bit", "falcon3-10b-instruct-1.58bit",
          "falcon3", "falcon3-10b-instruct-1.58bit", "falcon3_backend",
          "bitnet_weights_aot.bin", "falcon3_kernels.metallib", ("fp16",),
          single_precision=True),
    _spec("gemma-4-31b", "gemma-4-31b", "gemma4", "gemma-4-31b",
          "gemma4_backend", "gemma_weights_aot.bin", "gemma4_kernels.metallib",
          ("q8_0", "q4_k_m"), vocabulary="gemma_vocab_aot.bin"),
    # RWKV reads its weights and tokenizer from outside the bin directory and
    # picks FP16 or Q8_0 from the weights file, so one entry covers both.
    {
        "template": "rwkv7-1.5b-20260805",
        "tools_dir": "rwkv7",
        "tools": {
            "session_create": "rwkv7_session_create",
            "input_frontend": "rwkv7_input",
            "output_frontend": "rwkv7_output",
            "shutdown": "rwkv7_shutdown",
        },
        "backend_dir": "rwkv7",
        "backend": "rwkv7_backend",
        "kernels": "rwkv7_state.metallib",
        "backend_in_precision_dir": False,
        "weights_path": "weights/rwkv7-1.5b-20260805-fp16.aot",
        "tokenizer_path": "models/rwkv7-1.5b-20260805/tokenizer.aot",
        "precisions": ("fp16",),
        "single_precision": True,
    },
)

# Catalog entries that Moirae has no engine for: a generic alias, and the
# full-precision masters of the ternary models, which are converted rather
# than served.
NOT_SERVED = {"deepseek-r1", "bitnet-b1.58-2b-4t-bf16", "falcon3-10b-instruct"}


def model_id(spec, precision):
    if spec.get("single_precision"):
        return spec["template"]
    return "%s-%s" % (spec["template"], precision)


def _tool(spec, precision, bin_root, name):
    """Where a session tool or frontend is. A Qwen3.5/3.8 precision has its own, built with its context limit beside
    its backend (`make qwen3_5_all` in moirae); an install from before that has one set for every precision, which
    is used while the precision has none."""
    shared = os.path.join(bin_root, spec["tools_dir"], name)
    if (CATALOG.get(spec["template"], {}).get("style") != "qwen3_5"
            and not spec.get("precision_tools")):
        return shared
    own = os.path.join(bin_root, spec["backend_dir"], precision, name)
    return own if _executable(own) or not _executable(shared) else shared


def _paths(spec, precision, prefix):
    """The model's commands and files, with *prefix* left as given."""
    bin_root = os.path.join(prefix, "bin")
    tools = {role: _tool(spec, precision, bin_root, name)
             for role, name in spec["tools"].items()}
    if spec.get("backend_in_precision_dir", True):
        backend = os.path.join(bin_root, spec["backend_dir"], precision,
                               spec["backend"])
        weights = os.path.join(bin_root, spec.get("weights_dir", spec["backend_dir"]), precision,
                               spec["weights"])
    else:
        backend = os.path.join(bin_root, spec["backend_dir"], spec["backend"])
        weights = os.path.join(prefix, spec["weights_path"])
    kernels = os.path.join(os.path.dirname(backend), spec["kernels"])
    files = dict(tools, backend=backend)
    data = [weights, kernels]
    for asset in ("vocabulary", "vision"):
        if asset in spec:
            data.append(os.path.join(bin_root, spec.get("weights_dir", spec["backend_dir"]),
                                     spec[asset]))
    return files, data


def history_memory_config(prefix):
    """The `history_memory` setting that gives a Qwen3.8 model history search with the MiniLM embedder under
    `prefix`, or None while any of MiniLM's files (program, Metal library, weights, tokenizer) is missing."""
    model_dir = os.path.join(prefix, "models", "all-MiniLM-L6-v2")
    program = os.path.join(prefix, "bin", "minilm", "minilm")
    weights = os.path.join(prefix, "weights", "all-MiniLM-L6-v2.aot")
    needed = (os.path.join(prefix, "bin", "minilm", "minilm.metallib"), weights,
              os.path.join(model_dir, "tokenizer.json"))
    if not _executable(program) or not all(os.path.isfile(os.path.expanduser(path)) for path in needed):
        return None
    return {"model_dir": model_dir, "provider": "native", "native_bin": program, "native_weights": weights}


# What a Qwen3.8 model is given for its managed conversations (src/registry.c has the same numbers): the room kept
# for the next reply and the tool results that follow it, the conversation per summary request (when the live
# session cannot summarize itself, which is what summary_in_session asks it to do).
QWEN_COMPACTION = {"reserve_tokens": 6000, "summary_chunk_chars": 36000, "managed_only": True,
                   "summary_in_session": True, "post_turn_fraction": 0.5,
                   "retrieval": {"mode": "lexical", "limit": 2, "per_turn": True}}


def compaction_config(spec, prefix):
    """The managed-compaction setting for a model, or None while its tokenizer/vocabulary is missing.

    Ordinary Qwen profiles use the engine's compiled limit. Extended Qwen and Granite
    profiles supply a 512K context and 256K reserve; Muse supplies 1M and 512K.
    Only managed conversations are compacted; other requests are left as they are.
    """
    tokenizer = os.path.join(prefix, "models", spec.get("asset_model", spec["template"]),
                             "tokenizer.json")
    vocabulary = os.path.join(prefix, "bin",
                              spec.get("weights_dir", spec["tools_dir"]),
                              spec.get("vocabulary", "qwen_vocab_aot.bin"))
    if not all(os.path.isfile(os.path.expanduser(path)) for path in (tokenizer, vocabulary)):
        return None
    options = spec.get("compaction", QWEN_COMPACTION)
    return dict(QWEN_COMPACTION, **options,
                tokenizer=tokenizer, aot_vocabulary=vocabulary)


def model_config(spec, precision, prefix=None):
    """Gateway configuration for one model at one precision."""
    prefix = prefix or default_prefix()
    files, _ = _paths(spec, precision, prefix)
    config = {"chat_template": spec["template"]}
    for role in ("session_create", "backend", "shutdown"):
        config[role] = files[role]
    for role in ("input_frontend", "output_frontend"):
        command = [files[role]]
        if "tokenizer_path" in spec:
            command += ["--tokenizer", os.path.join(prefix, spec["tokenizer_path"])]
        config[role] = command if len(command) > 1 else command[0]
    if CATALOG.get(spec["template"], {}).get("style") == "qwen3_5":
        # Granite's history search takes over ordinary requests (they are refused), so it stays a choice; a Qwen
        # model's is for managed conversations only and leaves the others alone.
        memory = history_memory_config(prefix)
        if memory:
            config["history_memory"] = memory
    if (CATALOG.get(spec["template"], {}).get("style") == "qwen3_5"
            or spec.get("compaction")):
        compaction = compaction_config(spec, prefix)
        if compaction:
            config["compaction"] = compaction
    return config


def _executable(path):
    path = os.path.expanduser(path)
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _precision_label(spec, precision):
    if spec["template"].startswith("rwkv7"):
        return "fp16/q8_0"
    return "ternary" if spec.get("single_precision") else precision


def status(prefix=None):
    """Every supported model and precision with the files it still needs."""
    prefix = prefix or default_prefix()
    entries = []
    for spec in MODELS:
        precisions = sorted(spec["precisions"], key=PRECISION_ORDER.index)
        for precision in precisions:
            files, data = _paths(spec, precision, prefix)
            missing = [os.path.basename(path) for path in files.values()
                       if not _executable(path)]
            missing += [os.path.basename(path) for path in data
                        if not os.path.isfile(os.path.expanduser(path))]
            entries.append({
                "id": model_id(spec, precision),
                "template": spec["template"],
                "precision": _precision_label(spec, precision),
                "installed": not missing,
                "missing": missing,
                "capabilities": capabilities(spec["template"]),
                "_spec": spec,
                "_precision": precision,
            })
    return entries


def discover(prefix=None):
    """Configurations for the models whose files are all installed.

    Models keep the registry order, and each model's smaller precisions come
    first, so the first entry is a sensible default.
    """
    return {entry["id"]: model_config(entry["_spec"], entry["_precision"], prefix)
            for entry in status(prefix) if entry["installed"]}


def unregistered_templates():
    """Catalog templates that are neither registered nor deliberately skipped."""
    registered = {spec["template"] for spec in MODELS}
    return sorted(set(CATALOG) - registered - NOT_SERVED)
