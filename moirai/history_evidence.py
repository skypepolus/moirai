"""Local extractive answer support for scoped conversation history."""
from __future__ import annotations

from functools import lru_cache
import os

from . import history
from .ownership import OwnershipError


MAX_QUESTION_CHARS = history.MAX_QUERY
MAX_SPAN_TOKENS = 30
DEFAULT_NULL_MARGIN = 1.0


@lru_cache(maxsize=2)
def _load_model(model_dir):
    try:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    except ImportError as exc:
        raise OwnershipError(
            "evidence verification requires the optional vector dependencies") from exc
    model_path = os.path.abspath(os.path.expanduser(model_dir))
    if not os.path.isdir(model_path):
        raise OwnershipError("evidence model must be an existing local directory")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForQuestionAnswering.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError) as exc:
        raise OwnershipError("could not load the local evidence model") from exc
    if not tokenizer.is_fast:
        raise OwnershipError("evidence model requires a fast tokenizer with offsets")
    model.eval()
    return torch, tokenizer, model


class ExtractiveEvidence:
    """Answers a question only when a local SQuAD2 model finds an extractive span."""

    def __init__(self, model_dir, null_margin=DEFAULT_NULL_MARGIN):
        if (type(null_margin) not in (int, float) or not 0 <= null_margin <= 20):
            raise OwnershipError("evidence null margin must be between 0 and 20")
        self.model_dir = os.path.abspath(os.path.expanduser(model_dir))
        self.null_margin = null_margin
        self.torch, self.tokenizer, self.model = _load_model(self.model_dir)

    def verify(self, question, results):
        if (not isinstance(question, str) or not question.strip()
                or len(question) > MAX_QUESTION_CHARS):
            raise OwnershipError("evidence question is invalid")
        if not isinstance(results, dict) or not isinstance(results.get("results"), list):
            raise OwnershipError("evidence search results are invalid")
        candidates = []
        for result in results["results"]:
            if not isinstance(result, dict):
                raise OwnershipError("evidence search result is invalid")
            message_index, excerpt = result.get("message_index"), result.get("excerpt")
            if (type(message_index) is not int or not isinstance(excerpt, str)
                    or not excerpt.strip() or len(excerpt) > history.MAX_EXCERPT):
                raise OwnershipError("evidence search result is invalid")
            prediction = self._predict(question, excerpt)
            if prediction is not None:
                candidates.append((prediction["margin"], prediction, message_index, excerpt))
        if not candidates:
            return {"status": "unsupported", "answer": None}
        _, prediction, message_index, excerpt = max(candidates, key=lambda item: item[0])
        quote = excerpt[prediction["start"]:prediction["end"]]
        return {"status": "supported", "answer": quote, "quote": quote,
                "message_index": message_index, "margin": prediction["margin"]}

    def _predict(self, question, context):
        try:
            encoded = self.tokenizer(
                question, context, truncation="only_second", max_length=384,
                return_offsets_mapping=True, return_tensors="pt")
        except (TypeError, ValueError) as exc:
            raise OwnershipError("evidence question or context exceeds the model input limit") from exc
        offsets = encoded.pop("offset_mapping")[0].tolist()
        context_tokens = [index for index, sequence in
                          enumerate(encoded.sequence_ids(0)) if sequence == 1]
        if not context_tokens:
            raise OwnershipError("evidence tokenizer did not expose context offsets")
        with self.torch.inference_mode():
            output = self.model(**encoded)
        starts = output.start_logits[0].tolist()
        ends = output.end_logits[0].tolist()
        null_score = starts[0] + ends[0]
        best = None
        for start in context_tokens:
            for end in context_tokens:
                if end < start or end - start + 1 > MAX_SPAN_TOKENS:
                    continue
                score = starts[start] + ends[end] - null_score
                begin, finish = offsets[start][0], offsets[end][1]
                if begin < 0 or finish <= begin:
                    continue
                if best is None or score > best["margin"]:
                    best = {"start": begin, "end": finish, "margin": score}
        if best is None or best["margin"] < self.null_margin:
            return None
        return best
