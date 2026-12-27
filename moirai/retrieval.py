"""Finds the earlier messages of a conversation that bear on a question, to carry them to another model.

A summary loses incidental details (see benchmarks/README.md), so a model that takes over a long
conversation is given the original messages that match what it is asked, as they were said, beside the
summary. Matching is by meaning (a MiniLM embedder over short chunks, as in history_vectors.py), by words
(BM25), or both with their rankings fused. Nothing here touches a model or the disk.
"""
from __future__ import annotations

import math
import re

STOP = frozenset("a an and are as at be by did do does for from has have i in is it me my of on or our "
                 "that the this to was we what when where which who you your say said must never".split())
BATCH = 64
CONTEXT_CHARS = 300  # text kept either side of the best chunk of a message
PACK_TOKENS = 32     # sentences are packed into chunks of about this many embedding tokens
WHOLE_CHARS = 1500   # most of a message kept when no chunk is known (a words-only match)
QUERY_CHARS = 400    # a longer question (a pasted file, say) is cut here: the embedder takes about 250 tokens


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def lexical(messages, query):
    """(position, score) for every message that shares a word with the query, best first (BM25)."""
    documents = [_words(content) for _, content in messages]
    terms = [word for word in _words(query) if word not in STOP]
    if not terms or not documents:
        return []
    average = sum(len(document) for document in documents) / len(documents) or 1.0
    containing = {term: sum(1 for document in documents if term in document) for term in set(terms)}
    scored = []
    for position, document in enumerate(documents):
        score = 0.0
        for term in terms:
            frequency = document.count(term)
            if frequency:
                idf = math.log(1 + (len(documents) - containing[term] + 0.5) / (containing[term] + 0.5))
                score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * len(document) / average))
        if score > 0:
            scored.append((position, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def pieces(embedder, text):
    """(start, end) of the chunks of `text`: runs of whole sentences, never across a line break or a blank line.

    The embedder's own windows (64 tokens from the start of the message) mix a short remark with whatever
    follows it, and the mixture matches no question well; a chunk of a sentence or two does.
    """
    def size(start, end):
        return len(embedder.tokenizer(text[start:end], add_special_tokens=False)["input_ids"])

    chunk = None  # (start, end, tokens) being packed
    position = 0
    for match in list(_SENTENCE.finditer(text)) + [None]:
        end = len(text) if match is None else match.start()
        start, position = position, len(text) if match is None else match.end()
        while start < end and text[start].isspace():
            start += 1
        if start >= end:
            continue
        tokens = size(start, end)
        if tokens > embedder.window:
            if chunk:
                yield chunk[:2]
                chunk = None
            for first, last in embedder.chunks(text[start:end]):
                yield start + first, start + last
            continue
        if chunk and chunk[2] + tokens <= PACK_TOKENS and not text[chunk[1]:start].count("\n"):
            chunk = (chunk[0], end, chunk[2] + tokens)
        else:
            if chunk:
                yield chunk[:2]
            chunk = (start, end, tokens)
    if chunk:
        yield chunk[:2]


class MessageIndex:
    """Embeddings of the chunks of some messages, in memory, for any number of questions.

    Without an embedder (None) only the lexical mode can be searched.
    """

    def __init__(self, embedder, messages):
        self.embedder = embedder
        self.messages = list(messages)
        self.chunks = []  # (position, start, end)
        texts = []
        for position, (_, content) in enumerate(self.messages if embedder is not None else ()):
            for start, end in pieces(embedder, content):
                self.chunks.append((position, start, end))
                texts.append(content[start:end])
        self.vectors = []
        for first in range(0, len(texts), BATCH):
            self.vectors += embedder.encode(texts[first:first + BATCH])

    def semantic(self, query):
        """(position, score, start, end) of each message's best chunk, best first (cosine similarity)."""
        question = self.embedder.encode([query])[0]
        best = {}
        for (position, start, end), vector in zip(self.chunks, self.vectors):
            score = sum(a * b for a, b in zip(question, vector))
            if position not in best or score > best[position][0]:
                best[position] = (score, start, end)
        return sorted(((position, *found) for position, found in best.items()),
                      key=lambda item: (-item[1], item[0]))

    def search(self, query, limit=2, mode="hybrid", min_score=0.25):
        """Up to `limit` messages, as (position, role, text), in conversation order.

        `min_score` is the least cosine similarity that counts as a match for the embedding side: below it a
        message is not offered, so a question the conversation never touched gets nothing rather than the
        least bad message. A message the words match is offered whatever the embedding thinks.
        """
        if self.embedder is None and mode != "lexical":
            raise ValueError("searching by meaning needs an embedder")
        query = query[:QUERY_CHARS]
        ranked = self.semantic(query) if mode != "lexical" else []
        meaning = [item for item in ranked if item[1] >= min_score]
        words = lexical(self.messages, query) if mode != "semantic" else []
        if mode == "hybrid":
            # Reciprocal rank fusion: a message both rankings like beats one that only one of them likes.
            fused = {}
            for rank, (position, *_rest) in enumerate(meaning):
                fused[position] = fused.get(position, 0.0) + 1.0 / (10 + rank)
            for rank, (position, _) in enumerate(words[:limit * 3]):
                fused[position] = fused.get(position, 0.0) + 1.0 / (10 + rank)
            order = [position for position, _ in sorted(fused.items(), key=lambda item: (-item[1], item[0]))]
        elif mode == "semantic":
            order = [position for position, *_rest in meaning]
        else:
            order = [position for position, _ in words]
        spans = {position: (start, end) for position, _, start, end in ranked}
        found = []
        for position in sorted(order[:limit]):
            role, content = self.messages[position]
            start, end = spans.get(position, (0, 0))
            if end:
                start, end = max(0, start - CONTEXT_CHARS), min(len(content), end + CONTEXT_CHARS)
            else:
                start, end = 0, min(len(content), WHOLE_CHARS)
            found.append((position, role, content[start:end] if (start, end) != (0, len(content)) else content))
        return found


def relevant_messages(found):
    """A system message holding what `search` found, or nothing."""
    if not found:
        return []
    text = "\n\n".join("[%s]\n%s" % (role, content) for _, role, content in found)
    return [("system", "Earlier messages of this conversation that may be relevant "
                       "(as they were said; they may not bear on the question):\n" + text)]
