import unittest

from moirai import retrieval


class FakeEmbedder:
    """A bag-of-words embedder over a tiny vocabulary: texts that share words are close."""

    window = 64
    VOCABULARY = ["cat", "biscuit", "pet", "door", "code", "port", "database", "tea", "docs"]

    class tokenizer:
        @staticmethod
        def __call__(text, add_special_tokens=False):
            return {"input_ids": text.split()}

    tokenizer = tokenizer()

    def chunks(self, text):
        for start in range(0, len(text), 200):
            yield start, min(len(text), start + 200)

    def encode(self, texts):
        vectors = []
        for text in texts:
            words = text.lower().split()
            vector = [float(sum(word.strip(".,?;") == term for word in words)) for term in self.VOCABULARY]
            length = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / length for value in vector])
        return vectors


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            ("user", "Here is a section of the docs. " * 30),
            ("user", "My cat is called Biscuit. Please remember it.\n\n" + "More docs follow. " * 40),
            ("assistant", "Noted."),
            ("user", "The door code is 7391.\nWe run the database on port 5433."),
            ("user", "Here is another section of the docs. " * 30),
        ]
        self.index = retrieval.MessageIndex(FakeEmbedder(), self.messages)

    def test_sentences_become_their_own_chunks_not_windows_from_the_start(self):
        text = "My cat is called Biscuit. Please remember it.\n\nMore docs follow. " * 3
        spans = list(retrieval.pieces(FakeEmbedder(), text))
        self.assertEqual(text[slice(*spans[0])], "My cat is called Biscuit. Please remember it.")
        self.assertTrue(all("\n" not in text[a:b] for a, b in spans), "a chunk never spans a line break")
        self.assertEqual(spans, sorted(spans))

    def test_a_long_sentence_is_split_by_the_embedders_windows(self):
        text = "word " * 400
        spans = list(retrieval.pieces(FakeEmbedder(), text.strip()))
        self.assertGreater(len(spans), 1)
        self.assertEqual(spans[0][0], 0)

    def test_each_mode_finds_the_message_and_returns_conversation_order(self):
        for mode in ("lexical", "semantic", "hybrid"):
            with self.subTest(mode=mode):
                found = self.index.search("What is my cat called, and which port?", limit=2, mode=mode)
                self.assertEqual([position for position, _, _ in found], sorted(position for position, _, _ in found))
                self.assertEqual({position for position, _, _ in found}, {1, 3})

    def test_lexical_needs_a_shared_word_and_semantic_needs_the_threshold(self):
        self.assertEqual(self.index.search("zebra", mode="lexical"), [])
        self.assertEqual(self.index.search("zebra", mode="semantic"), [])
        self.assertEqual(self.index.search("zebra", mode="hybrid"), [])
        self.assertEqual(self.index.search("cat", mode="semantic", min_score=1.1), [])

    def test_the_excerpt_is_the_matching_chunk_with_a_little_context(self):
        (position, role, text), = self.index.search("pet cat biscuit", limit=1, mode="semantic")
        self.assertEqual((position, role), (1, "user"))
        self.assertIn("My cat is called Biscuit", text)
        self.assertLess(len(text), len(self.messages[1][1]))

    def test_a_words_only_match_keeps_the_start_of_a_long_message_only(self):
        messages = [("user", "ephemeral " + "x " * 5000)]
        (_, _, text), = retrieval.MessageIndex(FakeEmbedder(), messages).search("ephemeral", mode="lexical")
        self.assertEqual(len(text), retrieval.WHOLE_CHARS)

    def test_relevant_messages_says_they_may_not_bear_on_the_question(self):
        self.assertEqual(retrieval.relevant_messages([]), [])
        (role, text), = retrieval.relevant_messages([(1, "user", "hello")])
        self.assertEqual(role, "system")
        self.assertIn("may not bear on the question", text)
        self.assertIn("[user]\nhello", text)

    def test_a_long_question_is_cut_before_it_reaches_the_embedder(self):
        seen = []
        embedder = FakeEmbedder()
        encode = embedder.encode
        embedder.encode = lambda texts: (seen.extend(texts), encode(texts))[1]
        index = retrieval.MessageIndex(embedder, self.messages)
        seen.clear()
        index.search("cat biscuit " + "filler " * 500, mode="semantic")
        self.assertTrue(all(len(text) <= retrieval.QUERY_CHARS for text in seen))
        self.assertTrue(seen)

    def test_lexical_ranks_a_rare_word_above_a_common_one(self):
        ranked = retrieval.lexical([("user", "docs docs docs"), ("user", "docs biscuit")], "docs biscuit")
        self.assertEqual(ranked[0][0], 1)


if __name__ == "__main__":
    unittest.main()
