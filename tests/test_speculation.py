import random
import unittest

from engine.speculation import run_speculative, select_commit


class FakeSession:
    """Checks prefix identity, not just lengths, to detect rejected KV reuse."""
    def __init__(self, oracle):
        self.oracle = oracle
        self.processed = []
        self.input_lengths = []

    @property
    def cached_length(self):
        return len(self.processed)

    def crop(self, length):
        self.processed = self.processed[:length]

    def verify(self, prefix, candidates):
        sequence = prefix + candidates
        assert sequence[:self.cached_length] == self.processed
        assert self.cached_length < len(prefix)
        self.input_lengths.append(len(sequence) - self.cached_length)
        self.processed = sequence.copy()
        return [self.oracle(sequence[:len(prefix) + i]) for i in range(len(candidates) + 1)]

    def predict(self, prefix):
        return self.verify(prefix, [])[0]


def ordinary(prompt, oracle, limit, eos):
    sequence = list(prompt)
    for _ in range(limit):
        token = oracle(sequence)
        sequence.append(token)
        if token in eos:
            break
    return sequence[len(prompt):]


class CommitTests(unittest.TestCase):
    def test_zero_partial_and_full_acceptance(self):
        self.assertEqual(select_commit([2, 3], [9, 3, 4], 8, set()).tokens, [9])
        partial = select_commit([2, 3], [2, 9, 4], 8, set())
        self.assertEqual((partial.tokens, partial.accepted), ([2, 9], 1))
        self.assertEqual(select_commit([2, 3], [2, 3, 4], 8, set()).tokens, [2, 3, 4])

    def test_eos_accepted_corrected_and_bonus(self):
        for candidates, predicted, wanted in (
            ([2, 9], [2, 9, 4], [2, 9]),
            ([2, 3], [2, 9, 4], [2, 9]),
            ([2, 3], [2, 3, 9], [2, 3, 9]),
        ):
            result = select_commit(candidates, predicted, 10, {9})
            self.assertEqual(result.tokens, wanted)
            self.assertTrue(result.eos)

    def test_length_cap_blocks_bonus_and_late_tokens(self):
        result = select_commit([2, 3, 4], [2, 3, 4, 9], 2, {9})
        self.assertEqual(result.tokens, [2, 3])
        self.assertFalse(result.eos)


class LoopTests(unittest.TestCase):
    def test_repeated_zero_acceptance_rolls_back_rejected_history(self):
        target, draft = FakeSession(lambda _: 2), FakeSession(lambda _: 7)
        result = run_speculative([1], target, draft, max_new_tokens=9, k=4, eos_ids=set())
        self.assertEqual(result.token_ids, [2] * 9)
        self.assertTrue(all(r["accepted_tokens"] == 0 for r in result.rounds))
        self.assertNotIn(7, target.processed)
        self.assertNotIn(7, draft.processed)

    def test_draft_eos_rejected_by_target_does_not_stop_request(self):
        result = run_speculative([1], FakeSession(lambda _: 2), FakeSession(lambda _: 9),
                                 max_new_tokens=5, k=4, eos_ids={9})
        self.assertEqual(result.token_ids, [2] * 5)
        self.assertEqual(result.stop_reason, "length")

    def test_varied_drafts_match_full_history_oracle(self):
        rng = random.Random(7)
        target_fn = lambda ids: (sum((i + 1) * t for i, t in enumerate(ids)) % 29) + 1
        for case in range(30):
            prompt = [rng.randrange(1, 30) for _ in range(rng.randrange(1, 12))]
            for k in (1, 4, 8):
                for limit in (1, 3, 17):
                    draft_fn = lambda ids: target_fn(ids) if (len(ids) + case) % 3 else 99
                    target, draft = FakeSession(target_fn), FakeSession(draft_fn)
                    result = run_speculative(prompt, target, draft, max_new_tokens=limit, k=k, eos_ids={100})
                    self.assertEqual(result.token_ids, ordinary(prompt, target_fn, limit, {100}))
                    self.assertEqual(sum(r["emitted_tokens"] for r in result.rounds), limit)
                    self.assertEqual(result.stop_reason, "length")

    def test_all_accept_keeps_last_candidate_pending_for_draft(self):
        oracle = lambda ids: (sum(ids) % 7) + 1
        target, draft = FakeSession(oracle), FakeSession(oracle)
        result = run_speculative([1, 2, 3], target, draft, max_new_tokens=14, k=4, eos_ids=set())
        self.assertEqual(result.token_ids, ordinary([1, 2, 3], oracle, 14, set()))
        self.assertIn(2, draft.input_lengths[1:])
        self.assertEqual(target.input_lengths[0], 7)
        self.assertTrue(all(n <= 5 for n in target.input_lengths[1:]))

    def test_multi_eos_and_immediate_eos(self):
        for eos_after in (1, 3, 7):
            oracle = lambda ids: 99 if len(ids) >= eos_after else 2
            result = run_speculative([1], FakeSession(oracle), FakeSession(lambda _: 3),
                                     max_new_tokens=20, k=4, eos_ids={98, 99})
            self.assertEqual(result.token_ids, ordinary([1], oracle, 20, {98, 99}))
            self.assertEqual(result.stop_reason, "eos")

    def test_invalid_k_is_rejected(self):
        for k in (0, -1, True):
            with self.assertRaises(ValueError):
                run_speculative([1], FakeSession(lambda _: 2), FakeSession(lambda _: 2),
                                max_new_tokens=4, k=k, eos_ids=set())


if __name__ == "__main__":
    unittest.main()
