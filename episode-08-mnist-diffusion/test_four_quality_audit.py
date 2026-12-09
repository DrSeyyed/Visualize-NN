import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import four_quality_audit as q
import diffusion as d
import pilot_fours as p


class AuditTests(unittest.TestCase):
    def test_blind_bank_exact_and_does_not_touch_global_rng(self):
        rng = torch.get_rng_state().clone()
        actual = q.audit_noise()
        expected = torch.randn((200, 1, 28, 28), generator=torch.Generator().manual_seed(730042))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len({x.numpy().tobytes() for x in actual}), 200)

    def test_pages_require100_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "page.png"
            with self.assertRaises(ValueError):
                q.save_page(torch.zeros(10, 1, 28, 28), path, "test", 1)
            q.save_page(torch.zeros(100, 1, 28, 28), path, "test", 101)
            with self.assertRaises(FileExistsError):
                q.save_page(torch.zeros(100, 1, 28, 28), path, "test", 1)


AUDIT = d.ROOT / d.EPISODE / "code/fours_residual_v1/unseen200/audit.pt"


@unittest.skipUnless(AUDIT.is_file(), "Frozen residual audit not recorded yet")
class RecordedAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.recorded = torch.load(AUDIT, map_location="cpu", weights_only=True)

    def test_loader_is_frozen_readonly_eval_and_rng_preserving(self):
        rng = torch.get_rng_state().clone()
        with patch("torch.optim.Adam", side_effect=AssertionError("Loader must not train")):
            model = q.load_generator()
        self.assertFalse(model.training)
        self.assertFalse(any(value.requires_grad for value in model.parameters()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(d._state_sha256(model.state_dict()), self.recorded["report"]["selected_state_sha256"])
        for candidate, state in (("unknown", "raw"), ("residual", "unknown")):
            with self.assertRaises(ValueError):
                q.load_generator(candidate, state)

    def test_all200_unseen_samples_recompute_without_optimizer_or_seed_replacement(self):
        recorded = self.recorded
        self.assertTrue(torch.equal(recorded["generation_noise"], q.audit_noise()))
        with patch.object(d, "train_batch", side_effect=AssertionError("No retuning")):
            generated = p.generate(q.load_generator(), recorded["generation_noise"])
        self.assertTrue(torch.equal(generated, recorded["selected_samples"]))
        self.assertEqual(recorded["report"]["audit_count"], 200)
        self.assertEqual(recorded["report"]["audit_seed"], 730042)
        self.assertEqual(recorded["report"]["state_kind"], "raw")
        self.assertFalse(recorded["report"]["training_or_retuning_permitted"])

    def test_every_frozen_audit_input_hash_matches(self):
        hashes = self.recorded["report"]["protected_inputs_unchanged"]
        self.assertTrue(all(p.file_sha256(Path(path)) == expected for path, expected in hashes.items()))


if __name__ == "__main__":
    unittest.main()
