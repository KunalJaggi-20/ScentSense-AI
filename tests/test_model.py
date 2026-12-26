"""Fast unit tests using hand-written structures and no CSV."""

import unittest

import numpy as np

from scentsense.ensemble import DescriptorTable, EnsembleModel, diversify, label_discount
from scentsense.evaluation import benchmark_folds
from scentsense.features import fingerprint, parse, smallest_ring
from scentsense.model import GraphKernel, ScentModel, metrics, split, top_three


class StructureTests(unittest.TestCase):
    def test_equivalent_encodings(self):
        for a, b in [("CCO", "OCC"), ("CC(C)O", "OC(C)C"), ("c1ccccc1O", "Oc2ccccc2"),
                     ("C1CCCCC1", "C%12CCCCC%12"), ("C/C=C\\C", "CC=CC"),
                     ("C[C@H](O)C(=O)O", "CC(O)C(=O)O")]:
            self.assertEqual(fingerprint(a), fingerprint(b))

    def test_isomers_and_bonds(self):
        self.assertNotEqual(fingerprint("CCCC"), fingerprint("CC(C)C"))
        self.assertNotEqual(fingerprint("c1ccccc1"), fingerprint("C1CCCCC1"))
        self.assertEqual(fingerprint("CCO").paths["C-C-O"], 1)

    def test_ring_sizes_and_pair_counts(self):
        _, edges = parse("CC1CCC1")
        self.assertEqual([smallest_ring(edges, i) for i in range(5)], [0, 4, 4, 4, 4])
        ring = fingerprint("C1CCCCC1")
        self.assertEqual(len(ring.descriptors), 85)
        self.assertEqual(ring.basic["1/C:C"], 6)
        self.assertEqual(ring.basic["3/C:C"], 3)
        self.assertEqual(sum(ring.pairs.values()), 15)
        self.assertEqual(fingerprint("CC(C)(C)O"), fingerprint("OC(C)(C)C"))

    def test_malformed(self):
        for code in [None, "", "mint", "CO(", "C(C)(C)(C)(C)C", "CC#O", "C[Xx]",
                     "C1C1", "C=", "C11", "CO.", "C=1CC-1", "C" * 513]:
            with self.subTest(code=code), self.assertRaises(ValueError):
                fingerprint(code)

    def test_dataset_fragment_mode_is_explicit(self):
        with self.assertRaises(ValueError):
            fingerprint("CC(=O)[O-].[Na+]")
        self.assertEqual(fingerprint("CC(=O)[O-].[Na+]", dataset=True).summary[-1], 1)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.train = [fingerprint(s) for s in ("CCO", "CCCC", "O=C=O", "C1CC1")]
        self.y = np.eye(4)

    def test_train_kernel_and_held_out_transform(self):
        kernel = GraphKernel(self.train)
        k = kernel.matrix()
        np.testing.assert_allclose(k, k.T)
        np.testing.assert_allclose(k.diagonal(), 1)
        np.testing.assert_allclose(k, kernel.matrix(self.train))
        self.assertGreaterEqual(np.linalg.eigvalsh(k).min(), -1e-9)
        sizes = [len(vec.vocabulary_) for vec in kernel.vocabularies]
        novel = kernel.matrix([fingerprint("ClCBr")])
        self.assertTrue(np.all((novel >= 0) & (novel < 1)))
        self.assertEqual(sizes, [len(vec.vocabulary_) for vec in kernel.vocabularies])

    def test_joint_fit_and_ranking(self):
        model = ScentModel().fit(self.train, self.y)
        out = model.predict(self.train)
        self.assertTrue(model.explain("OCC", list("abcd"))["trainingMatch"])
        self.assertEqual(out.shape, (4, 4))
        self.assertEqual(metrics(out, self.y)["top1"], 1.0)
        np.testing.assert_array_equal(top_three(np.ones(4)), [0, 1, 2])

    def test_terms_fit_on_training_only(self):
        table = DescriptorTable([self.train[0]] * 50)
        self.assertIn("C-C-O", table.terms["paths"])
        query = table.transform([fingerprint("ClCBr")])
        self.assertNotIn("Br-C-Cl", table.terms["paths"])
        self.assertGreater(query[45].shape[1], 85)
        self.assertEqual(query[80].shape[1], 85)
        self.assertTrue(np.isfinite(query[45]).all())

    def test_repeated_notes_get_discounted_after_first_pick(self):
        y = np.array([[1., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        scores = diversify(np.array([[.9, .8, .7, .6]]), label_discount(y))
        np.testing.assert_array_equal(top_three(scores), [[0, 2, 3]])

    def test_combined_model_keeps_original_label_counts(self):
        y = self.y.copy()
        y[0, 1] = 1
        model = EnsembleModel().fit(self.train, y)
        scores = model.predict(self.train)
        self.assertEqual(scores.shape, y.shape)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(model.targets, y)
        report = model.explain("OCC", list("abcd"))
        self.assertEqual(len(report["notes"]), 3)
        for note in report["notes"]:
            self.assertEqual(note["count"], y[:, "abcd".index(note["name"])].sum())

    def test_benchmark_preserves_the_original_split_and_covers_all_rows(self):
        rows = np.arange(4983)
        groups = list(benchmark_folds(len(rows)))
        train, test = split(rows)
        np.testing.assert_array_equal(groups[0][0], train)
        np.testing.assert_array_equal(groups[0][1], test)
        for t, v in groups:
            self.assertFalse(np.intersect1d(t, v).size)
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in groups])), rows)

    def test_metrics_keep_hits_and_precision_separate(self):
        scores = np.array([[.8, .7, .2, .1], [.8, .7, .4, .05]])
        truth = np.array([[0, 1, 1, 0], [0, 0, 0, 1]])
        result = metrics(scores, truth)
        self.assertEqual(result["top1"], 0)
        self.assertEqual(result["hit3"], 0.5)
        self.assertAlmostEqual(result["precision3"], 2 / 6)


if __name__ == "__main__":
    unittest.main()
