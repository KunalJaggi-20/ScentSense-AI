"""Fast unit tests using hand-written structures and no CSV."""

import unittest

import numpy as np

from scentsense.features import fingerprint
from scentsense.model import GraphKernel, ScentModel, metrics, top_three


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

    def test_metrics_keep_hits_and_precision_separate(self):
        scores = np.array([[.8, .7, .2, .1], [.8, .7, .4, .05]])
        truth = np.array([[0, 1, 1, 0], [0, 0, 0, 1]])
        result = metrics(scores, truth)
        self.assertEqual(result["top1"], 0)
        self.assertEqual(result["hit3"], 0.5)
        self.assertAlmostEqual(result["precision3"], 2 / 6)


if __name__ == "__main__":
    unittest.main()
