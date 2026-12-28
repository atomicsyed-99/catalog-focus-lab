import tempfile
import unittest
from pathlib import Path
from focus import (correlate, blur, scores, grayscale, choose_threshold,
                   metrics, read_pgm, write_pgm, synthetic_pairs, LAPLACE, GAUSSIAN)

class FocusTests(unittest.TestCase):
    def test_hand_computed_kernel(self):
        image=[[0,1,2],[3,4,5],[6,7,8]]
        self.assertEqual(correlate(image,[[0,0,0],[0,0,1],[0,0,0]]),[[5]])
    def test_constant_no_edge(self):
        image=[[.4]*7 for _ in range(7)]
        self.assertAlmostEqual(scores(image)["raw_laplacian"],0)
        self.assertAlmostEqual(scores(image)["normalized"],0,places=9)
        self.assertAlmostEqual(blur(image)[0][0],.4)
    def test_padding_stride(self):
        image=[[1]*5 for _ in range(5)]
        self.assertEqual(correlate(image,GAUSSIAN,"same",2),[[1]*3]*3)
        self.assertEqual(correlate(image,GAUSSIAN,"valid",2),[[1]*2]*2)
    def test_invalid_inputs(self):
        for image in ([],[[1],[1,2]],[[1]]):
            with self.assertRaises(ValueError): correlate(image,LAPLACE)
        with self.assertRaises(ValueError): correlate([[1]*3]*3,LAPLACE,stride=0)
    def test_contrast_scaling(self):
        _,_,image=next(synthetic_pairs(5,1))
        a=scores(image); b=scores([[v*.5 for v in row] for row in image])
        self.assertAlmostEqual(b["raw_laplacian"],a["raw_laplacian"]/4,places=10)
        self.assertAlmostEqual(a["normalized"],b["normalized"],places=10)
    def test_blur_reduces_edge_score(self):
        image=[[float((x//2)%2) for x in range(24)] for _ in range(24)]
        self.assertGreater(scores(image)["raw_laplacian"],scores(blur(image,3))["raw_laplacian"])
        self.assertGreater(scores(image)["normalized"],scores(blur(image,3))["normalized"])
    def test_calibration_and_metrics(self):
        validation=[(.1,0),(.2,0),(.5,1),(.9,1)]
        threshold=choose_threshold(validation)
        self.assertAlmostEqual(threshold,.35)
        self.assertEqual(metrics(validation,threshold)["accuracy"],1)
        self.assertEqual(metrics([(.8,0),(.1,1)],threshold)["blur_accepted"],1)
    def test_pgm_roundtrip_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"sample.pgm"
            write_pgm(path,[[.5]*5 for _ in range(5)])
            self.assertAlmostEqual(read_pgm(path)[0][0],.5,delta=1/255)
            path.write_text("P2\n5 5\n255\n400")
            with self.assertRaises(ValueError): read_pgm(path)
    def test_split_reproducibility_and_grayscale(self):
        a=list(synthetic_pairs(5,2)); b=list(synthetic_pairs(5,2))
        self.assertEqual(a,b)
        self.assertEqual({y for _,y,_ in a},{0,1})
        self.assertTrue({i for i,_,_ in a}.isdisjoint(i for i,_,_ in synthetic_pairs(6,2)))
        self.assertAlmostEqual(grayscale([[(1,0,0)]])[0][0],.2126)

if __name__=="__main__": unittest.main()
