import runpy
import unittest

gpu = runpy.run_path("scripts/gen5-gpu.py")

class TestGpu(unittest.TestCase):
    def test_numeric_conversion(self):
        example={"x":[.4,.8],"move":"calmmind","switchTo":None,"tera":True}
        self.assertEqual(gpu["numeric"](example,2,10),[.4,.8,0,1,1,.1])
        example.update(move=None,switchTo='pikachu',tera=False)
        self.assertEqual(gpu["numeric"](example,2,10),[.4,.8,1,0,0,.1])
        example.update(move='thunderbolt')
        with self.assertRaises(ValueError): gpu["numeric"](example,2,10)
    def test_training_only(self):
        self.assertIsNone(gpu["split"]("dev",300))
        self.assertEqual(gpu["split"]("train",30),"tune")
        self.assertEqual(gpu["split"]("train",31),"fit")
unittest.main()
