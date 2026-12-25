import subprocess
import sys
import unittest


class LazyImportTest(unittest.TestCase):
    def test_importing_zoo_nn_loads_no_layer_and_no_triton(self):
        code = "import sys, zoo.nn, zoo.kernels; print([m for m in sys.modules if m == 'triton' or m.startswith(('zoo.nn.', 'zoo.kernels.'))])"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], text=True).strip(), "[]")

    def test_a_mixture_of_experts_module_does_not_load_triton_on_import(self):
        code = "import sys, zoo.nn.moe; print('triton' in sys.modules, 'zoo.kernels.gmm' in sys.modules)"
        self.assertEqual(subprocess.check_output([sys.executable, "-c", code], text=True).strip(), "False False")


if __name__ == "__main__":
    unittest.main()
