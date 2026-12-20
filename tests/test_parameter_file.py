"""Explicit parameter files must never fall back to the repository example."""
import contextlib
import importlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime import load_parameters


class SerialComm:
    def Get_rank(self):
        return 0

    def allgather(self, value):
        return [value]


class ParameterFileTests(unittest.TestCase):
    def test_explicit_file_and_remaining_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case parameters.py"
            path.write_text(
                "Ti = 391\n"
                "def configure(argv):\n"
                "    global received\n"
                "    received = argv\n"
                "def initialize(comm):\n"
                "    pass\n",
                encoding="utf-8",
            )
            with patch.dict(sys.modules), contextlib.redirect_stdout(io.StringIO()):
                options = ["--gpu-mode", "cpu", "--surf-psin", "0.99", "--Ti", "330"]
                module = load_parameters(SerialComm(), [str(path), *options])
                self.assertIs(importlib.import_module("parameters"), module)
                self.assertEqual(Path(module.__file__), path.resolve())
                self.assertEqual(module.Ti, 391)
                self.assertEqual(module.received, options)

    def test_surface_scan_from_shared_parameters(self):
        path = Path(__file__).resolve().parents[1] / "parameters.py"
        with patch.dict(sys.modules), contextlib.redirect_stdout(io.StringIO()):
            case = load_parameters(SerialComm(), [
                str(path), "--xgc", "xgca", "--surf-psin", "0.992",
                "--Ti", "400", "--pot-step", "3100", "--gpu-mode", "gpu",
            ])
            self.assertEqual((case.xgc, case.pot_steps, case.gpu_mode), ("xgca", [3100], "gpu"))
            self.assertEqual((case.surf_psin, case.Ti), (0.992, 400.0))
            attrs = {}
            case.write_parameters(SimpleNamespace(write_attribute=attrs.__setitem__), [])
            self.assertEqual(attrs["surf_psin"].item(), 0.992)
            self.assertEqual(attrs["Ti"].item(), 400.0)

            defaults = load_parameters(SerialComm(), [str(path)])
            surface = load_parameters(SerialComm(), [str(path), "--surf-psin", "1"])
            temperature = load_parameters(SerialComm(), [str(path), "--Ti", "330.5"])
            self.assertEqual((surface.surf_psin, surface.Ti), (1.0, defaults.Ti))
            self.assertEqual((temperature.surf_psin, temperature.Ti), (defaults.surf_psin, 330.5))

    def test_invalid_scan_options(self):
        path = Path(__file__).resolve().parents[1] / "parameters.py"
        for option, value in [("--surf-psin", "1.01"), ("--surf-psin", "nan"),
                              ("--Ti", "0"), ("--Ti", "inf")]:
            with self.subTest(option=option, value=value), patch.dict(sys.modules):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    load_parameters(SerialComm(), [str(path), option, value])
                self.assertEqual(result.exception.code, 2)

    def test_missing_argument_and_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.py"
            for args in ([], ["--gpu-mode", "cpu"], [str(path)]):
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as result:
                        load_parameters(SerialComm(), args)
                    self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
