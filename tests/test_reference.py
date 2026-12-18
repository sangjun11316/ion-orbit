from contextlib import contextmanager
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import parameters
from xgc_io import open_bp
from unittest.mock import patch
import numpy as np
from potential import reference_potential


class PotentialTests(unittest.TestCase):
    def test_native_time_and_toroidal_average(self):
        class Reader:
            path="synthetic"
            def __init__(self,step):
                self.step=step
            def read(self,name):
                return np.full(3,self.step,dtype=float) if name=="pot0" else np.array([[self.step,2,4],[self.step+2,4,8]])
        @contextmanager
        def fake_step(directory,product,gstep,staged_product):
            yield Reader(gstep)
        with patch("potential.open_step",fake_step):
            p0,dp,sources=reference_potential("unused","xgc1",None,[10,20],3)
            np.testing.assert_equal(p0,[15,15,15])
            np.testing.assert_equal(dp,[16,3,6])
            self.assertEqual([s for path,s in sources],[10,20])

    def test_select_one_source(self):
        with patch.multiple(parameters, pot_file=None, pot_steps=None):
            parameters.configure([])
            self.assertEqual(parameters.pot_steps,[3000])
            parameters.configure(["--pot-file","avgpot.bp"])
            self.assertIsNone(parameters.pot_steps)
            parameters.configure(["--pot-step","10","--pot-step","20"])
            self.assertIsNone(parameters.pot_file)
            self.assertEqual(parameters.pot_steps,[10,20])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parameters.configure(["--pot-file","x.bp","--pot-step","100"])

    @unittest.skipUnless(find_spec("adios2"),"ADIOS2 is not installed")
    def test_exact_path_and_staged_selection(self):
        def write(path,steps):
            with open_bp(path,"w") as w:
                for step,value in steps:
                    w.write("gstep",np.array(step))
                    w.write("pot0",np.full(3,value),[3],[0],[3])
                    w.write("dpot",np.zeros(3),[3],[0],[3],end_step=True)

        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"other").mkdir()
            name="xgc.3d.00100.bp"
            target=root/"other"/name
            write(root/name,[(100,10.)])
            write(target,[(100,20.)])
            for filename in (Path("other")/name,target):
                p0,_,sources=reference_potential(root,"xgc1",filename,None,3)
                np.testing.assert_equal(p0,[20.]*3)
                self.assertEqual(sources,[(str(target.resolve()),100)])
            with self.assertRaises(FileNotFoundError):
                reference_potential(root,"xgc1",Path("missing")/name,None,3)
            write(root/"xgc.3d.bp",[(200,12.),(300,16.)])
            with self.assertRaisesRegex(ValueError,"--pot-step"):
                reference_potential(root,"xgc1","xgc.3d.bp",None,3)
            p0,_,sources=reference_potential(root,"xgc1",None,[100,300],3)
            np.testing.assert_equal(p0,[13.]*3)
            self.assertEqual([Path(p).name for p,_ in sources],[name,"xgc.3d.bp"])
            self.assertEqual([s for _,s in sources],[100,300])


if __name__=="__main__":
    unittest.main()
