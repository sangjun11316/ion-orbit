from contextlib import contextmanager
import unittest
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
            p0,dp=reference_potential("unused","xgc1","xgc.3d.00010.bp",[10,20],3)
            np.testing.assert_equal(p0,[15,15,15])
            np.testing.assert_equal(dp,[16,3,6])
            p0,dp=reference_potential("unused","xgc1","xgc.3d.00010.bp",None,3)
            np.testing.assert_equal(p0,[10,10,10])


if __name__=="__main__":
    unittest.main()
