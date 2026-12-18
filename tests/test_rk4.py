"""Exercise the actual integration loops with dv_parallel/dt = v_parallel."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import orbit2d


class OrbitStages(unittest.TestCase):
    def velocities(self, two_point, dt):
        field = np.ones((2, 2))
        mesh = SimpleNamespace(rsurf=[1.], zsurf=[0.], theta=[0.], dist=[1.],
                               Bmag=field, Bphi=field, psi2d=field, psi_surf=1.)
        stages = []

        def rhs(q, m, r, z, mu, v):
            stages.append(v)
            return 0., 0., v

        with patch.multiple(orbit2d, var=mesh, rhs=rhs, qi=1., mi=1., dt_xgc=dt,
                            nsteps=1, max_step=2, debug=False), \
             patch.object(orbit2d.myinterp, "TwoD", return_value=(0, 0, 0., 0., 1.)), \
             patch.object(orbit2d.myinterp, "OneD_NL", return_value=2.):
            # The two ends have the same R and start with v_parallel = 1.
            args = (False, 0, 1., 0., 1., .2, 0., 2., 1.)
            if two_point:
                orbit2d.calc_orb_2p(*args)
            else:
                orbit2d.calc_orb(*args, False)
        return stages

    def test_velocity_stages_and_signed_updates(self):
        for two_point in (False, True):
            stages = self.velocities(two_point, .1)
            stride = 8 if two_point else 4
            for offset, h in ((0, .1), (4, -.1)) if two_point else ((0, .1),):
                k2 = 1 + h/2
                k3 = 1 + h*k2/2
                k4 = 1 + h*k3
                np.testing.assert_allclose(stages[offset:offset+4], [1., k2, k3, k4])
                self.assertAlmostEqual(stages[stride+offset], 1+h+h**2/2+h**3/6+h**4/24)
