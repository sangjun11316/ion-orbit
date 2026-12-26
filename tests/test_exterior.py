"""Check signed loss trajectories and packed exterior file selections."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import exterior
import orbit2d


class ExteriorPaths(unittest.TestCase):
    def integrate(self, accel, branch, limit=6, exit_at=10.):
        field = np.ones((2, 2))
        mesh = SimpleNamespace(rsurf=[1.], zsurf=[0.], theta=[0.], dist=[1.], zx=-1.,
                               Bmag=field, Bphi=field, psi2d=field, psi_surf=1.)

        def rhs(q, m, r, z, mu, v):
            return (1. if r < exit_at else np.nan), 0., 0.

        with patch.multiple(orbit2d, var=mesh, rhs=rhs, qi=1., mi=1., dt_xgc=.1,
                            nsteps=2, max_step=limit, nt=4, debug=False), \
             patch.object(orbit2d.myinterp, "TwoD", return_value=(0, 0, 0., 0., 1.)), \
             patch.object(orbit2d.myinterp, "OneD_NL", return_value=.1):
            return orbit2d.calc_orb(False, 7, 1.5, 0., 1., 0., 0., 2., accel, True, branch)

    def test_return_and_retry(self):
        branch = exterior.Branch(7, 1)
        self.assertEqual(self.integrate(1, branch, limit=3)[1], 0.)
        self.assertEqual(len(branch.paths[0]), 0)
        expected = self.integrate(2, None, limit=3)
        actual = self.integrate(2, branch, limit=3)
        self.assertEqual(actual[:2], expected[:2])
        np.testing.assert_allclose(branch.paths[0][:,0], [1., 1.2, 1.4, 1.5])
        self.assertAlmostEqual(branch.tau[0], .5)
        self.assertEqual(branch.stop[0], 0)

    def test_last_valid_point_and_reverse_time(self):
        branch = exterior.Branch(7, 1)
        self.assertTrue(self.integrate(1, branch, exit_at=1.12)[0])
        self.assertEqual(branch.stop[0], 1)
        self.assertAlmostEqual(branch.paths[0][-1,0], 1.1)
        self.integrate(-1, branch, limit=2)
        self.assertEqual(branch.stop[0], -1)
        self.assertAlmostEqual(branch.tau[0], -.2)
        np.testing.assert_allclose(branch.paths[0][:,0], [1., .9, .8])
        np.testing.assert_allclose(branch.paths[0][:,2], 1.)

    def test_rank_offset_and_missing_backward(self):
        fw, bw = exterior.Branch(3, 2), exterior.Branch(3, 2)
        a = np.arange(6.).reshape(2,3)
        fw.from_gpu((np.array([0,1]), np.array([.1,.2]), None, np.array([2,3]), a, a+10, a+20))
        bw.store(4, 1, -.1, 2, a[0], a[0], a[0])
        comm = SimpleNamespace(Get_rank=lambda:1, exscan=lambda n:9, allreduce=lambda n:16)
        with patch.object(exterior, "open_bp") as bp:
            exterior.write_exterior(comm, True, "case", 5, fw, bw)
        data = {call.args[0]:call.args[1:] for call in bp.return_value.write.call_args_list}
        np.testing.assert_array_equal(data["start"][0], [[9,11],[11,14]])
        np.testing.assert_array_equal(data["steps"][0], [[2,0],[3,2]])
        self.assertEqual(data["trajectory"][2], [9,0])
        np.testing.assert_array_equal(data["trajectory"][0][:,0], [0,1,3,4,5,0,1])

    def test_serial_bp_forward_only(self):
        fw, bw = exterior.Branch(0, 1), exterior.Branch(0, 1)
        fw.store(0, 0, .1, 2, [1.,2.], [3.,4.], [5.,6.])
        comm = SimpleNamespace(Get_rank=lambda:0, exscan=lambda n:None, allreduce=lambda n:n,
                               gather=lambda n,root:[n], Gatherv=lambda a,b,root:np.copyto(b[0],a))
        with patch.object(exterior, "open_bp") as bp:
            exterior.write_exterior(comm, False, "case", 1, fw, bw)
        data = {call.args[0]:call.args[1] for call in bp.return_value.write.call_args_list}
        np.testing.assert_array_equal(data["trajectory"], [[1.,3.,5.],[2.,4.,6.]])
        np.testing.assert_array_equal(data["steps"], [[2,0]])
        bp.return_value.write_attribute.assert_called_once_with("orbit_id","case")
