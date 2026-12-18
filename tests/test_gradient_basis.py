from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import numpy as np
from runtime import gradient_bp_sign
import setup


class GradientBasisTests(unittest.TestCase):
    def test_equilibrium_sign(self):
        reader = Mock()
        with patch("runtime.open_bp", return_value=nullcontext(reader)) as op:
            self.assertEqual(gradient_bp_sign("run", np.ones(2)), 1)
            op.assert_not_called()
            for sign in (-1, 1, 0):
                reader.scalar.return_value = sign
                if sign:
                    self.assertEqual(gradient_bp_sign("run", np.array([0, 1])), sign)
                else:
                    with self.assertRaisesRegex(ValueError, "bp_sign"):
                        gradient_bp_sign("run", np.array([0, 1]))
                reader.scalar.assert_called_with("bp_sign")

    def test_signed_field_same_gradient(self):
        # e_psi=(.8,.6), e_theta=(-.6,.8). The second row is already R/Z.
        count = np.ones(2, dtype=int)
        idx = np.array([[1, 1]])
        for bp in (-1., 1.):
            for bt in (-1., 1.):
                B = np.array([[-.6*bp, 0], [.8*bp, 0], [bt, bt]])
                with patch.multiple(setup, create=True, B=B, bp_sign=bp, nnode=2,
                                    basis=np.array([0, 1]), nelement_r=count, nelement_z=count,
                                    eindex_r=idx, eindex_z=idx, value_r=np.array([[2., 3.]]),
                                    value_z=np.array([[4., 5.]])):
                    dr, dz = setup.grid_deriv(0, 1, np.array([1., 0.]))
                    np.testing.assert_allclose(dr, [-.8, 3.])
                    np.testing.assert_allclose(dz, [4.4, 5.])
