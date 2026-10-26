"""Checks for population integration, teacher alignment, and variance SEs."""
import unittest
import numpy as np
from classification.model import sigmoid
from classification.method2.variance import conditional_moments, align_teachers, training_variance


class VarianceTests(unittest.TestCase):
    def test_conditional_moments(self):
        theta = np.array([[0., 0., 0.], [1.5, 0., -.7]])
        mean, noise, spread = conditional_moments(theta)
        np.testing.assert_allclose([mean[0], noise[0], spread[0]], [.5, .25, 0.])
        np.testing.assert_allclose(noise+spread, mean*(1-mean), atol=1e-14)
        np.testing.assert_allclose(noise, conditional_moments(theta, 160)[1], atol=1e-10)

    def test_teacher_alignment_removes_task_variation(self):
        c = dict(d=3, batch_size=20, trajectories=6)
        theta = np.empty((2, 6, 4))
        for s in range(6):
            rng = np.random.default_rng([8, s, 0])
            rng.normal(size=(20, 3))
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            theta[:, s] = np.r_[1.5*u, -.7]
        aligned = align_teachers(theta, c, 8)
        np.testing.assert_allclose(aligned, np.broadcast_to([1.5, 0., 0., -.7], aligned.shape), atol=1e-14)
        X = np.random.default_rng(4).normal(size=(15, 3))
        p = sigmoid(aligned[..., :-1]@X.T + aligned[..., -1, None])
        np.testing.assert_allclose(training_variance(p)[0], 0., atol=1e-14)

    def test_jackknife_matches_explicit_deletions(self):
        p = np.random.default_rng(5).uniform(size=(4, 9, 17))
        var, se = training_variance(p)
        np.testing.assert_allclose(var, p.var(axis=1, ddof=1).mean(axis=1), atol=1e-14)
        leave = np.stack([np.delete(p, s, axis=1).var(axis=1, ddof=1).mean(axis=1)
                          for s in range(9)], axis=1)
        expected = np.sqrt(8/9*((leave-leave.mean(axis=1)[:, None])**2).sum(axis=1))
        np.testing.assert_allclose(se, expected, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
