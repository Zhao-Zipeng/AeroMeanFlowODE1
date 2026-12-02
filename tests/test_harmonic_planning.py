"""Verify harmonic planning against exhaustive subsets, including gradients and ties."""

from itertools import combinations
import unittest

import torch

from policy.flow_planning import detached_harmonic_planning_loss, detached_softmin_planning_loss


class HarmonicPlanningTests(unittest.TestCase):
    def exhaustive(self, costs):
        k = costs.numel()
        return sum(torch.stack([costs[list(indices)].amin() for indices in combinations(range(k), m)]).mean() / m
                   for m in range(1, k + 1)) / sum(1 / m for m in range(1, k + 1))

    def test_all_subset_objective_and_gradient(self):
        generator = torch.Generator().manual_seed(23)
        for k in range(1, 8):
            for tied in (False, True):
                with self.subTest(k=k, tied=tied):
                    x = torch.rand(k, generator=generator, dtype=torch.double)
                    if tied:
                        x = (x * 3).round()
                    x = x.reshape(1, 1, k).requires_grad_()
                    actual, details = detached_harmonic_planning_loss(x, torch.ones_like(x, dtype=torch.bool))
                    expected = self.exhaustive(x.flatten())
                    torch.testing.assert_close(actual, expected)
                    gradient, = torch.autograd.grad(actual, x)
                    reference, = torch.autograd.grad(expected, x)
                    torch.testing.assert_close(gradient, reference)
                    torch.testing.assert_close(gradient, details['plan_weights'])
                    self.assertFalse(details['plan_weights'].requires_grad)

    def test_equal_costs_are_uniform_and_permutation_equivariant(self):
        x = torch.tensor([[[.5, .1, .5, .3], [.2, .2, .2, .2]]], dtype=torch.double, requires_grad=True)
        valid = torch.ones_like(x, dtype=torch.bool)
        loss, details = detached_harmonic_planning_loss(x, valid)
        torch.testing.assert_close(details['plan_weights'][0, 1], torch.full((4,), .25, dtype=x.dtype))
        torch.testing.assert_close(details['plan_weights'][0, 0], torch.tensor([.14, .48, .14, .24], dtype=x.dtype))
        permutation = torch.tensor([2, 0, 3, 1])
        permuted, other = detached_harmonic_planning_loss(x[..., permutation], valid[..., permutation])
        torch.testing.assert_close(loss, permuted)
        torch.testing.assert_close(other['plan_weights'], details['plan_weights'][..., permutation])
        gradient, = torch.autograd.grad(loss, x)
        torch.testing.assert_close(gradient, details['plan_weights'] / 2)

    def test_masked_candidates_and_inactive_groups(self):
        x = torch.tensor([[[4., -100., 1., 2.], [3., 4., 5., 6.], [1., 2., 3., 4.]]], requires_grad=True)
        valid = torch.tensor([[[True, False, True, True], [False]*4, [True]*4]])
        active = torch.tensor([[True, False, False]])
        loss, details = detached_harmonic_planning_loss(x, valid, active)
        torch.testing.assert_close(loss, self.exhaustive(x[0, 0, valid[0, 0]]))
        torch.testing.assert_close(details['plan_weights'][0, 0].sum(), torch.tensor(1.))
        self.assertEqual(details['plan_weights'][~valid].count_nonzero(), 0)
        loss.backward()
        self.assertEqual(x.grad[~valid].count_nonzero(), 0)
        self.assertEqual(x.grad[0, 1:].count_nonzero(), 0)

    def test_pathwise_gradcheck(self):
        x = torch.tensor([[[.1, .8, .3, .5]]], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda values: detached_harmonic_planning_loss(values.square(), torch.ones_like(values, dtype=torch.bool))[0],
            (x,)))

    def test_invalid_inputs_fail(self):
        x = torch.ones(1, 1, 4)
        valid = torch.ones_like(x, dtype=torch.bool)
        for value in (float('nan'), float('inf'), -float('inf')):
            broken = x.clone()
            broken[..., 0] = value
            with self.subTest(value=value), self.assertRaises(FloatingPointError):
                detached_harmonic_planning_loss(broken, valid)
        for values, mask, active in ((x, ~valid, None), (x, ~valid, torch.ones(1, 1, dtype=torch.bool)),
                                     (x, valid.float(), None), (x, valid, torch.ones(1, 2, dtype=torch.bool)),
                                     (x[..., :0], valid[..., :0], None)):
            with self.assertRaises(ValueError):
                detached_harmonic_planning_loss(values, mask, active)

    def test_softmin_still_uses_cost_gaps(self):
        x = torch.tensor([[[.1, .3, .5, .8]]], dtype=torch.double, requires_grad=True)
        loss, details = detached_softmin_planning_loss(x, torch.ones_like(x, dtype=torch.bool), tau_plan=.2)
        expected = torch.softmax(-x.detach()/.2, dim=-1)
        gradient, = torch.autograd.grad(loss, x)
        torch.testing.assert_close(details['plan_weights'], expected)
        torch.testing.assert_close(gradient, expected)


if __name__ == '__main__':
    unittest.main()
