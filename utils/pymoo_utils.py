import numpy as np
from pymoo.core.mutation import Mutation  # Added for Custom Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling


class RandomResettingMutation(Mutation):
    """
    Randomly replaces integer genes with a new valid integer from the search space,
    based on a defined mutation probability (prob).
    """

    def __init__(self, prob=0.1, **kwargs):
        super().__init__(**kwargs)
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        xl = np.array(problem.xl)
        xu = np.array(problem.xu)
        random_genes = np.random.randint(low=xl, high=xu + 1, size=X.shape)

        mask = np.random.random(X.shape) < self.prob

        X_mutated = np.where(mask, random_genes, X)

        return X_mutated


class CompletelyRandomMutation(Mutation):
    """
    Ignores the input individual and generates a completely random new configuration.
    This effectively turns any evolutionary algorithm into a pure Random Search.
    """

    def _do(self, problem, X, **kwargs):
        xl = np.array(problem.xl)
        xu = np.array(problem.xu)
        return np.random.randint(low=xl, high=xu + 1, size=X.shape)
