"""Exact row-budget configuration shared by Gaussian and logistic studies."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    batch: int=200
    fresh: int=40
    rounds: int=100
    d: int=5
    test_size: int=2048
    reference_size: int=256
    ridge: float=1e-4

    @property
    def synthetic(self): return self.batch-self.fresh

    def validate(self):
        if not (self.batch>self.d+2 and 0<=self.fresh<=self.batch and self.rounds>=1
                and self.d>=1 and self.test_size>=1 and self.reference_size>=1):
            raise ValueError('invalid fixed training budget')
