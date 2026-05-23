import numpy as np


class RUL:
    """
    Remaining Useful Life matrix indexed by (machine i, mode k).

    A discrete Markov degradation process where RUL[i][k] is decremented by 1 with probability p
    on each job completion under mode k by machine i (independent across (i,k)).
    A couple is "broken" when RUL[i][k] == 0; the mode k is then unavailable
    until corrective maintenance resets it to rul_init.
    """

    def __init__(self, m: int, X: int, rul_init: int, p: float, rng: np.random.Generator):
        self.m = m
        self.X = X
        self.rul_init = rul_init
        self.p = p
        self.rng = rng
        self.matrix = np.full((m, X), rul_init, dtype=np.int32)

    def step_on_completion(self, machine_idx: int, active_mode: int) -> None:
        if self.rng.random() < self.p:
            self.matrix[machine_idx, active_mode] = max(
                0, int(self.matrix[machine_idx, active_mode]) - 1
            )

    def reset_couple(self, i: int, k: int) -> None:
        self.matrix[i, k] = self.rul_init

    def min_per_mode(self) -> np.ndarray:
        return self.matrix.min(axis=0)

    def blocked_modes(self) -> list[int]:
        return np.where(self.min_per_mode() == 0)[0].tolist()

    def is_broken_on_active(self, active_mode: int) -> list[int]:
        return [i for i in range(self.m) if int(self.matrix[i, active_mode]) == 0]
