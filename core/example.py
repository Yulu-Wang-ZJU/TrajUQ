"""Small synthetic illustration; no experiment data or fitted parameters."""

import numpy as np
from readout_core import level_and_center, mean_kernel, distribution_kernel, joint_kernel


def main():
    # Records 0 and 1 share the same endpoint mean but differ in dispersion.
    # Records 0 and 2 share centered branch variation but differ in score level.
    scores = np.array([
        [[0.1, 0.3], [0.3, 0.5]],
        [[0.2, 0.4], [0.2, 0.4]],
        [[0.6, 0.7], [0.8, 0.9]],
    ])
    O, U = level_and_center(scores[:, :, -1], scores)
    # Demonstration constants, not scales or bandwidths from the experiments.
    K_O = mean_kernel(O, O, logit_center=0.0, logit_scale=1.0, bandwidth_sq=1.0)
    K_U = distribution_kernel(
        U, U, point_center=np.zeros(2), point_scale=np.full(2, 0.1),
        point_bandwidth_sq=1.0, distribution_bandwidth_sq=1.0,
    )
    np.set_printoptions(precision=4, suppress=True)
    print("Synthetic endpoint means O:\n", O)
    print("Synthetic centered points U:\n", U)
    print("Mean kernel K_O:\n", K_O)
    print("Distribution kernel K_U:\n", K_U)
    print("Joint kernel K_A:\n", joint_kernel(K_O, K_U))


if __name__ == "__main__":
    main()
