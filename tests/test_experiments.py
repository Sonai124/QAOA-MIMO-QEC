from itertools import product

import numpy as np
import pytest

from qaoa_mimo_qec import experiments, run_mimo_qec_benchmark


@pytest.mark.parametrize(
    "channel, sent_bits, seed, options, symbol_scale, symbol_offset",
    [
        pytest.param([[1, 1], [0, 1]], [1, 0], 2, {}, 1, 0, id="default-binary"),
        pytest.param(
            [[1, 1], [0, 1]], [1, 0], 2, {"use_bpsk_pm1": True}, 2, -1, id="bpsk"
        ),
        pytest.param(
            [[1, -2], [0, 1]],
            [0, 0],
            11,
            {"use_bpsk_pm1": True},
            2,
            -1,
            id="bpsk-zero-linear-term",
        ),
    ],
)
def test_noiseless_detection_objective(
    monkeypatch, channel, sent_bits, seed, options, symbol_scale, symbol_offset
):
    channel = np.array(channel, dtype=float)
    sent_bits = np.array(sent_bits)
    candidates = np.array(list(product((0, 1), repeat=sent_bits.size)))
    received = channel @ (symbol_scale * sent_bits + symbol_offset)
    candidate_symbols = symbol_scale * candidates + symbol_offset
    squared_residuals = np.sum((received - candidate_symbols @ channel.T) ** 2, axis=1)

    def solve_exactly(_solver, qp):
        objective_costs = np.array([qp.objective.evaluate(bits) for bits in candidates])
        np.testing.assert_allclose(
            objective_costs - objective_costs[0],
            squared_residuals - squared_residuals[0],
        )
        detected_bits = candidates[np.argmin(objective_costs)]
        np.testing.assert_array_equal(detected_bits, sent_bits)
        return detected_bits

    monkeypatch.setattr(experiments, "make_qaoa_mimo_solver", lambda **kwargs: None)
    monkeypatch.setattr(experiments, "solve_binary_qp", solve_exactly)
    result, = run_mimo_qec_benchmark(
        channel, snr_db_values=[np.inf], experiments=1, nrep=1, seed=seed, **options
    )

    assert result["ber_uncoded"] == 0.0
    assert result["ber_rep_majority"] == 0.0
