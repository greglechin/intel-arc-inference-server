import numpy as np

from tools.oracle.row_error import bf16_rows, errors, int8_rows


def test_forms():
    x = np.random.default_rng(1).standard_normal((50, 256)).astype(np.float32)
    x[:, 7] = 30   # one large value a row
    e = {b: errors(x, int8_rows(x, b))[0].mean() for b in (64, 32, 16)}
    assert e[64] > e[32] > e[16] > errors(x, bf16_rows(x))[0].mean() > 0
    y = int8_rows(x, 16)
    assert np.array_equal(y[:, 7], x[:, 7]) and np.abs(y - x)[:, :16].max() <= 30 / 254 * 1.001
    assert np.array_equal(int8_rows(np.zeros((2, 64), np.float32), 64), np.zeros((2, 64)))
    v = np.array([1.00390625, 1.01171875, -1.00390625], np.float32)   # halves between two bf16 values: to the even one
    assert bf16_rows(v).tolist() == [1.0, 1.015625, -1.0]
