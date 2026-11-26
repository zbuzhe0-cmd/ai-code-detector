from features import code_features


def test_valid_features():
    values = code_features("def f(x):\n    return x + 1\n")
    assert len(values) == 16
    assert all(isinstance(x, (int, float)) for x in values)


def test_invalid_code_does_not_crash():
    assert len(code_features("def broken(")) == 16

