"""Independent exact rational baseline; no production arithmetic imports."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache


def _validate(bits):
    if type(bits) is not int:
        raise TypeError("BF16 encoding must be an integer")
    if not 0 <= bits <= 65535:
        raise ValueError("BF16 encoding must be in [0, 65535]")


@lru_cache(maxsize=32769)
def _magnitude(bits):
    """Positive finite value, with 0x7F80 representing virtual 2**128."""
    exponent, fraction = divmod(bits, 128)
    if exponent == 0:
        return Fraction(fraction, 2**133)
    # The virtual successor of the maximum finite value defines overflow ties.
    power = exponent - 127
    scale = Fraction(2**power) if power >= 0 else Fraction(1, 2**-power)
    return (1 + Fraction(fraction, 128)) * scale


def round_fraction(sign, magnitude):
    """Round a nonnegative exact Fraction by searching adjacent BF16 values."""
    if magnitude < 0:
        raise ValueError("magnitude must be nonnegative")
    low, high = 0, 0x7F80
    while low < high:
        middle = (low + high) // 2
        if _magnitude(middle) < magnitude:
            low = middle + 1
        else:
            high = middle
    upper = low
    if upper == 0:
        chosen = 0
    else:
        lower = upper - 1
        midpoint = (_magnitude(lower) + _magnitude(upper)) / 2
        if magnitude < midpoint:
            chosen = lower
        elif magnitude > midpoint:
            chosen = upper
        else:
            chosen = lower if lower % 2 == 0 else upper
    return (sign << 15) | chosen


def reference_multiply(x_bits, y_bits):
    """Correctly rounded product using exact rationals and encoding bisection."""
    _validate(x_bits)
    _validate(y_bits)
    x, y = x_bits & 0x7FFF, y_bits & 0x7FFF
    sign = (x_bits >> 15) ^ (y_bits >> 15)
    if x > 0x7F80 or y > 0x7F80:
        return 0x7FC0
    if x == 0x7F80 or y == 0x7F80:
        if x == 0 or y == 0:
            return 0x7FC0
        return (sign << 15) | 0x7F80
    return round_fraction(sign, _magnitude(x) * _magnitude(y))


def reference_histogram(u, v):
    """Stream every individual input pair, without allocating a matrix."""
    for bits in u:
        _validate(bits)
    for bits in v:
        _validate(bits)
    return Counter(reference_multiply(x, y) for x in u for y in v)


def distinct_value_histogram(u, v):
    """Pair distinct raw input values, weighting by their multiplicities."""
    for bits in u:
        _validate(bits)
    for bits in v:
        _validate(bits)
    result = Counter()
    for x, nx in Counter(u).items():
        for y, ny in Counter(v).items():
            result[reference_multiply(x, y)] += nx * ny
    return result
