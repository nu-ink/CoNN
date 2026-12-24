"""Exact integer decomposition and reconstruction of raw BF16 encodings."""


def decompose_bf16(bits):
    """Return sign, integer significand, scaling exponent, and classification."""
    if type(bits) is not int:
        raise TypeError("bits must be an integer (not bool)")
    if not 0 <= bits <= 0xFFFF:
        raise ValueError("bits must be between 0 and 65535 inclusive")

    sign = (bits >> 15) & 1
    encoded_exponent = (bits >> 7) & 0xFF
    fraction = bits & 0x7F

    if encoded_exponent == 255:
        significand, exponent = None, None
        classification = "infinity" if fraction == 0 else "nan"
    elif encoded_exponent == 0:
        significand = fraction
        exponent = -133 if fraction else 0
        classification = "subnormal" if fraction else "zero"
    else:
        significand = 128 + fraction
        exponent = encoded_exponent - 134
        classification = "normal"

    return {
        "sign": sign,
        "significand": significand,
        "exponent": exponent,
        "classification": classification,
    }


def reconstruct_bf16(sign, significand, exponent):
    """Reassemble canonical finite components returned by decompose_bf16.

    Equivalent but noncanonical representations are outside this interface.
    """
    if any(type(value) is not int for value in (sign, significand, exponent)):
        raise TypeError("finite components must be integers (not bool)")
    if sign not in (0, 1):
        raise ValueError("sign must be 0 or 1")

    if significand == 0 and exponent == 0:
        encoded_exponent, fraction = 0, 0
    elif 1 <= significand <= 127 and exponent == -133:
        encoded_exponent, fraction = 0, significand
    elif 128 <= significand <= 255 and -133 <= exponent <= 120:
        encoded_exponent = exponent + 134
        fraction = significand - 128
    else:
        raise ValueError("components must describe a canonical finite BF16 value")

    return (sign << 15) | (encoded_exponent << 7) | fraction
