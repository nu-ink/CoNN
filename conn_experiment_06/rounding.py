"""Integer-only BF16 round-to-nearest, ties-to-even."""


def round_bf16(sign, product_significand, exponent):
    """Round (-1)**sign * product_significand * 2**exponent exactly."""
    if any(type(x) is not int for x in (sign, product_significand, exponent)):
        raise TypeError("rounding components must be integers")
    if sign not in (0, 1) or product_significand < 0:
        raise ValueError("invalid sign or negative magnitude")
    sign_bits = sign << 15
    if product_significand == 0:
        return sign_bits

    # Choose the normal eight-bit significand grid, clamped to subnormal units.
    leading_exponent = product_significand.bit_length() - 1 + exponent
    if leading_exponent > 127:
        return sign_bits | 0x7F80
    quantum = max(-133, leading_exponent - 7)
    shift = quantum - exponent
    if shift <= 0:
        retained = product_significand << -shift
    else:
        retained = product_significand >> shift
        discarded = product_significand - (retained << shift)
        halfway = 1 << (shift - 1)
        if discarded > halfway or (discarded == halfway and retained & 1):
            retained += 1
    if retained == 256:
        retained = 128
        quantum += 1
    if quantum > 120:
        return sign_bits | 0x7F80
    if retained < 128:
        return sign_bits | retained
    return sign_bits | ((quantum + 134) << 7) | (retained - 128)
