"""Shared scientific-notation suffix for all trajectory-conditioned codecs."""
import math

from .codecs import EOS
from .observations import terms


class CoefficientCodec:
    def __init__(self, skeleton, offset):
        self.skeleton = skeleton
        self.offset = offset
        self.size = offset + 14
        self.vocab = [*skeleton.vocab, *[None] * (offset - skeleton.size),
                      '<coefficients>', '<positive>', '<negative>', '<exponent-negative>',
                      *[f'<digit:{d}>' for d in range(10)]]

    def invalid_ids(self):
        return [0, 2, *range(self.skeleton.size, self.offset)]

    def encode(self, gre, coefficients):
        if len(coefficients) != len(terms(gre)):
            raise ValueError('Coefficients must match the ordered equation terms')
        sequence = [*self.skeleton.encode(gre)[:-1], self.offset]
        for value in coefficients:
            if not math.isfinite(value):
                raise ValueError('Nonfinite coefficient')
            mantissa, exponent = f'{abs(value):.3e}'.split('e')
            exp = int(exponent)
            sequence.extend([self.offset + (2 if value < 0 else 1),
                             *[self.offset + 4 + int(d) for d in mantissa.replace('.', '')],
                             self.offset + (3 if exp < 0 else 1),
                             *[self.offset + 4 + int(d) for d in f'{abs(exp):03d}']])
        return [*sequence, EOS]

    def decode_equation(self, ids):
        if ids[-1:] not in ((EOS,), [EOS]):
            raise ValueError('Incomplete equation')
        end = ids.index(self.offset)
        gre = self.skeleton.decode((*ids[:end], EOS))
        payload = ids[end + 1:-1]
        if len(payload) != 9 * len(terms(gre)):
            raise ValueError('Coefficient count does not match equation terms')
        values = []
        for start in range(0, len(payload), 9):
            sign, *digits, exp_sign, a, b, c = payload[start:start+9]
            if sign not in (self.offset+1, self.offset+2) or exp_sign not in (self.offset+1, self.offset+3):
                raise ValueError('Invalid coefficient sign')
            numbers = [d-self.offset-4 for d in (*digits, a, b, c)]
            if any(not 0 <= n <= 9 for n in numbers):
                raise ValueError('Invalid coefficient digit')
            d, e, f, g, a, b, c = numbers
            exponent = (100*a + 10*b + c) * (-1 if exp_sign == self.offset+3 else 1)
            value = float(f'{d}.{e}{f}{g}e{exponent}')
            if not math.isfinite(value):
                raise ValueError('Nonfinite decoded coefficient')
            values.append(-value if sign == self.offset+2 else value)
        return gre, values

    def decode(self, ids):
        return self.decode_equation(ids)[0]
