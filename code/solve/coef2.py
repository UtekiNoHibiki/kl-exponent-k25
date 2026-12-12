# coef2.py — 24 Nov 2026: like ..\coef.py, but for lambda = 2^(p/2^e) (Neon's dyadic exponents): gamma = p/2^e exactly,
# a2 = 2^(-2 gamma), b1 = 2^(gamma (alpha - 2)), b3 = 2^(gamma (alpha - 1)), alpha = log2 3; mpmath at 80 digits, scaled 2^40,
# floored, minus 1, so each is a rigorous integer LOWER bound. Usage: python -I coef2.py p e -> one JSON line
import sys, json, mpmath
mpmath.mp.dps = 80
p, e = int(sys.argv[1]), int(sys.argv[2])
g = mpmath.mpf(p) / mpmath.mpf(2) ** e
alpha = mpmath.log(3, 2)
S = mpmath.mpf(2) ** 40
vals = {'a2': mpmath.power(2, -2 * g), 'b1': mpmath.power(2, g * (alpha - 2)), 'b3': mpmath.power(2, g * (alpha - 1))}
out = {'p': p, 'e': e, 'gamma': mpmath.nstr(g, 16), 'P': 1, 'Q': 1, 'scale_bits': 40}
for k, v in vals.items():
    out[k] = int(mpmath.floor(v * S)) - 1
    out[k + '_value'] = mpmath.nstr(v, 30)
print(json.dumps(out))
