import os
from math import gcd, isqrt

# Primes up to 1000, grouped at startup into chunks whose product fits in
# 62 bits, so one C-level gcd per chunk tests a whole block of primes.
_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
    71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
    151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
    233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
    317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
    419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499,
    503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601,
    607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691,
    701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809,
    811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907,
    911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
)

_CHUNKS = []
_prod = 1
_group = []
for _p in _PRIMES:
    if _prod > (1 << 62) // _p:
        _CHUNKS.append((_prod, tuple(_group)))
        _prod = 1
        _group = []
    _prod *= _p
    _group.append(_p)
_CHUNKS.append((_prod, tuple(_group)))
del _prod, _group, _p

# Deterministic Miller-Rabin base sets by size (all valid well past the
# 2^62 input bound): {2,7,61} below 2^32, first five primes below
# 2.152e12, and the known 7-base set below 2^64.
_BASES_SMALL = (2, 7, 61)
_BASES_MID = (2, 3, 5, 7, 11)
_BASES_BIG = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 4294967296:
        bases = _BASES_SMALL
    elif n < 2152302898747:
        bases = _BASES_MID
    else:
        bases = _BASES_BIG
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    nm1 = n - 1
    for a in bases:
        if a >= n:
            a %= n
            if a == 0:
                continue
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == nm1:
                break
        else:
            return False
    return True


_PM1_STAGES = None


def _build_pm1():
    """Stage exponents for Pollard's p-1 method, built lazily on the first
    hard composite so easy inputs never pay for them. Stage bounds
    1200/3000/7000: each stage raises the running value to the ratio of
    successive lcm(1..B) exponents (product of the prime powers that grow),
    which is one C-level pow. A 31-bit prime factor has a 7000-smooth
    p-1 often enough that this beats pure rho in expectation, while the
    total pow cost when it fails stays a small fraction of a rho run."""
    global _PM1_STAGES
    bounds = (1200, 3000, 7000)
    top = bounds[-1]
    sieve = bytearray(b"\x01") * (top + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(top ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    primes = [i for i in range(top + 1) if sieve[i]]
    stages = []
    prev = 1
    for bound in bounds:
        factors = []
        for p in primes:
            if p > bound:
                break
            q, k = p, 1
            while q * p <= bound:
                q *= p
                k += 1
            qp, kp = 1, 0
            if p <= prev:
                qp, kp = p, 1
                while qp * p <= prev:
                    qp *= p
                    kp += 1
            if k > kp:
                factors.append((p, k - kp, q // qp))
        level = [q for _, _, q in factors]
        while len(level) > 1:
            level = [level[i] * level[i + 1] if i + 1 < len(level)
                     else level[i] for i in range(0, len(level), 2)]
        stages.append((level[0], factors))
        prev = bound
    _PM1_STAGES = stages
    return stages


def _pminus1(n):
    """Return a nontrivial factor of n, or None. If a stage captures every
    prime factor at once (gcd == n), replay that stage prime power by
    prime power to separate them."""
    x = 2
    for ratio, factors in _PM1_STAGES or _build_pm1():
        before = x
        x = pow(x, ratio, n)
        g = gcd(x - 1, n)
        if g == 1:
            continue
        if g < n:
            return g
        x = before
        for p, k, q in factors:
            xb = x
            x = pow(x, q, n)
            g = gcd(x - 1, n)
            if g == 1:
                continue
            if g < n:
                return g
            x = xb
            for _ in range(k):
                x = pow(x, p, n)
                g = gcd(x - 1, n)
                if 1 < g < n:
                    return g
                if g == n:
                    return None
        return None
    return None


def pollard(n):
    """Brent's variant of Pollard's rho with batched gcd, unrolled inner
    loops, and the gcd product accumulated four terms at a time between
    reductions. Deterministic: fixed start, polynomial x^2 + c with c
    bumped only on failure. Once the search window reaches 1024 steps
    without a hit (so the smallest factor is probably large), one staged
    p-1 attempt is interleaved before rho resumes with its state intact."""
    c = 1
    tried_pm1 = False
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            if not tried_pm1 and r >= 1024:
                tried_pm1 = True
                d = _pminus1(n)
                if d is not None:
                    return d
            x = y
            if r >= 8:
                for _ in range(r >> 3):
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
                    y = (y * y + c) % n
            else:
                for _ in range(r):
                    y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = r - k
                if lim > 128:
                    lim = 128
                if lim == 128:
                    for _ in range(16):
                        y = (y * y + c) % n
                        a = x - y
                        y = (y * y + c) % n
                        b = x - y
                        y = (y * y + c) % n
                        d = x - y
                        y = (y * y + c) % n
                        q = q * a * b * d * (x - y) % n
                        y = (y * y + c) % n
                        a = x - y
                        y = (y * y + c) % n
                        b = x - y
                        y = (y * y + c) % n
                        d = x - y
                        y = (y * y + c) % n
                        q = q * a * b * d * (x - y) % n
                else:
                    for _ in range(lim):
                        y = (y * y + c) % n
                        q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            # Batch overshot (both factors, or a zero term): replay the
            # last batch one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


_FACTOR_CACHE = {}


def factor(n, out):
    # A large prime or composite cofactor can recur across inputs (and
    # inside one input); caching its factor list skips a repeat
    # Miller-Rabin / rho run.
    if n > 1000:
        cached = _FACTOR_CACHE.get(n)
        if cached is not None:
            out.extend(cached)
            return
        res = []
        _factor(n, res)
        _FACTOR_CACHE[n] = res
        out.extend(res)
    else:
        _factor(n, out)


def _factor(n, out):
    for prod, group in _CHUNKS:
        if n == 1:
            return
        if group[0] * group[0] > n:
            out.append(n)  # no factor <= sqrt(n) exists: n is prime
            return
        if gcd(n, prod) > 1:
            for p in group:
                while n % p == 0:
                    out.append(p)
                    n //= p
                if n == 1:
                    return
    if n == 1:
        return
    r = isqrt(n)
    if r * r == n:
        factor(r, out)
        factor(r, out)
        return
    if is_prime(n):
        out.append(n)
        return
    # Perfect cubes (prime powers with odd exponent) split instantly
    # instead of costing a rho run.
    r = round(n ** (1.0 / 3.0))
    while (r + 1) * (r + 1) * (r + 1) <= n:
        r += 1
    while r * r * r > n:
        r -= 1
    if r * r * r == n:
        factor(r, out)
        factor(r, out)
        factor(r, out)
        return
    d = pollard(n)
    factor(d, out)
    factor(n // d, out)


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(idir)[0]
    with open(idir + "/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    cache = {}
    lines = []
    for x in nums[1:1 + nums[0]]:
        line = cache.get(x)
        if line is None:
            fac = []
            factor(x, fac)
            fac.sort()
            line = " ".join(map(str, fac))
            cache[x] = line
        lines.append(line)
    stem = name.rsplit(".", 1)[0] if "." in name else name
    with open(odir + "/" + stem + ".out", "w") as fh:
        fh.write("\n".join(lines) + "\n")


main()
