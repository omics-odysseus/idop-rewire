"""Two-ended screening and rational KKT certificates for the fitted quadratic program."""
from fractions import Fraction

import numpy as np
from ._optim import solve


def _lift(x, minimum=0):
    """Common binary denominator for the given float64 entries."""
    nonzero = x[x != 0]
    shift = max(minimum, 53-int(np.frexp(nonzero)[1].min())) if nonzero.size else minimum
    return np.frompyfunc(int, 1, 1)(np.ldexp(x, shift)), shift


def _gram(U, minimum):
    """Exact integer Gram matrix by power-of-two digit blocks."""
    n, p = U.shape
    exp = np.frexp(U)[1]
    nz = U != 0
    shift = max(minimum, 53-int(exp[nz].min())) if nz.any() else minimum
    # n products of signed digits sum to less than 2**53 in every BLAS dot product.
    bits = (53-(n-1).bit_length())//2
    top = shift + int(exp.max())
    if top > 1023:
        def to_int(x):
            num, den = float(x).as_integer_ratio()
            return num << (shift - (den.bit_length()-1))
        exact = np.frompyfunc(to_int, 1, 1)(U)
        return exact.T @ exact, shift
    count = max(1, (top+bits-1)//bits)
    base = 1 << bits
    data = np.ldexp(U, shift)
    digits = np.empty((n, count*p))
    for k in range(count-1, 0, -1):
        high = np.trunc(data/base)
        digits[:, k*p:(k+1)*p] = data - high*base
        data = high
    digits[:, :p] = data
    tiles = (digits.T @ digits).reshape(count, p, count, p).astype(np.int64).astype(object)
    gram = tiles[0, :, 0, :].copy()
    for k in range(1, 2*count-1):
        gram <<= bits
        for j in range(max(0, k-count+1), k//2+1):
            block = tiles[j, :, k-j, :]
            gram += block
            if j != k-j:
                gram += block.T
    return gram, shift


def _quadratic(model):
    penalty = Fraction(float(model.ridge))
    gram, shift = _gram(np.column_stack((model.X, model.y)), penalty.denominator.bit_length()//2)
    regularizer = penalty.numerator*((1 << (2*shift)) // penalty.denominator)
    for j in range(1, len(gram)-1):
        gram[j, j] += regularizer
    return gram[:-1, :-1], gram[:-1, -1], 2*shift


def _solve_face(H, c, B, h, active):
    """Fraction-free symmetric-block solve; validate the integer equations before use."""
    n = len(H)
    m = n+len(active)
    A = np.zeros((m, m+1), object)
    A[:n, :n], A[:n, -1] = H, c
    V = B[active]
    A[:n, n:m], A[n:, :n], A[n:, m] = -V.T, V, h[active]
    # H is positive definite. Independent active rows give nonzero leading pivots.
    last = 1
    for j in range(m-1):
        pivot = A[j, j]
        if not pivot:
            return None
        rest = A[j+1:, j+1:]
        rest *= pivot
        rest -= A[j+1:, j, None]*A[j, j+1:]
        if last != 1:
            rest //= last
        last = pivot
    den = A[-1, -2]
    if not den:
        return None
    sol = np.empty(m, object)
    for i in range(m-1, -1, -1):
        residual = A[i, m]*den
        if i+1 < m:
            residual -= A[i, i+1:m] @ sol[i+1:]
        sol[i] = residual//A[i, i]
    if den < 0:
        sol, den = -sol, -den
    x, dual = sol[:n], sol[n:]
    if not (np.array_equal(H @ x-c*den, V.T @ dual) and np.array_equal(V @ x, h[active]*den)):
        raise ArithmeticError('Invalid rational solve.')
    return x, dual, den


def _verify(quadratic, B, lower, knots, trial, idx, bound, size):
    H, c, shift = quadratic
    active = knots[trial.multipliers > 0].tolist()
    slack = np.r_[trial.x[idx]+bound, -trial.x[idx]+bound]
    tol = np.sqrt(np.finfo(float).eps)*np.maximum(1., np.tile(bound, 2))
    active.extend((size+np.flatnonzero(slack <= tol)).tolist())

    best, seen = None, set()
    for _ in range(3*len(H)):
        key = tuple(sorted(active))
        if key in seen:
            break
        seen.add(key)
        result = _solve_face(H, c, B, lower, active)
        if result is None:
            break
        x, dual, den = result
        if (dual < 0).any():
            active.pop(dual.argmin())
            continue
        # With nonnegative duals the face solution gives a lower bound, even if infeasible.
        value = Fraction(int(lower[active] @ dual - c @ x), 2*den*(1 << shift))
        slack = B @ x - lower*den
        if slack.min() >= 0:
            if not np.all(slack[active] == 0):
                raise ArithmeticError('KKT certificate failed.')
            return value, x
        if best is None or value > best[0]:
            best = (value, None)
        active.append(int(slack.argmin()))
    return best


def check(model, raw, sources, group, target, mode):
    left, right = (0, 0) if model is None else np.count_nonzero(model.knot_rates[[0, -1], 1:], axis=1)
    info = dict(group=group, target=target, n=len(sources), left=int(left), right=int(right),
                stage='skip', trigger='', recheck=False, zeros=[], gap=None, other=None)
    if not len(sources) or (mode=='quick' and left != 1 and right != 1):
        return info
    if not model.direction or model.cap == 0 or np.any(model.final[2:] <= 0):
        info['stage'] = 'unresolved'
        return info

    # Keep the first strict knot solve, even when fitting later retried the full grid.
    if mode == 'quick':
        sign = int(np.sign(raw[:, -1].sum()))
        info['trigger'] = 'ambiguous'
        if sign in model.trials:
            ids, trial = model.trials[sign]
            if trial.success:
                active = ids[trial.multipliers > 0]
                fired = []
                if left == 1 and 4 in active:
                    fired.append('start')
                if right == 1 and 3 + len(model.plot) in active:
                    fired.append('end')
                if not fired:
                    info.update(stage='inactive', trigger='')
                    return info
                info['trigger'] = '+'.join(fired)

    info.update(recheck=True, stage='unresolved')
    matrix, h, ids = model.constraints(False)
    knots = np.flatnonzero(np.isin(ids, np.r_[np.arange(4), 4+model.plot]))
    quadratic = _quadratic(model)
    idx = np.flatnonzero(np.isfinite(model.limit))
    bound = model.limit[idx]
    box = np.eye(len(model.limit))[idx]
    U, _ = _lift(np.column_stack((np.vstack((matrix, box, -box)), np.r_[h, -bound, -bound])))
    B, lower = U[:, :-1], U[:, -1]
    cross = slice(ids.searchsorted(4), len(matrix))
    answers = []
    for sign in (1, -1):
        if sign < 0:
            B[cross] *= -1
        if sign in model.trials:
            _, trial = model.trials[sign]
        else:
            G = matrix[knots]
            G[ids[knots] >= 4] *= sign
            trial = solve(model, G, h[knots])
        item = _verify(quadratic, B, lower, knots, trial, idx, bound, len(matrix))
        if item is None:
            return info
        answers.append(item)
    win, other = sorted(answers, key=lambda z: z[0])
    if win[1] is not None and win[0] < other[0]:
        zeros = sources[win[1][2:] == 0]
        info.update(zeros=zeros.tolist(), stage='certified', gap=float(other[0]-win[0]),
                    other='optimal' if other[1] is not None else 'bound')
    return info
