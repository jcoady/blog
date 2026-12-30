from fractions import Fraction
from itertools import combinations


def B(a, b):
    return a[0] * b[0] + a[1] * b[1] - a[2] * b[2]


def Q(a):
    return B(a, a)


def cross(a, b):
    return (
        a[1] * b[2] - b[1] * a[2],
        a[2] * b[0] - b[2] * a[0],
        b[0] * a[1] - a[0] * b[1],
    )


def q_uhg(a, b):
    return Fraction(1) - Fraction(B(a, b) ** 2, Q(a) * Q(b))


def p_inv(a, b):
    return Fraction(B(a, b) ** 2, Q(a) * Q(b))


def P_cycle(pts):
    num, den, n = 1, 1, len(pts)
    for k in range(n):
        num *= B(pts[k], pts[(k + 1) % n])
        den *= Q(pts[k])
    return Fraction(num, den)


def cycle_quadrea(pts):
    n = len(pts)
    perim = sum(p_inv(pts[i], pts[(i + 1) % n]) for i in range(n))
    non_adj = sum(
        p_inv(pts[i], pts[j])
        for i in range(n)
        for j in range(i + 1, n)
        if (j - i) not in (1, n - 1)
    )
    res = Fraction(n - 2) - perim - 2 * non_adj
    for k in range(3, n + 1):
        sign = 2 * ((-1) ** (k - 1))
        for idxs in combinations(range(n), k):
            res += sign * P_cycle([pts[idx] for idx in idxs])
    return res


def trace_quadrea(pts):
    n = len(pts)
    W = [[Fraction(B(pts[i], pts[j]), Q(pts[i])) for j in range(n)] for i in range(n)]
    X = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for c in range(n):
        X[c][c] = Fraction(1)
        for r in range(c - 1, -1, -1):
            X[r][c] = -sum(W[r][k] * X[k][c] for k in range(r + 1, c + 1))
    tr = sum(X[r][c] * W[c][r] for r in range(n) for c in range(r + 1, n))
    perim = sum(p_inv(pts[i], pts[(i + 1) % n]) for i in range(n))
    return Fraction(n - 2) + perim + 2 * tr


if __name__ == "__main__":
    # Primitive integer homogeneous coordinates for ST_1, SQ_1, SP_1
    a1 = (-3, 3, 5)
    a2 = (4, 0, 5)
    a3 = (2, -4, 5)
    a4 = (-2, -2, 5)
    a5 = (1, -17, 65)  # L_1(a1, a3) meet L_2(a2, a4)

    st1 = [a1, a2, a3]
    sq1 = [a1, a2, a3, a4]
    sp1 = [a1, a2, a3, a4, a5]

    A_st1 = cycle_quadrea(st1)
    B_sq1 = cycle_quadrea(sq1)
    C_sp1 = cycle_quadrea(sp1)

    print("A(ST_1) =", A_st1, "| trace match:", A_st1 == trace_quadrea(st1))
    print("B(SQ_1) =", B_sq1, "| trace match:", B_sq1 == trace_quadrea(sq1))
    print("C(SP_1) =", C_sp1, "| trace match:", C_sp1 == trace_quadrea(sp1))

    # Degeneration ladder checks: SP_1 -> SQ_1 -> ST_1
    assert A_st1 == Fraction(5780, 63)
    assert B_sq1 == Fraction(17512, 315)
    assert cycle_quadrea([a1, a2, a3, a4, a4]) == B_sq1  # a5 = a4 -> SQ_1
    assert cycle_quadrea([a1, a2, a3, a4, a1]) == B_sq1  # a5 = a1 -> SQ_1
    assert cycle_quadrea([a1, a2, a3, a1]) == A_st1      # a4 = a1 -> ST_1
    assert cycle_quadrea([a1, a2, a3, a3]) == A_st1      # a4 = a3 -> ST_1

    # Non-adjacent fold check: B_cyc(a1, a2, a3, a2) = -2 * kappa_2
    kappa2 = q_uhg(a1, a2) * q_uhg(a2, a3) * p_inv(cross(a1, a2), cross(a2, a3))
    assert cycle_quadrea([a1, a2, a3, a2]) == -2 * kappa2

    # Paper benchmarks (Example 5.4(1) and Remark 4.2)
    gen5 = [(2, 1, 0), (1, 2, 0), (0, 2, 1), (1, 0, 2), (1, 2, 1)]
    assert cycle_quadrea(gen5) == trace_quadrea(gen5) == Fraction(1249, 900)
    right_cex = [(1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 1, 0), (0, 1, 2)]
    assert cycle_quadrea(right_cex) == trace_quadrea(right_cex) == Fraction(-2, 3)

    print("All Q-arithmetic and degeneration ladder checks passed.")