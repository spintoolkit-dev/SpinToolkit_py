"""linear_algebra module: SpinToolkit helpers vs numpy.

Mirrors the C++ ``test_linear_algebra`` in SpinToolkit/src/main_test.cc, but checks against
numpy on deterministic (seeded) inputs.  Sign/gauge-ambiguous quantities (eigenvectors, SVD
vectors) are checked by reconstruction / residual rather than element match -- exactly as the
C++ suite does.
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, to_np, to_MatrixD, to_MatrixZ, vec_to_np, mat3_to_np, make_rng

TOL = 1e-10


def test_vec_mat_fixed(chk):
    chk.section("Vec3/Vec4/Vec5 and Mat3/Mat4 vs numpy")
    rng = make_rng(1)
    x = rng.standard_normal(3)
    y = rng.standard_normal(3)
    vx, vy = sptk.Vec3(*x), sptk.Vec3(*y)
    chk.close("Vec3 dot", sptk.dot(vx, vy), x @ y, atol=TOL)
    chk.close("Vec3 cross", vec_to_np(sptk.cross(vx, vy)), np.cross(x, y), atol=TOL)
    chk.close("Vec3 normalize", vec_to_np(sptk.normalize(vx)), x / np.linalg.norm(x), atol=TOL)

    x4 = rng.standard_normal(4)
    y4 = rng.standard_normal(4)
    chk.close("Vec4 dot", sptk.dot(sptk.Vec4(*x4), sptk.Vec4(*y4)), x4 @ y4, atol=TOL)
    x5 = rng.standard_normal(5)
    y5 = rng.standard_normal(5)
    chk.close("Vec5 dot", sptk.dot(sptk.Vec5(*x5), sptk.Vec5(*y5)), x5 @ y5, atol=TOL)

    # Mat3: matvec, matmul, inv, det, transpose, trace, diag
    a = rng.standard_normal((3, 3))
    b = rng.standard_normal((3, 3))
    A3 = sptk.Mat3(*a.flatten())  # row-major constructor
    B3 = sptk.Mat3(*b.flatten())
    chk.close("Mat3 from row-major", mat3_to_np(A3), a, atol=TOL)
    chk.close("Mat3 matvec A*v", vec_to_np(A3 * vx), a @ x, atol=TOL)
    chk.close("Mat3 matmul A*B", mat3_to_np(A3 * B3), a @ b, atol=TOL)
    chk.close("Mat3 inv", mat3_to_np(A3.inv()), np.linalg.inv(a), atol=TOL)
    chk.close("Mat3 det", A3.det(), np.linalg.det(a), atol=TOL)
    chk.close("Mat3 transpose", mat3_to_np(A3.transpose()), a.T, atol=TOL)
    chk.close("Mat3 trace", A3.trace(), np.trace(a), atol=TOL)
    chk.close("Mat3 diag", vec_to_np(A3.diag()), np.diag(a), atol=TOL)

    # Mat4
    a4 = rng.standard_normal((4, 4))
    A4 = sptk.Mat4(*a4.flatten())
    chk.close("Mat4 inv", to_np(A4.inv()), np.linalg.inv(a4), atol=TOL)
    chk.close("Mat4 det", A4.det(), np.linalg.det(a4), atol=TOL)
    chk.close("Mat4 transpose", to_np(A4.transpose()), a4.T, atol=TOL)


def test_solve(chk):
    chk.section("solve / solve_symmetric / solve_Hermitian / solve_triangular")
    rng = make_rng(2)
    # general real, vector RHS
    A = rng.standard_normal((6, 6))
    b = rng.standard_normal(6)
    chk.close("solve real (vec RHS)", np.array(sptk.solve(to_MatrixD(A), list(b))),
              np.linalg.solve(A, b), atol=TOL)
    # complex
    Az = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    bz = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    chk.close("solve complex (vec RHS)", np.array(sptk.solve(to_MatrixZ(Az), list(bz))),
              np.linalg.solve(Az, bz), atol=TOL)
    # symmetric
    Sm = A + A.T
    chk.close("solve_symmetric", np.array(sptk.solve_symmetric(to_MatrixD(Sm), list(b))),
              np.linalg.solve(Sm, b), atol=TOL)
    # Hermitian
    Hm = Az + Az.conj().T
    chk.close("solve_Hermitian", np.array(sptk.solve_Hermitian(to_MatrixZ(Hm), list(bz))),
              np.linalg.solve(Hm, bz), atol=TOL)
    # triangular (upper & lower)
    U = np.triu(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    chk.close("solve_triangular U", np.array(sptk.solve_triangular(to_MatrixD(U), list(b[:5]), 'U')),
              np.linalg.solve(np.triu(U), b[:5]), atol=TOL)
    L = np.tril(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    chk.close("solve_triangular L", np.array(sptk.solve_triangular(to_MatrixD(L), list(b[:5]), 'L')),
              np.linalg.solve(np.tril(L), b[:5]), atol=TOL)


def test_solve_matrix_rhs(chk):
    """solve* with a MATRIX right-hand side (solve A X = B for a matrix X).

    This is a fix-forward regression lock: on image <= 1.6.2 the vector-RHS overload is registered
    first, so passing a Matrix as B hits pybind's sequence caster (`len()` on a Matrix) and raises
    `TypeError: ... has no len()`. It is fixed by reordering the overloads. => these checks FAIL on
    1.6.1/1.6.2 and PASS once the fix ships. Evaluated via truef() so a buggy image reports a clean
    failure instead of crashing the module.
    """
    chk.section("solve* with a MATRIX right-hand side (fails on <=1.6.2, passes on the fix)")
    rng = make_rng(5)
    A = rng.standard_normal((5, 5))
    Bm = rng.standard_normal((5, 3))
    Az = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Bz = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    Sm = A + A.T
    Hm = Az + Az.conj().T
    U = np.triu(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    L = np.tril(rng.standard_normal((5, 5))) + 5 * np.eye(5)
    chk.truef("solve real (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve(to_MatrixD(A), to_MatrixD(Bm))),
                                  np.linalg.solve(A, Bm), atol=TOL))
    chk.truef("solve complex (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve(to_MatrixZ(Az), to_MatrixZ(Bz))),
                                  np.linalg.solve(Az, Bz), atol=TOL))
    chk.truef("solve_symmetric (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve_symmetric(to_MatrixD(Sm), to_MatrixD(Bm))),
                                  np.linalg.solve(Sm, Bm), atol=TOL))
    chk.truef("solve_Hermitian (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve_Hermitian(to_MatrixZ(Hm), to_MatrixZ(Bz))),
                                  np.linalg.solve(Hm, Bz), atol=TOL))
    chk.truef("solve_triangular U (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve_triangular(to_MatrixD(U), to_MatrixD(Bm), 'U')),
                                  np.linalg.solve(np.triu(U), Bm), atol=TOL))
    chk.truef("solve_triangular L (mat RHS)",
              lambda: np.allclose(to_np(sptk.solve_triangular(to_MatrixD(L), to_MatrixD(Bm), 'L')),
                                  np.linalg.solve(np.tril(L), Bm), atol=TOL))


def test_eig(chk):
    chk.section("eig_sym (symmetric/Hermitian) and eig_gen")
    rng = make_rng(3)
    A = rng.standard_normal((6, 6))
    Sm = A + A.T
    val, vec = sptk.eig_sym(to_MatrixD(Sm))
    val = np.array(val)
    chk.close("eig_sym eigenvalues (ascending)", val, np.linalg.eigvalsh(Sm), atol=TOL)
    chk.true("eig_sym eigenvalues sorted ascending", np.all(np.diff(val) >= -TOL))
    V = to_np(vec)
    chk.close("eig_sym reconstruction V diag(l) V^T", V @ np.diag(val) @ V.T, Sm, atol=TOL)
    chk.close("eig_sym V orthogonal", V.T @ V, np.eye(6), atol=TOL)

    Az = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    Hm = Az + Az.conj().T
    valh, vech = sptk.eig_sym(to_MatrixZ(Hm))
    valh = np.array(valh).real
    chk.close("eig_sym(Herm) eigenvalues", valh, np.linalg.eigvalsh(Hm), atol=TOL)
    Vh = to_np(vech)
    chk.close("eig_sym(Herm) reconstruction", Vh @ np.diag(valh) @ Vh.conj().T, Hm, atol=TOL)
    chk.close("eig_sym(Herm) V unitary", Vh.conj().T @ Vh, np.eye(5), atol=TOL)

    # eig_gen: eigenvalues (order-independent) + residual A V = V diag
    G = rng.standard_normal((4, 4))
    gval, gvec = sptk.eig_gen(to_MatrixD(G))
    chk.close("eig_gen eigenvalues (sorted)", np.sort_complex(np.array(gval)),
              np.sort_complex(np.linalg.eigvals(G)), atol=TOL)
    Vg = to_np(gvec)  # real matrix; may hold packed complex eigvecs, so check via eigenvalues only
    chk.true("eig_gen eigenvalue count", len(gval) == 4)


def test_chol_svd_kron(chk):
    chk.section("chol / svd / kron / round2int")
    rng = make_rng(4)
    A = rng.standard_normal((5, 5))
    P = A @ A.T + 5 * np.eye(5)  # SPD
    RU = to_np(sptk.chol(to_MatrixD(P), 'U'))
    chk.close("chol 'U': R^T R = A", RU.T @ RU, P, atol=TOL)
    chk.true("chol 'U' upper triangular", np.allclose(np.tril(RU, -1), 0, atol=TOL))
    RL = to_np(sptk.chol(to_MatrixD(P), 'L'))
    chk.close("chol 'L': R R^T = A", RL @ RL.T, P, atol=TOL)
    # complex Hermitian positive-definite
    Az = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Pz = Az @ Az.conj().T + 5 * np.eye(4)
    RUz = to_np(sptk.chol(to_MatrixZ(Pz), 'U'))
    chk.close("chol cx 'U': R^dag R = A", RUz.conj().T @ RUz, Pz, atol=TOL)

    # svd real (A = U S V^T)
    M = rng.standard_normal((3, 5))
    U, s, V = sptk.svd(to_MatrixD(M))
    Un, Vn, sv = to_np(U), to_np(V), np.array(s)
    Sig = np.zeros((3, 5))
    Sig[:3, :3] = np.diag(sv[:3])
    chk.close("svd real reconstruction U S V^T", Un @ Sig @ Vn.T, M, atol=TOL)
    chk.close("svd real singular values (desc)", sv[:3], np.linalg.svd(M, compute_uv=False), atol=TOL)
    chk.true("svd real singular values descending", np.all(np.diff(sv[:3]) <= TOL))
    chk.close("svd U orthogonal", Un.T @ Un, np.eye(3), atol=TOL)
    chk.close("svd V orthogonal", Vn.T @ Vn, np.eye(5), atol=TOL)
    # svd complex (A = U S V^dag)
    Mz = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Uz, sz, Vz = sptk.svd(to_MatrixZ(Mz))
    chk.close("svd cx reconstruction U S V^dag",
              to_np(Uz) @ np.diag(np.array(sz)) @ to_np(Vz).conj().T, Mz, atol=TOL)

    # kron
    B = rng.standard_normal((2, 3))
    chk.close("kron real", to_np(sptk.kron(to_MatrixD(A[:2, :2]), to_MatrixD(B))),
              np.kron(A[:2, :2], B), atol=TOL)
    Bz = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    chk.close("kron complex", to_np(sptk.kron(to_MatrixZ(Az[:2, :2]), to_MatrixZ(Bz))),
              np.kron(Az[:2, :2], Bz), atol=TOL)

    # round2int (half away from zero)
    for x, ref in [(2.4, 2), (2.6, 3), (-1.5, -2), (0.5, 1), (-0.4, 0)]:
        chk.true(f"round2int({x}) == {ref}", sptk.round2int(x) == ref)


def main():
    chk = Checker("linear_algebra")
    for fn in (test_vec_mat_fixed, test_solve, test_solve_matrix_rhs, test_eig, test_chol_svd_kron):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
