"""linear_algebra module: SpinToolkit helpers vs numpy.

Checks the linear-algebra helpers against numpy on deterministic (seeded) inputs.
Sign/gauge-ambiguous quantities (eigenvectors, SVD vectors) are checked by reconstruction /
residual rather than element match.
"""
import sys

import numpy as np
import spintoolkit as sptk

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


def test_operators(chk):
    chk.section("operators: in-place augmented assignment keeps the object, type-changing ones rebind")
    v = sptk.Vec3(1.0, 2.0, 3.0)
    ref = v
    v += sptk.Vec3(1.0, 1.0, 1.0)
    chk.true("Vec3 += Vec3 modifies the object in place", ref is v and vec_to_np(ref).tolist() == [2.0, 3.0, 4.0])
    w = sptk.Vec3(1.0, 0.0, 0.0)
    ref = w
    w += sptk.cx_Vec3(1j, 0.0, 0.0)
    chk.true("Vec3 += cx_Vec3 rebinds to a new cx_Vec3, leaving the original unchanged",
             type(w) is sptk.cx_Vec3 and w is not ref and vec_to_np(ref).tolist() == [1.0, 0.0, 0.0]
             and [w[i] for i in range(3)] == [1 + 1j, 0j, 0j])
    M = sptk.Mat3(1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0)
    ref = M
    M *= sptk.Vec3(1.0, 1.0, 1.0)
    chk.true("Mat3 *= Vec3 rebinds to the product M v (a Vec3), leaving the matrix unchanged",
             type(M) is sptk.Vec3 and vec_to_np(M).tolist() == [3.0, 1.0, 2.0] and type(ref) is sptk.Mat3
             and [[ref[i, j] for j in range(3)] for i in range(3)] == [[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    x, y = sptk.Vec3(1.0, 2.0, 3.0), sptk.Vec3(2.0, 3.0, 4.0)
    z = x % y
    chk.true("% is the elementwise product: a new Vec3, operands unchanged",
             type(z) is sptk.Vec3 and z is not x and vec_to_np(z).tolist() == [2.0, 6.0, 12.0]
             and vec_to_np(x).tolist() == [1.0, 2.0, 3.0] and vec_to_np(y).tolist() == [2.0, 3.0, 4.0])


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
    """solve* with a matrix right-hand side (1.6.2 dispatched it to the vector overload)."""
    chk.section("solve* with a matrix right-hand side")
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
    chk.true("eig_sym(Herm) returns real floats", all(type(v) is float for v in valh))
    valh = np.array(valh)
    chk.close("eig_sym(Herm) eigenvalues", valh, np.linalg.eigvalsh(Hm), atol=TOL)
    Vh = to_np(vech)
    chk.close("eig_sym(Herm) reconstruction", Vh @ np.diag(valh) @ Vh.conj().T, Hm, atol=TOL)
    chk.close("eig_sym(Herm) V unitary", Vh.conj().T @ Vh, np.eye(5), atol=TOL)

    # eig_gen on a nonsymmetric matrix with distinct real eigenvalues: values and A V = V diag
    Qm = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    G = Qm @ np.diag([1.0, 2.0, 3.0, 4.0]) @ np.linalg.inv(Qm)
    gval, gvec = sptk.eig_gen(to_MatrixD(G))
    gval = np.array(gval)
    chk.close("eig_gen eigenvalues (sorted)", np.sort(gval.real), [1.0, 2.0, 3.0, 4.0], atol=1e-9)
    Vg = to_np(gvec).astype(complex)
    chk.true("eig_gen eigenvector columns are nonzero", np.all(np.linalg.norm(Vg, axis=0) > 1e-6))
    chk.close("eig_gen residual A V = V diag(lambda)", G @ Vg, Vg @ np.diag(gval), atol=1e-9)
    # complex eigenvalues of a real matrix are kept: a 90-degree rotation has +i and -i. The real overload returns a
    # real V, which cannot hold their eigenvectors (1.7.0 packs them as Re and Im columns, against the stub's
    # A V = V diag(e)), so only the values are checked here. The complex overload must meet A v = lambda v on a
    # nonnormal matrix (left and right eigenvectors differ) with eigenvalues 1.5i and -0.5i (the imaginary part counts)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    rval, _ = sptk.eig_gen(to_MatrixD(rot))
    rv = np.array(rval)
    chk.close("eig_gen keeps complex eigenvalues (+i, -i)", rv[np.argsort(rv.imag)], [-1j, 1j], atol=1e-12)
    Az = np.array([[0.5j, -2.0], [0.5, 0.5j]])
    zval, zvec = sptk.eig_gen(to_MatrixZ(Az))
    zv, Vz = np.array(zval), to_np(zvec)
    chk.close("eig_gen(MatrixZ) eigenvalues -0.5i, 1.5i", zv[np.argsort(zv.imag)], [-0.5j, 1.5j], atol=1e-12)
    chk.true("eig_gen(MatrixZ) eigenvector columns are nonzero", np.all(np.linalg.norm(Vz, axis=0) > 1e-6))
    chk.close("eig_gen(MatrixZ) residual A V = V diag(lambda)", Az @ Vz, Vz @ np.diag(zv), atol=1e-12)


def test_chol_svd_kron(chk):
    chk.section("chol / svd / kron / round2int")
    rng = make_rng(4)
    A = rng.standard_normal((5, 5))
    P = A @ A.T + 5 * np.eye(5)  # SPD
    # only the referenced half of A is read (stub): garbage in the other half must not matter
    junk = np.full((5, 5), 7.0)
    RU = to_np(sptk.chol(to_MatrixD(np.triu(P) + np.tril(junk, -1)), 'U'))
    chk.close("chol 'U' (lower half junk): R^T R = A", RU.T @ RU, P, atol=TOL)
    chk.true("chol 'U' upper triangular, positive diagonal",
             np.allclose(np.tril(RU, -1), 0, atol=TOL) and np.all(np.diag(RU) > 0))
    RL = to_np(sptk.chol(to_MatrixD(np.tril(P) + np.triu(junk, 1)), 'L'))
    chk.close("chol 'L' (upper half junk): R R^T = A", RL @ RL.T, P, atol=TOL)
    chk.true("chol 'L' lower triangular, positive diagonal",
             np.allclose(np.triu(RL, 1), 0, atol=TOL) and np.all(np.diag(RL) > 0))
    # complex Hermitian positive-definite
    Az = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Pz = Az @ Az.conj().T + 5 * np.eye(4)
    RUz = to_np(sptk.chol(to_MatrixZ(np.triu(Pz) + np.tril(np.full((4, 4), 7.0 - 3.0j), -1)), 'U'))
    chk.close("chol cx 'U' (lower half junk): R^dag R = A", RUz.conj().T @ RUz, Pz, atol=TOL)
    chk.true("chol cx 'U' upper triangular, real positive diagonal",
             np.allclose(np.tril(RUz, -1), 0, atol=TOL) and np.all(np.diag(RUz).real > 0)
             and np.allclose(np.diag(RUz).imag, 0, atol=TOL))

    # svd real (A = U S V^T)
    M = rng.standard_normal((3, 5))
    U, s, V = sptk.svd(to_MatrixD(M))
    Un, Vn, sv = to_np(U), to_np(V), np.array(s)
    Sig = np.zeros((3, 5))
    Sig[:3, :3] = np.diag(sv[:3])
    chk.close("svd real reconstruction U S V^T", Un @ Sig @ Vn.T, M, atol=TOL)
    chk.close("svd real: min(m, n) singular values, descending", sv, np.linalg.svd(M, compute_uv=False), atol=TOL)
    chk.close("svd U orthogonal", Un.T @ Un, np.eye(3), atol=TOL)
    chk.close("svd V orthogonal", Vn.T @ Vn, np.eye(5), atol=TOL)
    # svd complex (A = U S V^dag)
    Mz = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Uz, sz, Vz = sptk.svd(to_MatrixZ(Mz))
    chk.close("svd cx reconstruction U S V^dag",
              to_np(Uz) @ np.diag(np.array(sz)) @ to_np(Vz).conj().T, Mz, atol=TOL)
    chk.close("svd cx singular values (desc)", np.array(sz), np.linalg.svd(Mz, compute_uv=False), atol=TOL)
    chk.close("svd U unitary", to_np(Uz).conj().T @ to_np(Uz), np.eye(3), atol=TOL)
    chk.close("svd V unitary", to_np(Vz).conj().T @ to_np(Vz), np.eye(3), atol=TOL)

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
    for fn in (test_vec_mat_fixed, test_operators, test_solve, test_solve_matrix_rhs, test_eig, test_chol_svd_kron):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
