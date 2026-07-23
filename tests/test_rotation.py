"""Mat3_rotation: axis-angle / Euler-ZYZ / vector-to-vector construction vs numpy.

Mirrors the C++ ``test_rotations`` (orthogonality + R a = b over many random pairs).  Looped
random-input checks are aggregated into one check per property (worst-case error over the loop)
to keep the report concise.
"""
import sys

import numpy as np
import spintoolkit_py as sptk

from _sptk_test_utils import Checker, mat3_to_np

TOL = 1e-9


def rodrigues(axis, theta):
    """numpy reference: rotation by theta about unit axis (right-handed)."""
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_axis_angle(chk):
    chk.section("Mat3_rotation(omega, theta) vs numpy Rodrigues (30 random cases)")
    rng = np.random.default_rng(11)
    e_rod = e_orth = e_det = e_round = 0.0
    all_rot = True
    for _ in range(30):
        axis = rng.standard_normal(3)
        theta = rng.uniform(-np.pi, np.pi)
        R = sptk.Mat3_rotation(omega=sptk.Vec3(*axis), theta=theta)
        Rn = mat3_to_np(R)
        e_rod = max(e_rod, np.max(np.abs(Rn - rodrigues(axis, theta))))
        e_orth = max(e_orth, np.max(np.abs(Rn @ Rn.T - np.eye(3))))
        e_det = max(e_det, abs(np.linalg.det(Rn) - 1.0))
        all_rot = all_rot and R.is_rotation_mat()
        om, th = R.toAxisAngle()
        e_round = max(e_round, np.max(np.abs(mat3_to_np(sptk.Mat3_rotation(omega=om, theta=th)) - Rn)))
    chk.close("R vs Rodrigues (max err)", e_rod, 0.0, atol=TOL)
    chk.close("R R^T = I (max err)", e_orth, 0.0, atol=TOL)
    chk.close("det R = 1 (max err)", e_det, 0.0, atol=TOL)
    chk.true("is_rotation_mat (all)", all_rot)
    chk.close("toAxisAngle roundtrip (max err)", e_round, 0.0, atol=TOL)


def test_euler_zyz(chk):
    chk.section("Mat3_rotation(alpha, beta, gamma) ZYZ vs Rz Ry Rz (20 random cases)")
    rng = np.random.default_rng(12)
    e_ref = e_round = 0.0
    for _ in range(20):
        alpha = rng.uniform(0, 2 * np.pi)
        beta = rng.uniform(0, np.pi)
        gamma = rng.uniform(0, 2 * np.pi)
        R = sptk.Mat3_rotation(alpha=alpha, beta=beta, gamma=gamma)
        Rn = mat3_to_np(R)
        e_ref = max(e_ref, np.max(np.abs(Rn - rot_z(alpha) @ rot_y(beta) @ rot_z(gamma))))
        a2, b2, g2 = R.toEulerZYZ()
        e_round = max(e_round, np.max(np.abs(mat3_to_np(sptk.Mat3_rotation(alpha=a2, beta=b2, gamma=g2)) - Rn)))
    chk.close("R(a,b,g) = Rz Ry Rz (max err)", e_ref, 0.0, atol=TOL)
    chk.close("toEulerZYZ roundtrip (max err)", e_round, 0.0, atol=TOL)


def test_vec_to_vec(chk):
    chk.section("Mat3_rotation(vi, vf): R vi_hat = vf_hat (100 random pairs) + edge cases")
    rng = np.random.default_rng(13)
    e_map = e_orth = 0.0
    for _ in range(100):
        vi = rng.standard_normal(3)
        vf = rng.standard_normal(3)
        Rn = mat3_to_np(sptk.Mat3_rotation(vi=sptk.Vec3(*vi), vf=sptk.Vec3(*vf)))
        e_map = max(e_map, np.max(np.abs(Rn @ (vi / np.linalg.norm(vi)) - vf / np.linalg.norm(vf))))
        e_orth = max(e_orth, np.max(np.abs(Rn @ Rn.T - np.eye(3))))
    chk.close("R rotates vi->vf (max err)", e_map, 0.0, atol=TOL)
    chk.close("orthogonal (max err)", e_orth, 0.0, atol=TOL)
    # edge cases
    v = np.array([0.3, -0.5, 0.8])
    Rid = mat3_to_np(sptk.Mat3_rotation(vi=sptk.Vec3(*v), vf=sptk.Vec3(*v)))
    chk.close("vi==vf -> identity", Rid, np.eye(3), atol=TOL)
    Ra = mat3_to_np(sptk.Mat3_rotation(vi=sptk.Vec3(*v), vf=sptk.Vec3(*(-v))))
    chk.close("vi==-vf rotates v->-v", Ra @ (v / np.linalg.norm(v)), -v / np.linalg.norm(v), atol=TOL)
    chk.close("vi==-vf det 1", np.linalg.det(Ra), 1.0, atol=TOL)


def main():
    chk = Checker("rotation")
    for fn in (test_axis_angle, test_euler_zyz, test_vec_to_vec):
        chk.run(fn)
    return chk.summary()


if __name__ == "__main__":
    sys.exit(main())
