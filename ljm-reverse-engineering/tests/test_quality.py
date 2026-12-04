"""フィッティング品質判定エンジンのテスト（v0.2.1 指示書 TEST-01〜11, 16, 20 の合成データ部分）.

判定エンジン単体（与えた候補を評価）と、実際のフィッティング処理を含む統合テストの両方を行う。
"""
import os

import numpy as np
import pytest

from conftest import angle_deg
from ljm_re.core import synthetic as S
from ljm_re.core.fitting import fit_circle_3d, fit_cylinder, fit_plane, fit_sphere
from ljm_re.core.geometry import euler_xyz_to_matrix, rot_z
from ljm_re.core.quality import (STATUS_OK, STATUS_REJECT, STATUS_REVIEW, QualityReport, QualityThresholds,
                                 evaluate_circle, evaluate_cylinder, evaluate_plane, evaluate_sphere,
                                 failed_report)


def fit_eval(P, N=None, thr=None):
    """統合: 実際の円筒フィット → 品質判定."""
    f = fit_cylinder(P, N)
    r = evaluate_cylinder(P, f.axis_point, f.axis_dir, f.radius, thr, f.stats.threshold)
    return f, r


def codes(r):
    return {i.code for i in r.issues}


def ribbed_tube(d=90.0, length=80.0, n=12000, noise=0.05, rib_ratio=0.25, seed=0):
    """吸気ダクトを模したデータ: 円筒 + リブ（外側に張り出した輪）+ 段差."""
    rng = np.random.default_rng(seed)
    P, N = S.partial_cylinder_points(d, length, 360, n, noise, seed=seed)
    k = int(n * rib_ratio)
    t = rng.uniform(0, 2 * np.pi, k)
    z = rng.choice(np.linspace(-length / 2 + 5, length / 2 - 5, 6), k) + rng.uniform(-1, 1, k)
    r = d / 2 + rng.choice([2.0, 3.5], k)          # リブ・段差（異なる半径）
    rib = np.column_stack([r * np.cos(t), r * np.sin(t), z])
    rn = np.column_stack([np.cos(t), np.sin(t), np.zeros(k)])
    # リブの側面（軸方向を向いた面）
    k2 = k // 2
    t2 = rng.uniform(0, 2 * np.pi, k2)
    rr = rng.uniform(d / 2, d / 2 + 3, k2)
    z2 = rng.choice(np.linspace(-length / 2 + 4, length / 2 - 6, 6), k2)
    side = np.column_stack([rr * np.cos(t2), rr * np.sin(t2), z2])
    sn = np.tile([0, 0, 1.0], (k2, 1))
    return np.vstack([P, rib, side]), np.vstack([N, rn, sn])


# ---------------------------------------------------------------- TEST-01
def test_01_normal_cylinder_ok():
    P, N = S.partial_cylinder_points(50, 80, 360, 8000, 0.05, seed=2)
    f, r = fit_eval(P, N)
    assert abs(f.diameter - 50) < 0.01
    assert r.status == STATUS_OK, r.text()
    m = r.metrics
    assert m["coverage_deg"] > 355 and m["effective_samples"] > 300
    assert 0 < m["sigma_d"] < 0.1


# ---------------------------------------------------------------- TEST-02
def test_02_partial_60deg_kept_and_not_rejected():
    P, N = S.partial_cylinder_points(50, 60, 60, 6000, 0.05, axis=(0.2, 0.1, 1), seed=3)
    f, r = fit_eval(P, N)
    # 既存の直径精度（v0.2.0 の評価: 誤差 0.026mm 程度）を維持
    assert abs(f.diameter - 50) < 0.05
    assert r.status == STATUS_OK, r.text()  # 60° は「通常評価」の範囲
    assert abs(r.metrics["coverage_deg"] - 60) < 2


# ---------------------------------------------------------------- TEST-03
def test_03_insufficient_coverage_not_ok():
    P, N = S.partial_cylinder_points(50, 60, 15, 3000, 0.05, seed=4)
    try:
        f, r = fit_eval(P, N)
    except ValueError:
        return  # フィット自体が不成立 → GUI では「不適切」として扱われる
    assert r.status in (STATUS_REVIEW, STATUS_REJECT)
    assert "COVERAGE_LOW" in codes(r)


# ---------------------------------------------------------------- TEST-04
def test_04_plane_misrecognized_as_cylinder():
    p = S.plane_points(4000, 80, 0.05, seed=5)
    n = np.tile([0, 0, 1.0], (len(p), 1))
    try:
        f, r = fit_eval(p, n)
        assert r.status != STATUS_OK, r.text()
    except ValueError:
        pass  # 円筒を推定できない → 不適切
    # 過大で不安定な円筒候補を直接与えた場合（ノイズあり / なし）
    for pts in (p, S.plane_points(4000, 80, 0.0, seed=5)):
        r = evaluate_cylinder(pts, [0, 0, -5000.0], [1.0, 0, 0], 5000.0)
        assert r.status == STATUS_REJECT, r.text()
        assert "PLANE_LIKE" in codes(r)


# ---------------------------------------------------------------- TEST-05
def test_05_ribs_and_steps():
    P, N = ribbed_tube(rib_ratio=0.25)
    f, r = fit_eval(P, N)
    assert abs(f.diameter - 90) < 0.05            # 十分な円筒面がある → 正しい直径
    assert r.status != STATUS_REJECT
    # リブが大半を占める場合は無条件に正常とはしない
    P2, N2 = ribbed_tube(rib_ratio=2.0, n=4000, seed=1)
    f2, r2 = fit_eval(P2, N2)
    assert r2.status in (STATUS_REVIEW, STATUS_REJECT) or abs(f2.diameter - 90) < 0.05


# ---------------------------------------------------------------- TEST-06
@pytest.mark.parametrize("bad_d", [300.0, 327.6, 455.1, 500.0])
def test_06_oversized_wrong_candidate(bad_d):
    P, N = S.partial_cylinder_points(90, 40, 120, 5000, 0.05, seed=6)
    R = bad_d / 2
    # 選択点の一部を通る誤った大径円筒（軸は z 方向、選択点の外側に中心）
    r = evaluate_cylinder(P, [0, 45 - R, 0], [0, 0, 1.0], R)
    assert r.status == STATUS_REJECT, r.text()
    # 統合: 同じデータの正しいフィットは正常
    f, r_ok = fit_eval(P, N)
    assert abs(f.diameter - 90) < 0.02 and r_ok.status == STATUS_OK


# ---------------------------------------------------------------- TEST-07
def test_07_real_large_cylinder_accepted():
    P, N = S.partial_cylinder_points(500, 100, 90, 8000, 0.05, seed=7)
    f, r = fit_eval(P, N)
    assert abs(f.diameter - 500) < 0.1
    assert r.status == STATUS_OK, r.text()


# ---------------------------------------------------------------- TEST-08
def test_08_thin_ring_diameter_and_axis_separate():
    P, N = S.partial_cylinder_points(50, 2, 360, 3000, 0.03, seed=8)
    f, r = fit_eval(P, N)
    assert abs(f.diameter - 50) < 0.02
    assert r.scope_status("diameter") == STATUS_OK
    assert r.scope_status("axis") != STATUS_OK
    assert "AXIAL_SHORT" in codes(r)
    assert r.status == STATUS_REVIEW


# ---------------------------------------------------------------- TEST-09
def test_09_abnormal_numbers_rejected_without_exception():
    P, N = S.partial_cylinder_points(50, 40, 180, 500, 0.0)
    bad = P.copy()
    bad[3] = np.nan
    cases = [
        (bad, [0, 0, 0], [0, 0, 1], 25.0),
        (P, [0, 0, 0], [0, 0, 1], float("nan")),
        (P, [0, 0, 0], [0, 0, 1], float("inf")),
        (P, [0, 0, 0], [0, 0, 1], 0.0),
        (P, [0, 0, 0], [0, 0, 1], -25.0),
        (P, [0, 0, 0], [0, 0, 0], 25.0),
        (P, [np.inf, 0, 0], [0, 0, 1], 25.0),
        (np.zeros((50, 3)), [0, 0, 0], [0, 0, 1], 25.0),                         # 一点に退化
        (np.column_stack([np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)]), [0, 0, 0], [0, 0, 1], 25.0),
        (np.zeros((0, 3)), [0, 0, 0], [0, 0, 1], 25.0),
    ]
    for pts, c, a, rad in cases:
        r = evaluate_cylinder(pts, c, a, rad)
        assert r.status == STATUS_REJECT, (rad, a)
    for ev in (lambda: evaluate_circle(bad, [0, 0, 0], [0, 0, 1], 25.0),
               lambda: evaluate_circle(P, [0, 0, 0], [0, 0, 1], -1.0),
               lambda: evaluate_plane(bad, [0, 0, 0], [0, 0, 1]),
               lambda: evaluate_plane(P, [0, 0, 0], [0, 0, 0]),
               lambda: evaluate_sphere(P, [0, 0, 0], 0.0),
               lambda: evaluate_sphere(np.zeros((20, 3)), [0, 0, 0], 5.0)):
        assert ev().status == STATUS_REJECT
    r = failed_report("cylinder", "テスト")
    assert r.status == STATUS_REJECT and "NUM_FIT_FAILED" in codes(r)


# ---------------------------------------------------------------- TEST-10
def test_10_density_bias_does_not_shrink_uncertainty():
    P, N = S.partial_cylinder_points(50, 60, 120, 4000, 0.05, seed=9)
    _, r1 = fit_eval(P, N)
    extra, en = S.partial_cylinder_points(50, 5, 10, 40000, 0.05, seed=10)  # 局所的に 10 倍の点
    _, r2 = fit_eval(np.vstack([P, extra]), np.vstack([N, en]))
    assert r2.metrics["n_points"] > 10 * r1.metrics["n_points"]
    # 点数が 11 倍になっても有効サンプル数・不確かさはほぼ変わらない（√11 倍の改善にならない）
    assert r2.metrics["effective_samples"] < 1.2 * r1.metrics["effective_samples"]
    assert r2.metrics["sigma_d"] > 0.7 * r1.metrics["sigma_d"]


# ---------------------------------------------------------------- TEST-11
def test_11_angular_wraparound_and_split_regions():
    P, N = S.partial_cylinder_points(50, 60, 60, 4000, 0.05, seed=11)
    P, N = P @ rot_z(330).T, N @ rot_z(330).T            # 330°〜30°（0° をまたぐ）
    f, r = fit_eval(P, N)
    assert abs(r.metrics["coverage_deg"] - 60) < 2
    P1, N1 = S.partial_cylinder_points(50, 60, 30, 2000, 0.05, seed=12)
    P2, N2 = P1 @ rot_z(180).T, N1 @ rot_z(180).T         # 0〜30° と 180〜210° の離れた2領域
    f, r = fit_eval(np.vstack([P1, P2]), np.vstack([N1, N2]))
    m = r.metrics
    assert abs(m["coverage_deg"] - 210) < 3               # 最大ギャップから求めたカバー角度
    assert m["bin_coverage_deg"] <= 80                      # 実際に点がある角度は約 60°
    assert "COVERAGE_SPARSE" in codes(r) and r.status != STATUS_OK


# ---------------------------------------------------------------- TEST-16
def test_16_rigid_transform_invariance():
    P, N = S.partial_cylinder_points(60, 50, 140, 5000, 0.04, seed=13)
    f1, r1 = fit_eval(P, N)
    R = euler_xyz_to_matrix(23, -41, 67)
    t = np.array([120.0, -35.0, 410.0])
    f2, r2 = fit_eval(P @ R.T + t, N @ R.T)
    assert abs(f1.diameter - f2.diameter) < 1e-6
    assert angle_deg(f2.axis_dir, R @ f1.axis_dir) < 1e-5
    assert r1.status == r2.status
    for k in ("rms", "p95", "inlier_ratio", "coverage_deg", "axial_length", "diameter_ratio", "sigma_d"):
        assert r2.metrics[k] == pytest.approx(r1.metrics[k], rel=0.02, abs=1e-6), k
    assert abs(r2.metrics["effective_samples"] - r1.metrics["effective_samples"]) <= 0.02 * r1.metrics["effective_samples"]


# ---------------------------------------------------------------- 円・平面・球（基本判定）
def test_circle_plane_sphere_basic():
    from ljm_re.core.fitting.circle import circle_points_3d
    rng = np.random.default_rng(0)
    C = circle_points_3d([1, 2, 3], [0.2, 0.1, 1], 10.0, 400) + rng.normal(0, 0.02, (400, 3))
    cf = fit_circle_3d(C)
    r = evaluate_circle(C, cf.center, cf.normal, cf.radius)
    assert r.status == STATUS_OK, r.text()
    t = np.radians(np.linspace(0, 20, 60))  # 円弧 20° の過大な円
    arc = np.column_stack([10 * np.cos(t), 10 * np.sin(t), np.zeros(60)])
    assert evaluate_circle(arc, [-90, 0, 0], [0, 0, 1], 100.0).status == STATUS_REJECT
    p = S.plane_points(3000, 60, 0.03, seed=1)
    pf = fit_plane(p)
    assert evaluate_plane(p, pf.origin, pf.normal).status == STATUS_OK
    v = rng.normal(size=(3000, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    sp = v[v[:, 2] > 0] * 12.5 + rng.normal(0, 0.01, (int((v[:, 2] > 0).sum()), 3))
    sf = fit_sphere(sp)
    assert evaluate_sphere(sp, sf.center, sf.radius).status == STATUS_OK
    cap = v[v[:, 2] > 0.995] * 12.5   # 球冠 約6° → 観測範囲不足
    assert evaluate_sphere(cap, [0, 0, 0], 12.5).status != STATUS_OK


def test_thresholds_and_report_roundtrip():
    t = QualityThresholds(rms_review_mm=0.123, expected_d_max_mm=60)
    t2 = QualityThresholds.from_dict(t.to_dict())
    assert t2 == t
    assert QualityThresholds.from_dict({"unknown": 1, "rms_review_mm": "0.5"}).rms_review_mm == 0.5
    P, N = S.partial_cylinder_points(90, 40, 120, 3000, 0.05, seed=6)
    _, r = fit_eval(P, N, QualityThresholds(expected_d_min_mm=95))  # 予想直径範囲は指定時のみ制約
    assert r.status == STATUS_REJECT and "EXPECTED_D" in codes(r)
    r3 = QualityReport.from_dict(r.to_dict())
    assert r3.status == r.status and [i.code for i in r3.issues] == [i.code for i in r.issues]
    assert r3.thresholds["expected_d_min_mm"] == 95


# ---------------------------------------------------------------- TEST-20（合成データ部分）
def test_20_duct_like_regression_synthetic():
    """吸気ダクト相当（φ90・リブあり）: φ455 / φ327 相当の誤候補は正常採用されない."""
    P, N = ribbed_tube(rib_ratio=0.3, seed=3)
    sel = P[(np.arctan2(P[:, 1], P[:, 0]) > 0) & (np.arctan2(P[:, 1], P[:, 0]) < np.radians(70))]
    for D in (455.137, 327.626):
        R = D / 2
        mid = np.radians(35)
        r = evaluate_cylinder(sel, [(45 - R) * np.cos(mid), (45 - R) * np.sin(mid), 0], [0, 0, 1.0], R)
        assert r.status != STATUS_OK, (D, r.text())
    f, r = fit_eval(P, N)
    assert abs(f.diameter - 90) < 0.05


@pytest.mark.skipif(not os.environ.get("LJM_REGRESSION_SCAN"),
                    reason="TEST-20: 実スキャンデータ（吸気ダクト）が未提供のため未実施。"
                           "LJM_REGRESSION_SCAN に STL と選択範囲(npz)のフォルダを指定すると実行")
def test_20_real_scan_regression():
    import glob
    from ljm_re.io.mesh_io import load_mesh_file
    d = os.environ["LJM_REGRESSION_SCAN"]
    data = load_mesh_file(glob.glob(os.path.join(d, "*.stl"))[0])
    for npz in glob.glob(os.path.join(d, "*.npz")):
        sel = np.load(npz)["faces"]
        vid = np.unique(data.faces[sel].ravel())
        f, r = fit_eval(data.vertices[vid], data.vertex_normals[vid])
        if f.diameter > 200:   # φ455 / φ327 相当
            assert r.status != STATUS_OK, r.text()
