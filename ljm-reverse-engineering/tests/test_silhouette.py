"""メッシュシルエット抽出のテスト（形状・投影方向・寸法・面積・凹形状・DXF 座標・形状偏差）."""
import math
import time

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import Polygon

from ljm_re.core import silhouette as SIL
from ljm_re.core import synthetic as S


def reference_union(mesh, plane):
    """全三角形の和集合（低速だが単純な基準解）."""
    uv = plane.to_2d(np.asarray(mesh.vertices))
    t = uv[np.asarray(mesh.faces)]
    return shapely.union_all(shapely.polygons(np.concatenate([t, t[:, :1]], axis=1)))


def extract(mesh, direction="-Z", conv="world", **kw):
    pl = SIL.make_plane(direction, conv)
    return SIL.extract_silhouette(np.asarray(mesh.vertices, float), np.asarray(mesh.faces), pl, **kw), pl


BOX = trimesh.creation.box([100, 60, 40])


def L_plate():
    """左右・上下とも非対称な L 字プレート（鏡像の検出用）。z = 0..10."""
    poly = Polygon([(0, 0), (120, 0), (120, 30), (40, 30), (40, 80), (0, 80)])
    return trimesh.creation.extrude_polygon(poly, 10), poly


# ---------------------------------------------------------------- 形状
def test_box_projection_directions_and_dimensions():
    for d, (w, h) in {"-Z": (100, 60), "+Z": (100, 60), "-Y": (100, 40), "+Y": (100, 40),
                      "-X": (60, 40), "+X": (60, 40)}.items():
        r, pl = extract(BOX, d)
        m = SIL.contour_metrics(r.contours)
        assert r.info["method"] == "arrangement"
        assert m["area"] == pytest.approx(w * h, rel=1e-9), d
        assert (m["width"], m["depth"]) == pytest.approx((w, h)), d
        assert len(r.contours) == 1 and r.contours[0].closed
        assert abs(abs(np.dot(np.cross(pl.u, pl.v), pl.n)) - 1) < 1e-12
    # 任意方向（水平面内で 45°）: 幅 = (100 + 60)/√2, 高さ 40
    pl = SIL.make_plane("custom", custom_normal=(1, 1, 0))
    r = SIL.extract_silhouette(BOX.vertices, BOX.faces, pl)
    assert r.geometry.area == pytest.approx(160 / math.sqrt(2) * 40, rel=1e-9)
    # 現在のカメラ方向: 右手系 (u × v = n) で作られる
    pl = SIL.make_plane("camera", camera=((0.3, -1, -0.2), (0, 0, 1)))
    assert np.allclose(np.cross(pl.u, pl.v), pl.n)


def test_cylinder_sphere():
    cyl = trimesh.creation.cylinder(25, 80, sections=256)
    r, _ = extract(cyl, "+Z")
    poly_area = 0.5 * 256 * 25 ** 2 * math.sin(2 * math.pi / 256)    # 256 角形
    assert r.geometry.area == pytest.approx(poly_area, rel=1e-9)
    r, _ = extract(cyl, "-Y")
    assert r.geometry.area == pytest.approx(50 * 80, rel=1e-6)
    sph = trimesh.creation.icosphere(5, 30)
    r, pl = extract(sph, "-Z")
    assert r.geometry.area == pytest.approx(reference_union(sph, pl).area, rel=1e-9)
    assert r.geometry.area == pytest.approx(math.pi * 900, rel=5e-3)


def test_u_shape_concavity_preserved():
    U = trimesh.creation.extrude_polygon(
        Polygon([(0, 0), (100, 0), (100, 80), (70, 80), (70, 20), (30, 20), (30, 80), (0, 80)]), 10)
    r, _ = extract(U, "-Z")
    assert r.geometry.area == pytest.approx(5600, rel=1e-9)
    assert r.geometry.convex_hull.area == pytest.approx(8000)      # 凸包ではない
    assert len(r.contours[0].points) == 8


def test_hole_modes_and_multiple_bodies():
    plate = S.make_plate_with_holes(100, 100, 10, [(0, 0, 20)])
    r_all, _ = extract(plate, "-Z", mode="all")
    r_out, _ = extract(plate, "-Z", mode="outer")
    assert [c.role for c in r_all.contours] == ["outer", "hole"]
    assert [c.role for c in r_out.contours] == ["outer"]
    assert r_all.contours[1].area() == pytest.approx(math.pi * 100, rel=2e-3)
    two = trimesh.util.concatenate([BOX, BOX.copy().apply_translation([300, 0, 0]),
                                    trimesh.creation.box([20, 20, 20]).apply_translation([150, 0, 0])])
    r, _ = extract(two, "-Z", mode="outer")
    assert len(r.contours) == 3
    r, _ = extract(two, "-Z", mode="largest")
    assert len(r.contours) == 1 and r.contours[0].area() == pytest.approx(6000)


def test_open_nonwatertight_flipped_duplicates_soup():
    r, _ = extract(S.make_plane_mesh(100, 40), "+Z")          # 開いたメッシュ
    assert r.geometry.area == pytest.approx(10000, rel=1e-9)
    nw = BOX.copy()
    nw.update_faces(np.arange(len(nw.faces))[3:])               # 非水密（面が欠けている）
    r, _ = extract(nw, "-Z")
    assert r.geometry.area == pytest.approx(6000, rel=1e-9)
    F = BOX.faces.copy()
    F[::2] = F[::2][:, ::-1]                                    # 法線が不統一
    r, _ = extract(trimesh.Trimesh(BOX.vertices, F, process=False), "-Z")
    assert r.geometry.area == pytest.approx(6000, rel=1e-9) and r.info["method"] == "arrangement"
    # 重複三角形 + 頂点が統合されていない STL 形式の三角形スープ
    soup_V = BOX.vertices[np.vstack([BOX.faces, BOX.faces])].reshape(-1, 3)
    soup_F = np.arange(len(soup_V)).reshape(-1, 3)
    r, _ = extract(trimesh.Trimesh(soup_V, soup_F, process=False), "-Z")
    assert r.geometry.area == pytest.approx(6000, rel=1e-9)
    assert r.prep["n_duplicate"] == len(BOX.faces) and r.prep["merged_vertices"] > 0
    assert r.info["method"] == "arrangement"


def test_small_island_noise_removed():
    tiny = trimesh.Trimesh([[500, 0, 0], [501, 0, 0], [500, 0.5, 0]], [[0, 1, 2]])  # 0.25 mm²
    m = trimesh.util.concatenate([BOX, tiny])
    r, _ = extract(m, "-Z", min_area=1.0)
    assert len(r.contours) == 1 and r.info["n_removed_small"] == 1
    r, _ = extract(m, "-Z", min_area=0.0)
    assert len(r.contours) == 2


def test_bumper_bottom_concave_outline_exact():
    b, truth = S.make_bumper()
    r, pl = extract(b, "-Z")
    ref = reference_union(b, pl)
    assert r.geometry.area == pytest.approx(ref.area, rel=1e-9)
    assert shapely.symmetric_difference(r.geometry, ref).area < 1e-6 * ref.area
    assert r.geometry.area < 0.5 * r.geometry.convex_hull.area   # 湾曲（凹形状）が保持される
    m = SIL.contour_metrics(r.contours)
    assert m["width"] == pytest.approx(truth["width"], abs=1e-6)
    # 左右対称な形状 → 輪郭も左右対称
    mir = shapely.transform(r.geometry, lambda xy: np.column_stack([-xy[:, 0], xy[:, 1]]))
    assert shapely.symmetric_difference(r.geometry, mir).area < 1e-6 * ref.area


def test_scan_like_noise_and_flips_match_reference():
    """ノイズと向きの反転した三角形を含むスキャン風メッシュでも、全三角形の和集合と一致（厳密）."""
    b, _ = S.make_bumper(160, 60)
    rng = np.random.default_rng(1)
    V = np.asarray(b.vertices) + rng.normal(0, 0.3, (len(b.vertices), 3))
    F = np.asarray(b.faces).copy()
    flip = rng.random(len(F)) < 0.1
    F[flip] = F[flip][:, ::-1]
    m = trimesh.Trimesh(V, F, process=False)
    for d in ("-Z", "-Y", "+X"):
        r, pl = extract(m, d, mode="all", min_area=0.0)
        ref = reference_union(m, pl)
        assert r.info["method"] == "arrangement"
        assert r.geometry.area == pytest.approx(ref.area, rel=1e-7), d


def test_union_all_fallback_matches():
    b, _ = S.make_bumper(120, 40)
    pl = SIL.make_plane("-Z")
    a = SIL.extract_silhouette(b.vertices, b.faces, pl, method="arrangement")
    u = SIL.extract_silhouette(b.vertices, b.faces, pl, method="union_all")
    assert u.info["method"] == "union_all"
    assert a.geometry.area == pytest.approx(u.geometry.area, rel=1e-7)


def test_height_clip_and_selection():
    # 高さ範囲は投影軸方向（BOTTOM/TOP なら Z）で切り取る
    sph = trimesh.creation.icosphere(5, 30)
    v0 = sph.vertices.copy()
    pl = SIL.make_plane("-Z")
    r = SIL.extract_silhouette(sph.vertices, sph.faces, pl, clip=(10, 40))
    assert r.geometry.area == pytest.approx(math.pi * (30 ** 2 - 10 ** 2), rel=1e-2)   # z=10 の断面円
    assert np.array_equal(sph.vertices, v0)                     # 元のメッシュは変更しない
    pl = SIL.make_plane("-Y")                                   # 正面図では Y（奥行き）で切り取る
    r = SIL.extract_silhouette(BOX.vertices, BOX.faces, pl, clip=(-10, 20))
    assert r.geometry.area == pytest.approx(100 * 40, rel=1e-9)
    assert r.info["clip_cap_area"] == pytest.approx(4000)       # 閉じたメッシュは切断面を含める
    r = SIL.extract_silhouette(BOX.vertices, BOX.faces, pl, clip=(100, 200))
    assert r.geometry.is_empty
    tube = trimesh.creation.annulus(10, 25, 60, sections=128)  # 中空の管: 切断面の穴は塞がない
    r = SIL.extract_silhouette(tube.vertices, tube.faces, SIL.make_plane("-Z"), clip=(-5, 5), mode="all")
    assert [c.role for c in r.contours] == ["outer", "hole"]
    open_b, _ = S.make_bumper(120, 40)                          # 開いたサーフェスは切断面を加えない
    r = SIL.extract_silhouette(open_b.vertices, open_b.faces, SIL.make_plane("-Z"), clip=(0, 200))
    assert r.info["clip_cap_area"] == 0.0 and r.geometry.area > 0
    b, _ = S.make_bumper(120, 40)
    pl = SIL.make_plane("-Z")
    mask = np.asarray(b.triangles_center)[:, 0] > 0             # 右半分だけ選択
    r = SIL.extract_silhouette(b.vertices, b.faces, pl, face_mask=mask)
    step = 1800 / 119                                            # 格子1マス（中心線をまたぐ三角形を含む）
    assert -step - 1e-9 <= SIL.contour_metrics(r.contours)["u_range"][0] < 0
    assert SIL.contour_metrics(r.contours)["u_range"][1] == pytest.approx(900)


# ---------------------------------------------------------------- 座標系・左右反転
def test_world_vs_view_convention_no_unintended_mirror():
    m, poly = L_plate()
    # ワールド座標維持: 底面から見ても 2D 座標 = ワールドの (x, y)（Fusion の XY 平面に重なる）
    r, pl = extract(m, "-Z", "world")
    assert shapely.symmetric_difference(r.geometry, poly).area < 1e-9
    assert pl.mirrored                       # 下から見ると鏡像になる座標であることを明示
    # 見たままの向き: Y が反転（u × v が視点を向く）
    r, pl = extract(m, "-Z", "view")
    flipped = shapely.transform(poly, lambda xy: np.column_stack([xy[:, 0], -xy[:, 1]]))
    assert shapely.symmetric_difference(r.geometry, flipped).area < 1e-9 and not pl.mirrored
    # 上から見た場合はどちらも同じ
    r1, _ = extract(m, "+Z", "world")
    r2, p2 = extract(m, "+Z", "view")
    assert shapely.symmetric_difference(r1.geometry, r2.geometry).area < 1e-9 and not p2.mirrored
    # 2D ↔ 3D の往復
    P = np.array([[10.0, 20.0, 5.0]])
    assert np.allclose(pl.to_2d(pl.to_3d(pl.to_2d(P))), pl.to_2d(P))


def test_dxf_coordinates_layers_units(jp_dir):
    import ezdxf
    from ljm_re.io.dxf_export import export_silhouette_dxf, silhouette_sidecar
    from ljm_re.model.objects import SilhouetteObject
    m, poly = L_plate()
    r, pl = extract(m, "-Z", "world", mode="all")
    o = SilhouetteObject("L")
    o.plane, o.original = pl, [c.copy() for c in r.contours]
    o.edited = SIL.offset_contours(r.contours, 2.0, "mitre")
    from ljm_re.gui.cmds_silhouette import SilhouetteCommands
    o.splines = SilhouetteCommands._splines(o.edited, 0.05)
    o.spec = {"direction": "-Z", "source_unit": "mm"}
    p = str(jp_dir / "シルエット_底面.dxf")
    counts = export_silhouette_dxf(o, p, "both", True, True)
    assert counts == {"lwpolyline": 2, "spline": 1}
    silhouette_sidecar(o, str(jp_dir / "シルエット_底面_silhouette.json"), "シルエット_底面.dxf")
    doc = ezdxf.readfile(p)
    assert doc.header["$INSUNITS"] == 4
    msp = doc.modelspace()
    orig = [e for e in msp.query("LWPOLYLINE") if e.dxf.layer == "SIL_ORIGINAL"]
    assert len(orig) == 1 and orig[0].closed
    pts = np.array([(x, y) for x, y, *_ in orig[0].get_points()])
    # 原寸・ワールド座標そのもの（反転なし）
    assert shapely.symmetric_difference(Polygon(pts), poly).area < 1e-6
    ed = [e for e in msp.query("LWPOLYLINE") if e.dxf.layer == "SIL_EDITED"][0]
    epts = np.array([(x, y) for x, y, *_ in ed.get_points()])
    assert Polygon(epts).area == pytest.approx(poly.buffer(2.0, join_style="mitre").area, rel=1e-6)
    spl = list(msp.query("SPLINE"))
    assert len(spl) == 1 and spl[0].dxf.layer == "SIL_SPLINE" and spl[0].closed


# ---------------------------------------------------------------- 輪郭編集
def test_simplify_deviation_and_spline():
    b, _ = S.make_bumper()
    r, _ = extract(b, "-Z")
    for tol in (0.1, 1.0):
        cs = SIL.simplify_contours(r.contours, tol)
        dev = SIL.contours_deviation(r.contours, cs)["hausdorff"]
        assert dev <= tol + 1e-6
        assert sum(len(c.points) for c in cs) < sum(len(c.points) for c in r.contours)
    from ljm_re.gui.cmds_silhouette import SilhouetteCommands
    sp = SilhouetteCommands._splines(SIL.simplify_contours(r.contours, 0.1), 0.1)
    assert sp[0] is not None and sp[0]["max_error"] <= 0.1 + 1e-9


def test_offset_split_section_connect_symmetry_metrics():
    r, _ = extract(BOX, "-Z")
    c = r.contours[0]
    out = SIL.offset_contours(r.contours, 5.0, "round")
    assert SIL.contour_metrics(out)["area"] == pytest.approx(6000 + 320 * 5 + math.pi * 25, rel=1e-3)
    inn = SIL.offset_contours(r.contours, -5.0, "mitre")
    assert SIL.contour_metrics(inn)["area"] == pytest.approx(90 * 50, rel=1e-9)
    parts = SIL.split_contour(c, 0, 2)
    assert len(parts) == 2 and not any(p.closed for p in parts)
    assert sum(p.length() for p in parts) == pytest.approx(c.length())
    back = SIL.connect_open_ends(parts, 0.01)
    assert len(back) == 1 and back[0].closed and back[0].area() == pytest.approx(6000)
    sec = SIL.extract_section(c, c.points[0], c.points[1], "short")
    assert sec.length() == pytest.approx(min(100, 60)) or sec.length() == pytest.approx(100)
    long_ = SIL.extract_section(c, c.points[0], c.points[1], "long")
    assert sec.length() + long_.length() == pytest.approx(320)
    m, poly = L_plate()
    rl, _ = extract(m, "-Z")
    sym = SIL.symmetrize_contours(rl.contours, axis_u=60.0, keep="positive")
    g = SIL.contours_to_geometry(sym)
    mir = shapely.transform(g, lambda xy: np.column_stack([120 - xy[:, 0], xy[:, 1]]))
    assert shapely.symmetric_difference(g, mir).area < 1e-6
    met = SIL.contour_metrics(rl.contours)
    assert (met["width"], met["depth"], met["length"]) == pytest.approx((120, 80, 400))


def test_performance_100k():
    b, _ = S.make_bumper(354, 143)                 # 約10万三角形
    pl = SIL.make_plane("-Z")
    t = time.perf_counter()
    r = SIL.extract_silhouette(b.vertices, b.faces, pl)
    dt = time.perf_counter() - t
    assert len(b.faces) > 100000 and r.info["method"] == "arrangement"
    assert dt < 15.0
    Vp, Fp = SIL.preview_mesh(b.vertices, b.faces, 20000)   # 高速プレビュー用の間引き
    assert len(Fp) < len(b.faces)


def test_cancel():
    from ljm_re.core.progress import CancelledError, Progress
    b, _ = S.make_bumper(200, 80)
    p = Progress()
    p.cancel()
    with pytest.raises(CancelledError):
        SIL.extract_silhouette(b.vertices, b.faces, SIL.make_plane("-Z"), progress=p)


def test_silhouette_object_save_load_undo(jp_dir):
    from ljm_re.model.document import Document
    from ljm_re.model.objects import SilhouetteObject
    from ljm_re.model.project_io import load_project, save_project
    r, pl = extract(BOX, "-Z", mode="all")
    doc = Document()
    o = SilhouetteObject("箱")
    o.plane, o.original, o.edited = pl, [c.copy() for c in r.contours], [c.copy() for c in r.contours]
    o.splines = [None]
    o.spec = {"direction": "-Z"}
    doc.add(o)
    doc.modify(o.id, lambda x: x.set_edited(SIL.offset_contours(x.edited, 3.0, "mitre"), "オフセット"), "オフセット")
    assert SIL.contour_metrics(o.edited)["area"] == pytest.approx(106 * 66)
    doc.undo()
    assert SIL.contour_metrics(o.edited)["area"] == pytest.approx(6000)
    assert SIL.contour_metrics(o.original)["area"] == pytest.approx(6000)
    doc.redo()
    p = str(jp_dir / "シルエット.ljmre")
    save_project(doc, p)
    d2, _ = load_project(p)
    o2 = d2.objects("silhouette")[0]
    assert SIL.contour_metrics(o2.edited)["area"] == pytest.approx(106 * 66)
    assert SIL.contour_metrics(o2.original)["area"] == pytest.approx(6000)
    assert np.allclose(o2.plane.n, pl.n) and o2.edits == ["オフセット"]
    # スケール補正・移動にも追従
    d2.scale(d2.ids(), 2.0)
    assert SIL.contour_metrics(o2.original)["area"] == pytest.approx(24000)
