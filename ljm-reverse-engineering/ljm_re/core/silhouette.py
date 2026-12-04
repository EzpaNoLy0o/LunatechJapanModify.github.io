"""メッシュシルエット抽出（三角形メッシュの正投影外形 → 2D 輪郭）.

BRep やソリッドへ変換せず、任意方向から正投影した三角形の領域を統合して外周輪郭を求める。

高精度アルゴリズム（エッジアレンジメント法・厳密）:
  投影した三角形の和集合の境界は、次の「候補エッジ」の投影の上にしか現れない。
    - 開いた縁（1面にしか属さないエッジ）
    - 折り返し（隣接2面の投影の向きが逆 = シルエットエッジ）
    - 非多様体エッジ（3面以上）
  同じ向きの2面に挟まれたエッジでは、投影の被覆が途切れないため境界にならない。
  そこで候補エッジだけを交点で分割（node）→ 面に分解（polygonize）→ 各面の内点が
  いずれかの三角形に含まれるかを判定 → 含まれる面だけを統合する。
  全三角形を直接 union するのと同じ結果（厳密）で、100 万三角形でも数秒で済む。
  計算に失敗した場合は、全三角形の union（低速だが単純）に自動で切り替える。

- 法線の向きに依存しない（裏向きの面も投影する）。trimesh.path.polygons.projected は
  投影方向を向いた面だけを使うため、湾曲面や法線が不統一なメッシュで領域が欠ける（調査結果）。
- 凸包は使わない（凹形状・穴を保持する）。ラスタ画像の輪郭検出も使わない。
- 元のメッシュは変更しない。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import substring

from .progress import Progress, ensure_progress

log = logging.getLogger(__name__)

# 視点の名前: カメラを置く側（+Z = 上から見下ろす TOP, -Z = 下から見上げる BOTTOM）
DIRECTION_LABELS = {
    "+Z": "+Z（上面 TOP: 上から見下ろす）", "-Z": "-Z（底面 BOTTOM: 下から見上げる）",
    "-Y": "-Y（正面 FRONT: -Y 側から）", "+Y": "+Y（背面 BACK: +Y 側から）",
    "-X": "-X（左側面: -X 側から）", "+X": "+X（右側面: +X 側から）",
    "camera": "現在のカメラ方向", "custom": "任意の方向（ベクトル指定）",
}
_AXES = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}
# ワールド座標を維持する場合の 2D 軸（DXF の X, Y）
_WORLD_UV = {"Z": ("X", "Y"), "X": ("Y", "Z"), "Y": ("X", "Z")}


@dataclass
class ProjectionPlane:
    """投影平面: 原点 O、面内の直交基底 u, v、視点側を向く法線 n（u × v = ±n）.

    2D 座標は ((P−O)·u, (P−O)·v)。O は常にワールド原点を n 方向に移した点なので、
    2D 座標はワールド原点を基準とした値になる（投影平面の原点と座標方向を維持）。
    """
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    direction: str = "custom"
    convention: str = "world"       # world: ワールド座標を維持 / view: 見たままの向き
    clip_axis: Optional[np.ndarray] = None   # 高さ範囲の基準軸（± 名称のときはワールドの + 軸）

    def to_2d(self, P) -> np.ndarray:
        rel = np.asarray(P, float) - self.origin
        return np.column_stack([rel @ self.u, rel @ self.v])

    def to_3d(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float)
        return self.origin + np.outer(uv[:, 0], self.u) + np.outer(uv[:, 1], self.v)

    @property
    def mirrored(self) -> bool:
        """視点から見て左右反転した座標系か（u × v が視点の反対を向く）."""
        return float(np.dot(np.cross(self.u, self.v), self.n)) < 0

    def to_dict(self):
        return {"origin": self.origin.tolist(), "u": self.u.tolist(), "v": self.v.tolist(), "n": self.n.tolist(),
                "direction": self.direction, "convention": self.convention,
                "clip_axis": None if self.clip_axis is None else np.asarray(self.clip_axis).tolist()}

    @staticmethod
    def from_dict(d):
        return ProjectionPlane(np.array(d["origin"], float), np.array(d["u"], float), np.array(d["v"], float),
                               np.array(d["n"], float), d.get("direction", "custom"), d.get("convention", "world"),
                               None if d.get("clip_axis") is None else np.array(d["clip_axis"], float))


def make_plane(direction: str, convention: str = "world", plane_offset: float = 0.0,
               camera=None, custom_normal=None) -> ProjectionPlane:
    """投影平面を作る.

    direction: '+X' '-X' '+Y' '-Y' '+Z' '-Z' 'camera' 'custom'
    convention: 'world' = DXF の座標をワールド座標 (X,Y)/(Y,Z)/(X,Z) と一致させる（Fusion の基準平面に
                そのまま重ねるため。底面図でも鏡像にしない）
                'view'  = 視点から見たままの向き（u × v が視点を向く。図面として自然な向き）
    plane_offset: 平面の位置（n 方向の座標）。3D 表示の位置だけに影響し、2D 座標は変わらない。
    camera: (direction_of_projection, view_up)
    """
    if direction in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
        ax = direction[1]
        sign = 1.0 if direction[0] == "+" else -1.0
        n = sign * _AXES[ax]
        if convention == "world":
            a, b = _WORLD_UV[ax]
            u, v = _AXES[a].copy(), _AXES[b].copy()
        else:
            if ax == "Z":
                u = _AXES["X"].copy()
                v = _AXES["Y"].copy() * sign       # 底面図は Y を反転して視点から見た向きにする
            else:
                v = _AXES["Z"].copy()
                u = np.cross(v, n)
        clip_axis = _AXES[ax].copy()
    elif direction == "camera":
        if camera is None:
            raise ValueError("カメラの向きが指定されていません")
        dop, up = (np.asarray(x, float) for x in camera)
        n = -dop / np.linalg.norm(dop)
        v = up - np.dot(up, n) * n
        if np.linalg.norm(v) < 1e-9:
            from .geometry import orthonormal_basis
            _, v = orthonormal_basis(n)
        v = v / np.linalg.norm(v)
        u = np.cross(v, n)
        clip_axis = n.copy()
    else:
        d = np.asarray(custom_normal if custom_normal is not None else (0, 0, 1), float)
        if np.linalg.norm(d) < 1e-12:
            raise ValueError("投影方向ベクトルが不正です")
        n = d / np.linalg.norm(d)
        from .geometry import orthonormal_basis
        # 上方向をワールド Z（真上・真下のときは Y）に近づける
        ref = np.array([0, 0, 1.0]) if abs(n[2]) < 0.99 else np.array([0, 1.0, 0])
        v = ref - np.dot(ref, n) * n
        v = v / np.linalg.norm(v)
        u = np.cross(v, n)
        clip_axis = n.copy()
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    return ProjectionPlane(n * float(plane_offset), u, v, n, direction, convention, clip_axis)


# ---------------------------------------------------------------------------
# 前処理
# ---------------------------------------------------------------------------

@dataclass
class PrepStats:
    n_input: int = 0
    n_duplicate: int = 0
    n_degenerate_3d: int = 0
    n_clipped_away: int = 0
    n_edge_on: int = 0
    n_used: int = 0
    merged_vertices: int = 0

    def to_dict(self):
        return dict(self.__dict__)


def prepare_mesh(V, F, face_mask=None, clip=None, plane: Optional[ProjectionPlane] = None,
                 stats: Optional[PrepStats] = None):
    """選択・高さ範囲クリップ・頂点統合・重複/縮退三角形の除去（元の配列は変更しない）.

    clip: (lo, hi) を plane.clip_axis 方向の座標（P·axis）で指定。None は全範囲。
    """
    stats = stats or PrepStats()
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    stats.n_input = len(F)
    if face_mask is not None:
        F = F[np.asarray(face_mask, bool)]
    if len(F) == 0:
        return V[:0], F[:0], stats
    # 使う頂点だけに詰める
    used = np.unique(F.ravel())
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    V = V[used]
    F = remap[F]
    if clip is not None and plane is not None:
        V, F, n_away = _clip_slab(V, F, plane.clip_axis, clip[0], clip[1])
        stats.n_clipped_away = n_away
    # 頂点の統合（未統合の STL でも位相を復元する）
    scale = float(np.ptp(V, axis=0).max()) if len(V) else 1.0
    q = np.round(V / max(scale * 1e-9, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    stats.merged_vertices = int(len(V) - len(first))
    V = V[first]
    F = inv[F]
    # 3D で縮退した三角形（同じ頂点を含む・面積ゼロ）
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    a3 = np.linalg.norm(np.cross(e1, e2), axis=1)
    deg = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2]) | (a3 <= (scale * 1e-9) ** 2)
    stats.n_degenerate_3d = int(deg.sum())
    F = F[~deg]
    # 重複三角形（頂点の並びが違っても同じ三角形）
    if len(F):
        _, idx = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
        stats.n_duplicate = int(len(F) - len(idx))
        F = F[np.sort(idx)]
    return V, F, stats


def _clip_slab(V, F, axis, lo, hi):
    """axis 方向の座標が [lo, hi] の範囲に三角形を切り取る（範囲をまたぐ三角形は分割）."""
    import trimesh
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    n0 = len(F)
    if lo is not None and np.isfinite(lo):
        V, F = trimesh.intersections.slice_faces_plane(V, F, plane_normal=a, plane_origin=a * lo)[:2]
    if hi is not None and np.isfinite(hi) and len(F):
        V, F = trimesh.intersections.slice_faces_plane(V, F, plane_normal=-a, plane_origin=a * hi)[:2]
    away = max(n0 - len(F), 0)   # 範囲外で除いた数（分割で増えた分は差し引かれる概数）
    return np.asarray(V, float), np.asarray(F, np.int64), away


# ---------------------------------------------------------------------------
# 外形の計算
# ---------------------------------------------------------------------------

def _signed_area2(uv, F):
    t = uv[F]
    return (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])


def candidate_edges(F, uv):
    """境界になり得るエッジ（開いた縁・折り返し・非多様体）の頂点ペア.

    2面に共有されるエッジは、2つの面の残りの頂点が投影上でエッジの両側にあれば内部（被覆が連続）、
    同じ側にあれば折り返し（シルエット）として候補にする。判定は頂点の巻き順（法線の向き）に依存しない。
    """
    m = len(F)
    parts = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a, b, c = F[:, i], F[:, j], F[:, k]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        d = uv[hi] - uv[lo]
        w = uv[c] - uv[lo]
        side = np.sign(d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]).astype(np.int64)
        parts.append((lo, hi, side))
    lo = np.concatenate([p[0] for p in parts])
    hi = np.concatenate([p[1] for p in parts])
    side = np.concatenate([p[2] for p in parts])
    key = lo * (len(uv) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    _, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    ssum = np.add.reduceat(side[order], start)
    cand = (cnt == 1) | (cnt >= 3) | ((cnt == 2) & (ssum != 0))
    sel = order[start[cand]]
    return np.column_stack([lo[sel], hi[sel]])


def outline_union(uv, F, method: str = "arrangement", progress: Optional[Progress] = None,
                  batch: int = 50000):
    """投影三角形の和集合（厳密）。戻り値 (geometry, info)."""
    progress = ensure_progress(progress)
    info = {"method": method, "n_triangles": int(len(F))}
    if len(F) == 0:
        return Polygon(), info
    cross = _signed_area2(uv, F)
    scale = float(np.ptp(uv, axis=0).max()) or 1.0
    ok = np.abs(cross) > (scale * 1e-9) ** 2      # 投影で線になる三角形（真横を向いた面）は面積ゼロ
    info["n_edge_on"] = int((~ok).sum())
    F = F[ok]
    cross = cross[ok]
    if len(F) == 0:
        return Polygon(), info
    tris = shapely.polygons(np.concatenate([uv[F], uv[F][:, :1]], axis=1))
    progress.report(0.25, "投影三角形を作成しました")
    if method == "arrangement":
        try:
            ce = candidate_edges(F, uv)
            info["n_candidate_edges"] = int(len(ce))
            progress.report(0.35, f"境界候補エッジ {len(ce):,} 本を分割中")
            lines = shapely.multilinestrings(uv[ce]) if len(ce) else None
            if lines is None:
                raise ValueError("候補エッジがありません")
            noded = shapely.node(lines)
            progress.check()
            faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
            info["n_faces"] = int(len(faces))
            progress.report(0.55, f"候補領域 {len(faces):,} 個の被覆を判定中")
            if len(faces) == 0:
                raise ValueError("領域を構成できません")
            pts = shapely.point_on_surface(faces)
            tree = shapely.STRtree(tris)
            pi, _ = tree.query(pts, predicate="intersects")
            covered = np.zeros(len(faces), bool)
            covered[np.unique(pi)] = True
            progress.report(0.8, "被覆された領域を統合中")
            geom = shapely.union_all(faces[covered])
            geom = shapely.make_valid(geom) if not shapely.is_valid(geom) else geom
            # 健全性: 和集合の面積は最大の三角形以上、総面積以下
            tot = float(np.abs(cross).sum() / 2)
            if not (geom.area <= tot * (1 + 1e-9) + 1e-9 and geom.area >= np.abs(cross).max() / 2 * (1 - 1e-6)):
                raise ValueError("面積の整合性チェックに失敗")
            info["method"] = "arrangement"
            return _polygonal(geom), info
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "CancelledError":
                raise
            log.warning("シルエット: エッジアレンジメント法に失敗したため全三角形の統合に切り替えます（%s）", e)
            info["fallback_reason"] = str(e)
    # 全三角形の統合（低速・単純）。バッチごとに進捗とキャンセルを確認
    info["method"] = "union_all"
    parts = []
    for k in range(0, len(tris), batch):
        progress.report(0.3 + 0.6 * k / len(tris), f"三角形を統合中 {k:,}/{len(tris):,}")
        parts.append(shapely.union_all(tris[k:k + batch], grid_size=scale * 1e-9))
    geom = shapely.union_all(parts, grid_size=scale * 1e-9)
    return _polygonal(shapely.make_valid(geom)), info


def _polygonal(g):
    """GeometryCollection などから面だけを取り出す."""
    if g.is_empty:
        return Polygon()
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    polys = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    out = []
    for p in polys:
        out.extend(list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
    return MultiPolygon(out) if len(out) > 1 else (out[0] if out else Polygon())


def _clip_caps(V, F, face_mask, plane, clip):
    """高さ範囲の境界での切断面（閉じた断面ループ）を投影した領域.

    閉じたメッシュ（ソリッド）を範囲で切ると切り口は開いた殻になり、投影方向と同じ軸で切った場合は
    側壁が真横を向いて面積を持たない。実体の外形を得るため、切断面（断面ループを偶奇規則で塗る）を加える。
    開いたサーフェスでは断面ループが閉じないため何も加えない。
    """
    from .section import section_mesh
    V0, F0, _ = prepare_mesh(V, F, face_mask)
    if len(F0) == 0:
        return Polygon()
    a = np.asarray(plane.clip_axis, float)
    a = a / np.linalg.norm(a)
    out = Polygon()
    for h in clip:
        if h is None or not np.isfinite(h):
            continue
        sec = section_mesh(V0, F0, a * h, a)
        g = Polygon()
        for pl in sec.polylines:
            if not pl.closed or len(pl.points) < 3:
                continue
            ring = shapely.make_valid(Polygon(plane.to_2d(pl.points)))
            g = g.symmetric_difference(ring)
        out = shapely.union_all([out, g])
    return _polygonal(out)


# ---------------------------------------------------------------------------
# 輪郭
# ---------------------------------------------------------------------------

@dataclass
class Contour:
    points: np.ndarray            # (k, 2)。閉曲線は終点＝始点を含まない
    closed: bool = True
    role: str = "outer"           # outer / hole / open

    def to_line(self):
        if self.closed:
            return LinearRing(self.points)
        return LineString(self.points)

    def length(self) -> float:
        return float(self.to_line().length) if len(self.points) >= 2 else 0.0

    def area(self) -> float:
        if not self.closed or len(self.points) < 3:
            return 0.0
        return float(Polygon(self.points).area)

    def copy(self):
        return Contour(self.points.copy(), self.closed, self.role)


def _ring_pts(ring) -> np.ndarray:
    c = np.asarray(ring.coords, float)[:, :2]
    if len(c) > 1 and np.allclose(c[0], c[-1]):
        c = c[:-1]
    return c


def geometry_to_contours(geom, mode: str = "outer", min_area: float = 0.0,
                         min_hole_area: Optional[float] = None) -> list:
    """mode: 'outer'（外周のみ）/ 'all'（穴を含む全輪郭）/ 'largest'（最大輪郭のみ）."""
    if min_hole_area is None:
        min_hole_area = min_area
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    polys = [shapely.geometry.polygon.orient(p, 1.0) for p in polys if not p.is_empty and p.area >= min_area]
    if mode == "largest" and polys:
        polys = [max(polys, key=lambda p: p.area)]
    polys.sort(key=lambda p: -p.area)
    out = []
    for p in polys:
        out.append(Contour(_ring_pts(p.exterior), True, "outer"))
        if mode == "all":
            for r in p.interiors:
                if Polygon(r).area >= min_hole_area:
                    out.append(Contour(_ring_pts(r), True, "hole"))
    return out


def contours_to_geometry(contours) -> object:
    """閉輪郭（外周・穴）を面に戻す（偏差・オフセット・対称化用）."""
    outers = [Polygon(c.points) for c in contours if c.closed and c.role == "outer" and len(c.points) >= 3]
    holes = [Polygon(c.points) for c in contours if c.closed and c.role == "hole" and len(c.points) >= 3]
    g = shapely.union_all([shapely.make_valid(p) for p in outers]) if outers else Polygon()
    if holes:
        g = g.difference(shapely.union_all([shapely.make_valid(h) for h in holes]))
    return g


@dataclass
class SilhouetteResult:
    plane: ProjectionPlane
    geometry: object
    contours: list
    info: dict = field(default_factory=dict)
    prep: dict = field(default_factory=dict)


def extract_silhouette(V, F, plane: ProjectionPlane, face_mask=None, clip=None, mode: str = "outer",
                       min_area: float = 1.0, min_hole_area: Optional[float] = None,
                       method: str = "arrangement", progress: Optional[Progress] = None) -> SilhouetteResult:
    progress = ensure_progress(progress)
    progress.report(0.02, "メッシュを準備中")
    V2, F2, st = prepare_mesh(V, F, face_mask, clip, plane)
    progress.report(0.1, "正投影中")
    uv = plane.to_2d(V2) if len(V2) else np.zeros((0, 2))
    geom, info = outline_union(uv, F2, method, progress.sub(0.1, 0.9))
    if clip is not None and plane.clip_axis is not None:
        caps = _clip_caps(V, F, face_mask, plane, clip)
        info["clip_cap_area"] = float(caps.area)
        if not caps.is_empty:
            geom = _polygonal(shapely.make_valid(shapely.union_all([geom, caps])))
    st.n_edge_on = info.get("n_edge_on", 0)
    st.n_used = int(len(F2) - st.n_edge_on)
    progress.report(0.97, "輪郭を抽出中")
    contours = geometry_to_contours(geom, mode, min_area, min_hole_area)
    n_small = len(geometry_to_contours(geom, "all", 0.0, 0.0)) - len(geometry_to_contours(geom, "all", min_area))
    info["n_removed_small"] = int(max(n_small, 0))
    info["geom_area"] = float(geom.area)
    info["valid"] = bool(shapely.is_valid(geom))
    progress.report(1.0, "シルエット抽出完了", force=True)
    return SilhouetteResult(plane, geom, contours, info, st.to_dict())


# ---------------------------------------------------------------------------
# 輪郭の編集（すべて新しい輪郭リストを返す。元の輪郭は変更しない）
# ---------------------------------------------------------------------------

def simplify_contours(contours, tol: float) -> list:
    out = []
    for c in contours:
        if tol <= 0 or len(c.points) < 4:
            out.append(c.copy())
            continue
        g = shapely.simplify(c.to_line(), tol, preserve_topology=True)
        pts = _ring_pts(g) if c.closed else np.asarray(g.coords, float)[:, :2]
        if c.closed and len(pts) < 3:
            pts = c.points.copy()
        out.append(Contour(pts, c.closed, c.role))
    return out


def contour_deviation(a: Contour, b: Contour) -> dict:
    """2つの輪郭の形状偏差（ハウスドルフ距離と、b の頂点から a までの最大距離）."""
    la, lb = a.to_line(), b.to_line()
    hd = float(shapely.hausdorff_distance(la, lb, densify=0.25))
    d = shapely.distance(shapely.points(b.points), la)
    return {"hausdorff": hd, "max_vertex": float(np.max(d)) if len(d) else 0.0,
            "mean_vertex": float(np.mean(d)) if len(d) else 0.0,
            "length_a": la.length, "length_b": lb.length}


def offset_contours(contours, distance: float, join: str = "round") -> list:
    """閉輪郭は外周を外側 (+) / 内側 (−) にオフセット（穴は逆方向に動く）。開曲線は左側が +."""
    js = {"round": "round", "mitre": "mitre", "bevel": "bevel"}[join]
    closed = [c for c in contours if c.closed]
    opened = [c for c in contours if not c.closed]
    out = []
    if closed:
        g = contours_to_geometry(closed)
        if not g.is_empty:
            gb = g.buffer(distance, join_style=js, mitre_limit=5.0)
            out += geometry_to_contours(_polygonal(gb), "all", 0.0, 0.0) if not gb.is_empty else []
    for c in opened:
        oc = shapely.offset_curve(c.to_line(), distance, join_style=js, mitre_limit=5.0)
        for part in shapely.get_parts(oc):
            p = np.asarray(part.coords, float)[:, :2]
            if len(p) >= 2:
                out.append(Contour(p, False, "open"))
    return out


def split_contour(c: Contour, i: int, j: Optional[int] = None) -> list:
    """閉曲線を頂点 i（と j）で分割して開曲線にする。開曲線は i で2本に分ける."""
    P = c.points
    if c.closed:
        if j is None:
            return [Contour(np.vstack([P[i:], P[:i + 1]]), False, "open")]
        i, j = sorted((i, j))
        return [Contour(P[i:j + 1].copy(), False, "open"),
                Contour(np.vstack([P[j:], P[:i + 1]]), False, "open")]
    if i <= 0 or i >= len(P) - 1:
        return [c.copy()]
    return [Contour(P[:i + 1].copy(), False, "open"), Contour(P[i:].copy(), False, "open")]


def extract_section(c: Contour, p_start, p_end, which: str = "short") -> Contour:
    """輪郭上の2点の間の区間を取り出す（閉曲線は短い側 / 長い側を選択）."""
    line = c.to_line() if not c.closed else LineString(np.vstack([c.points, c.points[:1]]))
    L = line.length
    a = line.project(Point(p_start))
    b = line.project(Point(p_end))
    if not c.closed:
        s, e = sorted((a, b))
        seg = substring(line, s, e)
    else:
        s, e = sorted((a, b))
        inner = e - s
        if (which == "short") == (inner <= L - inner):
            seg = substring(line, s, e)
        else:
            p1 = np.asarray(substring(line, e, L).coords, float)
            p2 = np.asarray(substring(line, 0, s).coords, float)
            seg = LineString(np.vstack([p1, p2[1:]]))
    return Contour(np.asarray(seg.coords, float)[:, :2], False, "open")


def connect_open_ends(contours, tol: float, close_single: bool = True) -> list:
    """端点が tol 以内の開曲線をつなぐ。1本で端点同士が近ければ閉じる."""
    closed = [c.copy() for c in contours if c.closed]
    opened = [c.points.copy() for c in contours if not c.closed]
    changed = True
    while changed and len(opened) > 1:
        changed = False
        for i in range(len(opened)):
            for j in range(i + 1, len(opened)):
                a, b = opened[i], opened[j]
                pairs = [(np.linalg.norm(a[-1] - b[0]), a, b), (np.linalg.norm(a[-1] - b[-1]), a, b[::-1]),
                         (np.linalg.norm(a[0] - b[-1]), b, a), (np.linalg.norm(a[0] - b[0]), a[::-1], b)]
                d, x, y = min(pairs, key=lambda t: t[0])
                if d <= tol:
                    merged = np.vstack([x, y[1:] if d < 1e-12 else y])
                    opened = [o for k, o in enumerate(opened) if k not in (i, j)] + [merged]
                    changed = True
                    break
            if changed:
                break
    out = closed
    for p in opened:
        if close_single and len(p) >= 3 and np.linalg.norm(p[0] - p[-1]) <= tol:
            q = p[:-1] if np.linalg.norm(p[0] - p[-1]) < 1e-12 else p
            ring = Polygon(q)
            role = "outer" if ring.exterior.is_ccw else "hole"
            out.append(Contour(q, True, "outer" if ring.is_valid else role))
        else:
            out.append(Contour(p, False, "open"))
    return out


def symmetrize_contours(contours, axis_u: float = 0.0, keep: str = "positive") -> list:
    """u = axis_u の線で左右対称にする（keep 側の形状を反対側へ鏡映して統合）.

    閉輪郭は面として処理（形状は keep 側から作る）。開曲線は keep 側を鏡映してつなぐ。
    """
    closed = [c for c in contours if c.closed]
    out = []
    if closed:
        g = contours_to_geometry(closed)
        if not g.is_empty:
            minx, miny, maxx, maxy = g.bounds
            big = max(maxx - minx, maxy - miny) * 4 + 1
            half = box(axis_u, miny - big, axis_u + big, maxy + big) if keep == "positive" else \
                box(axis_u - big, miny - big, axis_u, maxy + big)
            h = g.intersection(half)
            m = shapely.transform(h, lambda xy: np.column_stack([2 * axis_u - xy[:, 0], xy[:, 1]]))
            out += geometry_to_contours(_polygonal(shapely.union_all([h, m])), "all", 0.0, 0.0)
    for c in contours:
        if c.closed:
            continue
        P = c.points
        side = (P[:, 0] - axis_u) >= 0 if keep == "positive" else (P[:, 0] - axis_u) <= 0
        Q = P[side]
        if len(Q) < 2:
            continue
        M = Q[::-1].copy()
        M[:, 0] = 2 * axis_u - M[:, 0]
        out.append(Contour(np.vstack([M, Q]), False, "open"))
    return out


def contour_metrics(contours) -> dict:
    """全長・面積・最大幅（u 方向）・最大奥行き（v 方向）."""
    if not contours:
        return {"n": 0, "length": 0.0, "area": 0.0, "width": 0.0, "depth": 0.0}
    P = np.vstack([c.points for c in contours])
    g = contours_to_geometry(contours)
    return {"n": len(contours), "n_closed": sum(c.closed for c in contours),
            "length": float(sum(c.length() for c in contours)),
            "area": float(g.area) if not g.is_empty else 0.0,
            "width": float(np.ptp(P[:, 0])), "depth": float(np.ptp(P[:, 1])),
            "u_range": [float(P[:, 0].min()), float(P[:, 0].max())],
            "v_range": [float(P[:, 1].min()), float(P[:, 1].max())],
            "n_vertices": int(len(P))}


def contours_deviation(original, edited) -> dict:
    """編集前後の形状偏差（全体のハウスドルフ距離）."""
    if not original or not edited:
        return {"hausdorff": None}
    a = shapely.union_all([c.to_line() for c in original])
    b = shapely.union_all([c.to_line() for c in edited])
    return {"hausdorff": float(shapely.hausdorff_distance(a, b, densify=0.25))}


# ---------------------------------------------------------------------------
# 高速プレビュー用の間引き
# ---------------------------------------------------------------------------

def preview_mesh(V, F, max_faces: int = 100000, face_mask=None):
    """高速プレビュー用: 三角形が多い場合は VTK の頂点クラスタリングで間引く（精度は低い）."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if face_mask is not None:
        F = F[np.asarray(face_mask, bool)]
    if len(F) <= max_faces:
        return V, F
    from .mesh_ops import lod_decimate_for_display
    used = np.unique(F.ravel())
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    pd = lod_decimate_for_display(V[used], remap[F], max_faces)
    if pd is None:
        return V, F
    pd = pd.triangulate()
    return np.asarray(pd.points, float), np.asarray(pd.faces).reshape(-1, 4)[:, 1:].astype(np.int64)


def available_memory_bytes() -> Optional[int]:
    """利用可能な物理メモリ（取得できなければ None）."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        import sys
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullAvailPhys)
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def estimate_memory_bytes(n_triangles: int) -> int:
    """高精度抽出に必要なメモリの概算（三角形あたり約 700 バイト: 投影三角形・空間索引など）."""
    return int(n_triangles * 700 + 50e6)
