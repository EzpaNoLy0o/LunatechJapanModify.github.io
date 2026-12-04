"""フィッティング品質判定エンジン（GUI 非依存）.

フィッティング結果（候補）を、元の点群に対して独立に再評価し、
「正常 / 要確認 / 不適切」の3段階と、数値付きの日本語の理由を返す。

設計方針
- 単一の残差閾値ではなく、独立した複数の評価項目をルールベースで組み合わせる（総合点数は使わない）。
- 使用点数の多さだけで良好と判定しない: 点群を形状に沿った局所座標のボクセルで代表点にまとめ、
  「有効な独立サンプル数」を推定して、不確かさはその代表点で計算する（密度の偏りに頑健、回転・平行移動に不変）。
- 評価できない項目は「評価不能」として扱い、正常判定の根拠にしない。
- ここで扱う不確かさは「フィッティングの推定不確かさ」であり、スキャナーの測定精度ではない。
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

import numpy as np

from .geometry import angular_range, orthonormal_basis

QUALITY_ALGO_VERSION = "1.0"

STATUS_OK = "ok"
STATUS_REVIEW = "review"
STATUS_REJECT = "reject"
STATUS_UNEVALUATED = "unevaluated"

STATUS_LABELS = {STATUS_OK: "正常", STATUS_REVIEW: "要確認", STATUS_REJECT: "不適切",
                 STATUS_UNEVALUATED: "未評価"}
STATUS_COLORS = {STATUS_OK: "#4caf50", STATUS_REVIEW: "#f0a030", STATUS_REJECT: "#e05050",
                 STATUS_UNEVALUATED: "#9aa0a6"}

# 問題の重さ: info < review < strong（強い警告） < reject（単独で不適切）
LEVEL_ORDER = {"info": 0, "review": 1, "strong": 2, "reject": 3}


# ---------------------------------------------------------------------------
# 閾値
# ---------------------------------------------------------------------------

@dataclass
class QualityThresholds:
    """品質判定の閾値（ソフトウェア上の暫定的な判定基準。測定器の精度保証値ではない）."""
    rms_review_mm: float = 0.20          # インライアの RMS 残差
    rms_strong_mm: float = 0.50
    inlier_tol_mm: float = 0.30          # 評価時のインライア判定距離（フィット時の閾値と大きい方）
    inlier_ratio_review: float = 0.70    # 選択全体に対するインライア率
    inlier_ratio_strong: float = 0.40
    coverage_review_deg: float = 60.0    # 円周カバー角度: これ未満は要確認
    coverage_strong_deg: float = 30.0    #                 これ未満は強い警告
    bin_deg: float = 10.0                # 円周方向の点分布のビン幅
    bin_fill_min: float = 0.5            # 占有ビン角度 / カバー角度 がこれ未満で「分布の偏り」
    axial_min_ratio: float = 0.20        # 軸方向の有効長さ / 半径 がこれ未満で軸方向が不安定
    diameter_ratio_review: float = 4.0   # 推定直径 / 軸直交方向の選択幅
    diameter_ratio_strong: float = 10.0
    sigma_d_review_mm: float = 0.10      # 直径の推定不確かさ(1σ)
    sigma_d_strong_mm: float = 0.50
    sigma_d_rel_review: float = 0.005    # 直径に対する相対不確かさ
    sigma_d_rel_strong: float = 0.02
    sigma_axis_review_deg: float = 0.50  # 軸方向の推定不確かさ(1σ)
    sigma_axis_strong_deg: float = 2.00
    plane_improvement_min: float = 1.5   # 平面残差 / 曲面残差 がこれ未満なら曲率が有意でない
    curvature_k: float = 3.0             # 弦の矢高 > k × ノイズ で曲率が有意
    noise_floor_mm: float = 0.01         # ノイズ推定の下限
    min_effective_samples: int = 12      # これ未満は測定情報不足（不適切）
    review_effective_samples: int = 30   # これ未満は要確認
    cond_reject: float = 1e10            # 正規化ヤコビアンの条件数がこれを超えると識別不能
    voxel_div: float = 50.0              # 有効サンプル推定のボクセル = 選択範囲の大きさ / voxel_div
    cap_review_deg: float = 30.0         # 球: 観測された球冠の半角
    cap_strong_deg: float = 15.0
    aspect_review: float = 50.0          # 平面: 選択領域の縦横比
    expected_d_min_mm: float = 0.0       # 予想直径範囲（0 = 指定なし。指定時のみ必須制約）
    expected_d_max_mm: float = 0.0
    show_panel_when_ok: bool = True      # 正常時も確認画面を表示する

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "QualityThresholds":
        t = cls()
        if not d:
            return t
        names = {f.name: f for f in fields(cls)}
        for k, v in d.items():
            if k in names and v is not None:
                try:
                    cur = getattr(t, k)
                    setattr(t, k, type(cur)(v))
                except (TypeError, ValueError):
                    pass
        return t


# ---------------------------------------------------------------------------
# 判定結果
# ---------------------------------------------------------------------------

MESSAGES = {
    # code: (メッセージ, 推奨する改善方法)
    "NUM_FIT_FAILED": ("フィッティングの計算が失敗しました（{detail}）。",
                       "選択範囲を見直して、形状がはっきり分かる面を選択し直してください。"),
    "NUM_NONFINITE": ("点群またはフィット結果に NaN / 無限大が含まれています。",
                      "元データを確認し、不正な点を除去してください。"),
    "NUM_RADIUS": ("半径が不正です（{value}）。", "選択範囲を見直して再フィットしてください。"),
    "NUM_AXIS": ("軸ベクトルを正規化できません。", "選択範囲を見直して再フィットしてください。"),
    "NUM_DEGENERATE": ("点群が退化しています（一点または一直線上に集中）。",
                       "より広い範囲の面を選択してください。"),
    "INFO_INSUFFICIENT": ("独立した測定情報が不足しています（有効サンプル {value:.0f} < {limit:.0f}）。",
                          "より広い範囲を選択してください。"),
    "INFO_LOW": ("有効な独立サンプル数が少なめです（{value:.0f}）。",
                 "可能であれば選択範囲を広げてください。"),
    "PARAM_UNIDENTIFIABLE": ("形状パラメータを一意に決定できません（条件数 {value:.3g}）。",
                             "円周方向・軸方向ともに広い範囲を選択してください。"),
    "UNC_UNEVALUABLE": ("推定不確かさを評価できません。", "選択範囲を広げて再フィットしてください。"),
    "RMS_HIGH": ("RMS 残差が {value:.3f} mm で、基準 {limit:.3f} mm を超えています。",
                 "リブや段差が含まれている可能性があります。滑らかな面のみを選択してください。"),
    "INLIER_LOW": ("選択領域のうち形状に一致する点が {value:.0%} しかありません（基準 {limit:.0%}）。",
                   "リブや段差、別の面が含まれている可能性があります。滑らかな内壁のみを選択してください。"),
    "COVERAGE_LOW": ("円周方向の選択範囲が {value:.0f}° しかありません（基準 {limit:.0f}°）。",
                     "円周方向の選択範囲が不足しています。反対側の円筒面も選択してください。"),
    "COVERAGE_SPARSE": ("点群の分布に偏りがあります（点が存在する角度 {value:.0f}° / カバー角度 {limit:.0f}°）。",
                        "円周方向に途切れなく選択してください。"),
    "AXIAL_SHORT": ("軸方向の有効長さが {value:.2f} mm（半径の {ratio:.0%}）と短く、軸の方向が不安定な可能性があります。",
                    "円筒軸の方向が不安定です。軸方向により長い範囲を選択してください。"),
    "DIAMETER_RATIO": ("選択幅 {width:.2f} mm に対して推定直径 {diameter:.2f} mm が過大です（比率 {value:.1f}）。",
                       "選択領域に対して推定直径が過大です。より広い円周範囲を選択するか、予想直径範囲を指定してください。"),
    "PLANE_LIKE": ("選択領域が平面に近く、曲率が有意ではありません（矢高 {sagitta:.3f} mm, 平面残差/曲面残差 = {value:.2f}）。",
                   "選択領域が平面に近いため、半径を安定して決定できません。曲率がはっきりした範囲を選択してください。"),
    "SIGMA_D": ("直径の推定不確かさ(1σ)が {value:.3f} mm です（基準 {limit:.3f} mm）。",
                "推定不確かさが設定値を超えています。選択範囲を広げてください。"),
    "SIGMA_D_REL": ("直径の相対不確かさが {value:.2%} です（基準 {limit:.2%}）。",
                    "推定不確かさが設定値を超えています。選択範囲を広げてください。"),
    "SIGMA_AXIS": ("軸方向の推定不確かさ(1σ)が {value:.3f}° です（基準 {limit:.3f}°）。",
                   "円筒軸の方向が不安定です。軸方向により長い範囲を選択してください。"),
    "EXPECTED_D": ("推定直径 {value:.3f} mm が指定された予想範囲 {lo:g}〜{hi:g} mm の外です。",
                   "選択範囲を見直すか、予想直径範囲の設定を確認してください。"),
    "MULTI_STRONG": ("複数の独立した評価項目で強い警告が出ており、形状を誤認識している可能性が高いです。",
                     "選択範囲を見直して再選択してください。"),
    "OUT_OF_PLANE": ("円の点群が一平面上にありません（面外 RMS {value:.3f} mm）。",
                     "穴の縁だけを選択してください。円筒面なら円筒フィットを使用してください。"),
    "CAP_SMALL": ("球面の観測範囲が狭いです（球冠の半角 {value:.0f}°, 基準 {limit:.0f}°）。",
                  "球面のより広い範囲を選択してください。"),
    "ASPECT": ("選択領域が細長く（縦横比 {value:.0f}）、法線の推定が不安定な可能性があります。",
               "より幅の広い範囲を選択してください。"),
    "STALE": ("元データが変更されたため、この結果は再評価が必要です（{detail}）。",
              "元データで選択・フィットをやり直してください。"),
}


@dataclass
class QualityIssue:
    code: str
    level: str                  # info / review / strong / reject
    message: str
    suggestion: str = ""
    scope: str = "general"      # general / diameter / axis
    value: Optional[float] = None
    limit: Optional[float] = None

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return QualityIssue(**{k: d.get(k) for k in ("code", "level", "message", "suggestion", "scope",
                                                       "value", "limit") if k in d})


def make_issue(code, level, scope="general", value=None, limit=None, **fmt):
    msg_t, sug = MESSAGES.get(code, (code, ""))
    try:
        msg = msg_t.format(value=value if value is not None else float("nan"),
                           limit=limit if limit is not None else float("nan"), **fmt)
    except (ValueError, KeyError, IndexError):
        msg = msg_t
    v = None if value is None or not np.isfinite(value) else float(value)
    lim = None if limit is None or not np.isfinite(limit) else float(limit)
    return QualityIssue(code, level, msg, sug, scope, v, lim)


@dataclass
class QualityReport:
    kind: str
    status: str
    issues: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    version: str = QUALITY_ALGO_VERSION
    evaluated_at: str = ""

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def worst_level(self, scope=None) -> str:
        lv = [i.level for i in self.issues if scope is None or i.scope == scope]
        return max(lv, key=lambda x: LEVEL_ORDER[x]) if lv else "info"

    def scope_status(self, scope) -> str:
        """直径・軸方向など範囲ごとの判定（全体の判定とは独立に参照するため）."""
        if self.status == STATUS_REJECT and any(i.level == "reject" and i.scope == "general" for i in self.issues):
            return STATUS_REJECT
        w = self.worst_level(scope)
        return {"info": STATUS_OK, "review": STATUS_REVIEW, "strong": STATUS_REVIEW,
                "reject": STATUS_REJECT}[w]

    def suggestions(self) -> list:
        out = []
        for i in sorted(self.issues, key=lambda x: -LEVEL_ORDER[x.level]):
            if i.suggestion and i.suggestion not in out:
                out.append(i.suggestion)
        return out

    def to_dict(self) -> dict:
        return {"kind": self.kind, "status": self.status, "issues": [i.to_dict() for i in self.issues],
                "metrics": _jsonable(self.metrics), "thresholds": dict(self.thresholds),
                "version": self.version, "evaluated_at": self.evaluated_at}

    @staticmethod
    def from_dict(d: Optional[dict]) -> Optional["QualityReport"]:
        if not d:
            return None
        return QualityReport(kind=d.get("kind", ""), status=d.get("status", STATUS_UNEVALUATED),
                             issues=[QualityIssue.from_dict(i) for i in d.get("issues", [])],
                             metrics=d.get("metrics", {}), thresholds=d.get("thresholds", {}),
                             version=d.get("version", ""), evaluated_at=d.get("evaluated_at", ""))

    def text(self) -> str:
        lines = [f"判定: {self.label}"]
        for i in self.issues:
            mark = {"reject": "✖", "strong": "▲", "review": "△", "info": "・"}[i.level]
            lines.append(f"  {mark} {i.message}")
        sug = self.suggestions()
        if sug:
            lines.append("推奨する改善方法:")
            lines += [f"  → {s}" for s in sug]
        return "\n".join(lines)


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            v = float(v)
            out[k] = None if not math.isfinite(v) else v
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def _decide(kind, issues, metrics, thr: QualityThresholds) -> QualityReport:
    n_strong = sum(1 for i in issues if i.level == "strong")
    if n_strong >= 2 and not any(i.level == "reject" for i in issues):
        issues.append(make_issue("MULTI_STRONG", "reject"))
    if any(i.level == "reject" for i in issues):
        status = STATUS_REJECT
    elif any(i.level in ("review", "strong") for i in issues):
        status = STATUS_REVIEW
    else:
        status = STATUS_OK
    return QualityReport(kind=kind, status=status, issues=issues, metrics=metrics,
                         thresholds=thr.to_dict(), version=QUALITY_ALGO_VERSION,
                         evaluated_at=_dt.datetime.now().isoformat(timespec="seconds"))


def _reject_report(kind, code, thr, detail="", **kw):
    issue = make_issue(code, "reject", detail=detail, **kw)
    return _decide(kind, [issue], {}, thr)


# ---------------------------------------------------------------------------
# 共通計算
# ---------------------------------------------------------------------------

def voxel_representatives(coords: np.ndarray, voxel: float):
    """局所座標のボクセルごとに 1 点の代表（平均）を返す。戻り値 (代表点の添字グループ平均, 数)."""
    c = np.asarray(coords, float)
    if len(c) == 0 or not np.isfinite(voxel) or voxel <= 0:
        return np.zeros((0, c.shape[1] if c.ndim == 2 else 3)), 0, np.zeros(0, np.int64)
    key = np.floor((c - c.min(axis=0)) / voxel).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    return inv, int(len(counts)), counts


def _group_mean(X, inv, n):
    out = np.zeros((n, X.shape[1]))
    np.add.at(out, inv, X)
    cnt = np.bincount(inv, minlength=n).astype(float)
    return out / cnt[:, None]


def _robust_width_2d(xy: np.ndarray) -> float:
    """2D 点群のロバストな最大幅（主方向ごとの 1〜99 パーセンタイル幅の最大）."""
    if len(xy) < 3:
        return 0.0
    c = xy - xy.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(c, full_matrices=False)
    except np.linalg.LinAlgError:
        return 0.0
    w = 0.0
    for d in vt:
        p = c @ d
        w = max(w, float(np.percentile(p, 99) - np.percentile(p, 1)))
    return w


def _angular_stats(theta, bin_deg):
    start, span = angular_range(theta)
    cov = float(np.degrees(span))
    nb = max(1, int(round(360.0 / bin_deg)))
    b = np.floor(np.mod(theta, 2 * np.pi) / (2 * np.pi) * nb).astype(int) % nb
    occ = int(len(np.unique(b)))
    return start, cov, occ * (360.0 / nb), occ, nb


def _noise(res_inl, floor):
    if len(res_inl) == 0:
        return floor
    med = np.median(res_inl)
    s = 1.4826 * np.median(np.abs(res_inl - med))
    return float(max(s, np.sqrt(np.mean(res_inl ** 2)) if s == 0 else s, floor))


def _num_jac(fun, x0, eps):
    f0 = fun(x0)
    J = np.empty((f0.size, x0.size))
    for i in range(x0.size):
        dx = np.zeros_like(x0)
        dx[i] = eps[i]
        J[:, i] = (fun(x0 + dx) - fun(x0 - dx)) / (2 * eps[i])
    return J


def _stability(J, col_scale, sigma):
    """正規化ヤコビアンの特異値・条件数・ランクと、パラメータの共分散."""
    out = {"jac_rank": None, "jac_cond": None, "jac_sv": None, "cov": None}
    if J.shape[0] <= J.shape[1] or not np.all(np.isfinite(J)):
        return out
    Js = J * col_scale[None, :]
    try:
        sv = np.linalg.svd(Js, compute_uv=False)
    except np.linalg.LinAlgError:
        return out
    smax = float(sv.max()) if sv.size else 0.0
    rank = int(np.sum(sv > smax * 1e-10)) if smax > 0 else 0
    cond = float(smax / sv.min()) if sv.min() > 0 else float("inf")
    out.update(jac_rank=rank, jac_cond=cond, jac_sv=[float(x) for x in sv])
    if rank == J.shape[1] and np.isfinite(cond):
        JTJ = J.T @ J
        try:
            out["cov"] = np.linalg.inv(JTJ) * sigma ** 2
        except np.linalg.LinAlgError:
            out["cov"] = None
    return out


def _common_numeric(points):
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
        return None, "NUM_DEGENERATE"
    if not np.all(np.isfinite(P)):
        return None, "NUM_NONFINITE"
    return P, None


def _residual_block(res_all, tol, thr, issues, metrics):
    a = np.abs(res_all)
    inl = a <= tol
    metrics.update(rms_all=float(np.sqrt(np.mean(res_all ** 2))), p95_all=float(np.percentile(a, 95)),
                   inlier_tol=float(tol), inlier_ratio=float(inl.mean()), n_points=int(len(a)),
                   n_inliers=int(inl.sum()))
    if inl.any():
        ri = res_all[inl]
        metrics.update(rms=float(np.sqrt(np.mean(ri ** 2))), max_abs=float(np.abs(ri).max()),
                       p95=float(np.percentile(np.abs(ri), 95)))
    else:
        metrics.update(rms=None, max_abs=None, p95=None)
    rms = metrics["rms"]
    if rms is not None:
        if rms > thr.rms_strong_mm:
            issues.append(make_issue("RMS_HIGH", "strong", value=rms, limit=thr.rms_strong_mm))
        elif rms > thr.rms_review_mm:
            issues.append(make_issue("RMS_HIGH", "review", value=rms, limit=thr.rms_review_mm))
    r = metrics["inlier_ratio"]
    if r < thr.inlier_ratio_strong:
        issues.append(make_issue("INLIER_LOW", "strong", value=r, limit=thr.inlier_ratio_strong))
    elif r < thr.inlier_ratio_review:
        issues.append(make_issue("INLIER_LOW", "review", value=r, limit=thr.inlier_ratio_review))
    return inl


def _effective_check(n_eff, thr, issues):
    if n_eff < thr.min_effective_samples:
        issues.append(make_issue("INFO_INSUFFICIENT", "reject", value=n_eff, limit=thr.min_effective_samples))
        return False
    if n_eff < thr.review_effective_samples:
        issues.append(make_issue("INFO_LOW", "review", value=n_eff, limit=thr.review_effective_samples))
    return True


def _sigma_d_check(sig_d, diameter, thr, issues):
    if sig_d is None or not np.isfinite(sig_d):
        issues.append(make_issue("UNC_UNEVALUABLE", "review", scope="diameter"))
        return
    if sig_d > thr.sigma_d_strong_mm:
        issues.append(make_issue("SIGMA_D", "strong", "diameter", sig_d, thr.sigma_d_strong_mm))
    elif sig_d > thr.sigma_d_review_mm:
        issues.append(make_issue("SIGMA_D", "review", "diameter", sig_d, thr.sigma_d_review_mm))
    rel = sig_d / diameter if diameter > 0 else float("inf")
    if rel > thr.sigma_d_rel_strong:
        issues.append(make_issue("SIGMA_D_REL", "strong", "diameter", rel, thr.sigma_d_rel_strong))
    elif rel > thr.sigma_d_rel_review:
        issues.append(make_issue("SIGMA_D_REL", "review", "diameter", rel, thr.sigma_d_rel_review))


def _expected_check(diameter, thr, issues):
    lo, hi = thr.expected_d_min_mm, thr.expected_d_max_mm
    if (lo > 0 and diameter < lo) or (hi > 0 and diameter > hi):
        issues.append(make_issue("EXPECTED_D", "reject", "diameter", diameter, None,
                                 lo=lo if lo > 0 else 0, hi=hi if hi > 0 else float("inf")))


COVERAGE_SAMPLING_TOL_DEG = 0.5  # 点の離散サンプリングによるカバー角度の過小評価分


def _coverage_check(cov, bin_cov, thr, issues, scope="diameter"):
    tol = COVERAGE_SAMPLING_TOL_DEG
    if cov < thr.coverage_strong_deg - tol:
        issues.append(make_issue("COVERAGE_LOW", "strong", scope, cov, thr.coverage_strong_deg))
    elif cov < thr.coverage_review_deg - tol:
        issues.append(make_issue("COVERAGE_LOW", "review", scope, cov, thr.coverage_review_deg))
    if cov > 0 and bin_cov < thr.bin_fill_min * cov and cov - bin_cov > 2 * thr.bin_deg:
        issues.append(make_issue("COVERAGE_SPARSE", "review", scope, bin_cov, cov))


def _curvature_check(radius, width, noise, plane_rms, curve_rms, thr, issues, metrics, ratio):
    half = 0.5 * width
    sag = radius - math.sqrt(max(radius * radius - half * half, 0.0)) if half < radius else radius
    improvement = plane_rms / max(curve_rms, thr.noise_floor_mm * 0.1)
    sig = sag > max(thr.curvature_k * noise, thr.noise_floor_mm) and improvement >= thr.plane_improvement_min
    metrics.update(sagitta=float(sag), plane_rms=float(plane_rms), plane_improvement=float(improvement),
                   curvature_significant=bool(sig))
    if not sig:
        # 平面に近い点群を不安定な曲面として認識している
        lvl = "reject" if (ratio > thr.diameter_ratio_review or (metrics.get("sigma_d_rel") or 0) > thr.sigma_d_rel_strong) \
            else "strong"
        issues.append(make_issue("PLANE_LIKE", lvl, "diameter", improvement, None, sagitta=sag))
    return sig


def _ratio_check(diameter, width, thr, issues, metrics):
    ratio = diameter / width if width > 0 else float("inf")
    metrics.update(projected_width=float(width), diameter_ratio=float(ratio))
    if ratio > thr.diameter_ratio_strong:
        issues.append(make_issue("DIAMETER_RATIO", "strong", "diameter", ratio, thr.diameter_ratio_strong,
                                 width=width, diameter=diameter))
    elif ratio > thr.diameter_ratio_review:
        issues.append(make_issue("DIAMETER_RATIO", "review", "diameter", ratio, thr.diameter_ratio_review,
                                 width=width, diameter=diameter))
    return ratio


# ---------------------------------------------------------------------------
# 円筒
# ---------------------------------------------------------------------------

def evaluate_cylinder(points, axis_point, axis_dir, radius, thr: Optional[QualityThresholds] = None,
                      fit_threshold: Optional[float] = None) -> QualityReport:
    thr = thr or QualityThresholds()
    kind = "cylinder"
    P, err = _common_numeric(points)
    if err:
        return _reject_report(kind, err, thr)
    try:
        c = np.asarray(axis_point, float).reshape(3)
        a = np.asarray(axis_dir, float).reshape(3)
        R = float(radius)
    except (TypeError, ValueError):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(a)) and math.isfinite(R)):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if R <= 0:
        return _reject_report(kind, "NUM_RADIUS", thr, value=R)
    na = np.linalg.norm(a)
    if na < 1e-12:
        return _reject_report(kind, "NUM_AXIS", thr)
    a = a / na
    if len(P) < 6 or np.linalg.matrix_rank(P - P.mean(0), tol=1e-9 * (np.ptp(P) + 1)) < 2:
        return _reject_report(kind, "NUM_DEGENERATE", thr)

    issues, m = [], {"diameter": 2 * R, "radius": R, "axis_dir": a.tolist()}
    w = P - c
    t = w @ a
    radial = w - np.outer(t, a)
    dist = np.linalg.norm(radial, axis=1)
    res = dist - R
    tol = max(thr.inlier_tol_mm, float(fit_threshold or 0.0))
    inl = _residual_block(res, tol, thr, issues, m)
    if inl.sum() < 6:
        issues.append(make_issue("INFO_INSUFFICIENT", "reject", value=float(inl.sum()), limit=thr.min_effective_samples))
        return _decide(kind, issues, m, thr)
    Pi, ti, ri = P[inl], t[inl], res[inl]
    u0, v0 = orthonormal_basis(a)
    wi = Pi - c
    theta = np.arctan2(wi @ v0, wi @ u0)
    start, cov, bin_cov, occ, nb = _angular_stats(theta, thr.bin_deg)
    m.update(coverage_deg=cov, bin_coverage_deg=bin_cov, occupied_bins=occ, n_bins=nb)
    _coverage_check(cov, bin_cov, thr, issues)
    lo_t, hi_t = np.percentile(ti, [2.5, 97.5])
    axial = float(hi_t - lo_t)
    m.update(axial_length=axial, axial_ratio=axial / R)
    if axial < thr.axial_min_ratio * R:
        issues.append(make_issue("AXIAL_SHORT", "review", "axis", axial, thr.axial_min_ratio * R, ratio=axial / R))
    # 軸直交平面へ投影した選択幅
    xy = np.column_stack([wi @ u0, wi @ v0])
    width = _robust_width_2d(xy)
    ratio = _ratio_check(2 * R, width, thr, issues, m)
    # 形状に沿った局所座標 (t, 弧長, 半径方向) のボクセルで有効サンプル数を推定（回転・平行移動に不変）
    rel_theta = np.mod(theta - start, 2 * np.pi)
    local = np.column_stack([ti, rel_theta * R, ri])
    size = float(np.linalg.norm(np.ptp(local[:, :2], axis=0))) or 1.0
    voxel = size / thr.voxel_div
    inv, n_eff, _ = voxel_representatives(local, voxel)
    m.update(effective_samples=n_eff, voxel_mm=voxel)
    noise = _noise(ri, thr.noise_floor_mm)
    m["noise_est"] = noise
    if not _effective_check(n_eff, thr, issues):
        return _decide(kind, issues, m, thr)
    reps = _group_mean(Pi, inv, n_eff)
    # 冗長な自由度（軸方向の移動）を除いた 5 パラメータ: 軸の傾き 2, 軸位置 2, 半径 1
    c0 = c + np.dot(reps.mean(0) - c, a) * a

    def fun(x):
        ad = a + x[0] * u0 + x[1] * v0
        ad = ad / np.linalg.norm(ad)
        pp = c0 + x[2] * u0 + x[3] * v0
        ww = reps - pp
        tt = ww @ ad
        return np.linalg.norm(ww - np.outer(tt, ad), axis=1) - x[4]

    x0 = np.array([0.0, 0.0, 0.0, 0.0, R])
    L = max(axial, width, 1e-6)
    eps = np.array([1e-6, 1e-6, 1e-6 * max(R, 1), 1e-6 * max(R, 1), 1e-6 * max(R, 1)])
    J = _num_jac(fun, x0, eps)
    st = _stability(J, np.array([1.0 / L, 1.0 / L, 1.0, 1.0, 1.0]), noise)
    m.update(jac_rank=st["jac_rank"], jac_cond=st["jac_cond"])
    # 平面との比較（同じ代表点・同じ重み）
    rc = reps - reps.mean(0)
    sv = np.linalg.svd(rc, compute_uv=False)
    plane_rms = float(sv[-1] / math.sqrt(len(reps))) if len(sv) == 3 else 0.0
    curve_rms = float(np.sqrt(np.mean(fun(x0) ** 2)))
    if st["cov"] is None or st["jac_rank"] is None or st["jac_rank"] < 5 or st["jac_cond"] > thr.cond_reject:
        cond = st["jac_cond"] if st["jac_cond"] is not None else float("inf")
        m.update(sigma_d=None, sigma_d_rel=None, sigma_axis_deg=None, sigma_axis_pos=None)
        _curvature_check(R, width, noise, plane_rms, curve_rms, thr, issues, m, ratio)
        issues.append(make_issue("PARAM_UNIDENTIFIABLE", "reject", value=cond))
        _expected_check(2 * R, thr, issues)
        return _decide(kind, issues, m, thr)
    C = st["cov"]
    sig_d = 2 * math.sqrt(max(C[4, 4], 0))
    sig_ax = math.degrees(math.sqrt(max(C[0, 0], C[1, 1], 0)))
    m.update(sigma_d=sig_d, sigma_d_rel=sig_d / (2 * R), sigma_axis_deg=sig_ax,
             sigma_axis_pos=math.sqrt(max(C[2, 2], C[3, 3], 0)))
    _sigma_d_check(sig_d, 2 * R, thr, issues)
    if sig_ax > thr.sigma_axis_strong_deg:
        issues.append(make_issue("SIGMA_AXIS", "strong", "axis", sig_ax, thr.sigma_axis_strong_deg))
    elif sig_ax > thr.sigma_axis_review_deg:
        issues.append(make_issue("SIGMA_AXIS", "review", "axis", sig_ax, thr.sigma_axis_review_deg))
    _curvature_check(R, width, noise, plane_rms, curve_rms, thr, issues, m, ratio)
    _expected_check(2 * R, thr, issues)
    return _decide(kind, issues, m, thr)


# ---------------------------------------------------------------------------
# 円（穴の縁・断面ループ）
# ---------------------------------------------------------------------------

def evaluate_circle(points, center, normal, radius, thr: Optional[QualityThresholds] = None,
                    fit_threshold: Optional[float] = None) -> QualityReport:
    thr = thr or QualityThresholds()
    kind = "circle"
    P, err = _common_numeric(points)
    if err:
        return _reject_report(kind, err, thr)
    try:
        c = np.asarray(center, float).reshape(3)
        n = np.asarray(normal, float).reshape(3)
        R = float(radius)
    except (TypeError, ValueError):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(n)) and math.isfinite(R)):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if R <= 0:
        return _reject_report(kind, "NUM_RADIUS", thr, value=R)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return _reject_report(kind, "NUM_AXIS", thr)
    n = n / nn
    if len(P) < 5:
        return _reject_report(kind, "NUM_DEGENERATE", thr)
    u0, v0 = orthonormal_basis(n)
    w = P - c
    h = w @ n
    xy = np.column_stack([w @ u0, w @ v0])
    if np.linalg.matrix_rank(xy - xy.mean(0), tol=1e-9 * (np.ptp(xy) + 1)) < 2:
        return _reject_report(kind, "NUM_DEGENERATE", thr)
    issues, m = [], {"diameter": 2 * R, "radius": R, "axis_dir": n.tolist()}
    rr = np.hypot(xy[:, 0], xy[:, 1])
    res = rr - R
    tol = max(thr.inlier_tol_mm, float(fit_threshold or 0.0))
    inl = _residual_block(np.hypot(res, h), tol, thr, issues, m)
    if inl.sum() < 5:
        issues.append(make_issue("INFO_INSUFFICIENT", "reject", value=float(inl.sum()), limit=thr.min_effective_samples))
        return _decide(kind, issues, m, thr)
    out_rms = float(np.sqrt(np.mean(h[inl] ** 2)))
    m["out_of_plane_rms"] = out_rms
    if out_rms > thr.rms_review_mm:
        issues.append(make_issue("OUT_OF_PLANE", "review", value=out_rms, limit=thr.rms_review_mm))
    xyi, ri = xy[inl], res[inl]
    theta = np.arctan2(xyi[:, 1], xyi[:, 0])
    start, cov, bin_cov, occ, nb = _angular_stats(theta, thr.bin_deg)
    m.update(coverage_deg=cov, bin_coverage_deg=bin_cov, occupied_bins=occ, n_bins=nb)
    _coverage_check(cov, bin_cov, thr, issues)
    width = _robust_width_2d(xyi)
    ratio = _ratio_check(2 * R, width, thr, issues, m)
    rel_theta = np.mod(theta - start, 2 * np.pi)
    local = np.column_stack([rel_theta * R, ri])
    size = float(2 * math.pi * R * cov / 360.0) or 1.0
    voxel = max(size / thr.voxel_div, 1e-9)
    inv, n_eff, _ = voxel_representatives(local, voxel)
    noise = _noise(ri, thr.noise_floor_mm)
    m.update(effective_samples=n_eff, voxel_mm=voxel, noise_est=noise)
    if not _effective_check(n_eff, thr, issues):
        return _decide(kind, issues, m, thr)
    reps = _group_mean(xyi, inv, n_eff)

    def fun(x):
        return np.hypot(reps[:, 0] - x[0], reps[:, 1] - x[1]) - x[2]

    x0 = np.array([0.0, 0.0, R])
    J = _num_jac(fun, x0, np.full(3, 1e-6 * max(R, 1)))
    st = _stability(J, np.ones(3), noise)
    m.update(jac_rank=st["jac_rank"], jac_cond=st["jac_cond"])
    # 直線との比較（曲率の有意性）
    cc = reps - reps.mean(0)
    sv = np.linalg.svd(cc, compute_uv=False)
    line_rms = float(sv[-1] / math.sqrt(len(reps)))
    curve_rms = float(np.sqrt(np.mean(fun(x0) ** 2)))
    if st["cov"] is None or st["jac_rank"] < 3 or st["jac_cond"] > thr.cond_reject:
        m.update(sigma_d=None, sigma_d_rel=None)
        _curvature_check(R, width, noise, line_rms, curve_rms, thr, issues, m, ratio)
        issues.append(make_issue("PARAM_UNIDENTIFIABLE", "reject",
                                 value=st["jac_cond"] if st["jac_cond"] is not None else float("inf")))
        _expected_check(2 * R, thr, issues)
        return _decide(kind, issues, m, thr)
    sig_d = 2 * math.sqrt(max(st["cov"][2, 2], 0))
    m.update(sigma_d=sig_d, sigma_d_rel=sig_d / (2 * R),
             sigma_center=math.sqrt(max(st["cov"][0, 0], st["cov"][1, 1], 0)))
    _sigma_d_check(sig_d, 2 * R, thr, issues)
    _curvature_check(R, width, noise, line_rms, curve_rms, thr, issues, m, ratio)
    _expected_check(2 * R, thr, issues)
    return _decide(kind, issues, m, thr)


# ---------------------------------------------------------------------------
# 平面・球（基本判定）
# ---------------------------------------------------------------------------

def evaluate_plane(points, origin, normal, thr: Optional[QualityThresholds] = None,
                   fit_threshold: Optional[float] = None) -> QualityReport:
    thr = thr or QualityThresholds()
    kind = "plane"
    P, err = _common_numeric(points)
    if err:
        return _reject_report(kind, err, thr)
    o = np.asarray(origin, float).reshape(3)
    n = np.asarray(normal, float).reshape(3)
    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(n))):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return _reject_report(kind, "NUM_AXIS", thr)
    n = n / nn
    if len(P) < 3:
        return _reject_report(kind, "NUM_DEGENERATE", thr)
    u0, v0 = orthonormal_basis(n)
    w = P - o
    uv = np.column_stack([w @ u0, w @ v0])
    if np.linalg.matrix_rank(uv - uv.mean(0), tol=1e-9 * (np.ptp(uv) + 1)) < 2:
        return _reject_report(kind, "NUM_DEGENERATE", thr)
    issues, m = [], {"normal": n.tolist()}
    res = w @ n
    tol = max(thr.inlier_tol_mm, float(fit_threshold or 0.0))
    inl = _residual_block(res, tol, thr, issues, m)
    if inl.sum() < 3:
        issues.append(make_issue("INFO_INSUFFICIENT", "reject", value=float(inl.sum()), limit=thr.min_effective_samples))
        return _decide(kind, issues, m, thr)
    uvi, ri = uv[inl], res[inl]
    c2 = uvi - uvi.mean(0)
    _, sv, vt = np.linalg.svd(c2, full_matrices=False)
    e1 = c2 @ vt[0]
    e2 = c2 @ vt[1]
    l1 = float(np.percentile(e1, 99) - np.percentile(e1, 1))
    l2 = float(np.percentile(e2, 99) - np.percentile(e2, 1))
    aspect = l1 / l2 if l2 > 0 else float("inf")
    m.update(extent=[l1, l2], aspect=aspect)
    if aspect > thr.aspect_review:
        issues.append(make_issue("ASPECT", "review", "axis", aspect, thr.aspect_review))
    local = np.column_stack([e1, e2, ri])
    size = float(math.hypot(l1, l2)) or 1.0
    voxel = size / thr.voxel_div
    inv, n_eff, _ = voxel_representatives(local, voxel)
    noise = _noise(ri, thr.noise_floor_mm)
    m.update(effective_samples=n_eff, voxel_mm=voxel, noise_est=noise)
    if not _effective_check(n_eff, thr, issues):
        return _decide(kind, issues, m, thr)
    reps = _group_mean(np.column_stack([e1, e2]), inv, n_eff)
    rc = reps - reps.mean(0)
    s_u = math.sqrt(max(np.sum(rc[:, 0] ** 2), 1e-30))
    s_v = math.sqrt(max(np.sum(rc[:, 1] ** 2), 1e-30))
    sig_n = math.degrees(max(noise / s_u, noise / s_v))
    m["sigma_normal_deg"] = sig_n
    if sig_n > thr.sigma_axis_strong_deg:
        issues.append(make_issue("SIGMA_AXIS", "strong", "axis", sig_n, thr.sigma_axis_strong_deg))
    elif sig_n > thr.sigma_axis_review_deg:
        issues.append(make_issue("SIGMA_AXIS", "review", "axis", sig_n, thr.sigma_axis_review_deg))
    return _decide(kind, issues, m, thr)


def evaluate_sphere(points, center, radius, thr: Optional[QualityThresholds] = None,
                    fit_threshold: Optional[float] = None) -> QualityReport:
    thr = thr or QualityThresholds()
    kind = "sphere"
    P, err = _common_numeric(points)
    if err:
        return _reject_report(kind, err, thr)
    c = np.asarray(center, float).reshape(3)
    try:
        R = float(radius)
    except (TypeError, ValueError):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if not (np.all(np.isfinite(c)) and math.isfinite(R)):
        return _reject_report(kind, "NUM_NONFINITE", thr)
    if R <= 0:
        return _reject_report(kind, "NUM_RADIUS", thr, value=R)
    if len(P) < 4 or np.linalg.matrix_rank(P - P.mean(0), tol=1e-9 * (np.ptp(P) + 1)) < 3:
        return _reject_report(kind, "NUM_DEGENERATE", thr)
    issues, m = [], {"diameter": 2 * R, "radius": R}
    d = P - c
    res = np.linalg.norm(d, axis=1) - R
    tol = max(thr.inlier_tol_mm, float(fit_threshold or 0.0))
    inl = _residual_block(res, tol, thr, issues, m)
    if inl.sum() < 4:
        issues.append(make_issue("INFO_INSUFFICIENT", "reject", value=float(inl.sum()), limit=thr.min_effective_samples))
        return _decide(kind, issues, m, thr)
    di = d[inl]
    dirs = di / np.maximum(np.linalg.norm(di, axis=1, keepdims=True), 1e-12)
    md = dirs.mean(0)
    md = md / max(np.linalg.norm(md), 1e-12)
    cap = float(np.degrees(np.arccos(np.clip(np.percentile(dirs @ md, 2), -1, 1))))
    m["cap_half_angle_deg"] = cap
    if cap < thr.cap_strong_deg:
        issues.append(make_issue("CAP_SMALL", "strong", "diameter", cap, thr.cap_strong_deg))
    elif cap < thr.cap_review_deg:
        issues.append(make_issue("CAP_SMALL", "review", "diameter", cap, thr.cap_review_deg))
    Pi = P[inl]
    size = float(np.linalg.norm(np.ptp(Pi, axis=0))) or 1.0
    inv, n_eff, _ = voxel_representatives(Pi - c, size / thr.voxel_div)
    noise = _noise(res[inl], thr.noise_floor_mm)
    m.update(effective_samples=n_eff, noise_est=noise)
    if not _effective_check(n_eff, thr, issues):
        return _decide(kind, issues, m, thr)
    reps = _group_mean(Pi, inv, n_eff)

    def fun(x):
        return np.linalg.norm(reps - (c + x[:3]), axis=1) - x[3]

    J = _num_jac(fun, np.array([0.0, 0.0, 0.0, R]), np.full(4, 1e-6 * max(R, 1)))
    st = _stability(J, np.ones(4), noise)
    m.update(jac_rank=st["jac_rank"], jac_cond=st["jac_cond"])
    if st["cov"] is None or st["jac_rank"] < 4 or st["jac_cond"] > thr.cond_reject:
        issues.append(make_issue("PARAM_UNIDENTIFIABLE", "reject",
                                 value=st["jac_cond"] if st["jac_cond"] is not None else float("inf")))
        return _decide(kind, issues, m, thr)
    sig_d = 2 * math.sqrt(max(st["cov"][3, 3], 0))
    m.update(sigma_d=sig_d, sigma_d_rel=sig_d / (2 * R))
    _sigma_d_check(sig_d, 2 * R, thr, issues)
    _expected_check(2 * R, thr, issues)
    return _decide(kind, issues, m, thr)


def failed_report(kind: str, detail: str, thr: Optional[QualityThresholds] = None) -> QualityReport:
    """フィッティング自体が失敗したときの判定（不適切）."""
    return _reject_report(kind, "NUM_FIT_FAILED", thr or QualityThresholds(), detail=detail)


def stale_issue(detail: str) -> QualityIssue:
    return make_issue("STALE", "review", detail=detail)
