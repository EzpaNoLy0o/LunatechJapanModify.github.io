"""形状認識コマンド（平面・円筒・球・円・穴中心・基準点/軸）.

v0.2.1: フィット結果はまず「候補」として品質判定を受け、確認パネルで採用判断をしてから
正式な要素として登録する（不適切な候補は内部処理でも登録できない）。
"""
from __future__ import annotations

import json
import logging

import numpy as np
from PySide6 import QtWidgets

from ..core.fitting import fit_circle_3d, fit_cylinder, fit_plane, fit_sphere
from ..core.geometry import normalize, plane_plane_intersection, three_plane_intersection
from ..core.hole import detect_holes_on_plane, hole_from_cylinder, hole_from_section
from ..core.progress import CancelledError
from ..core.quality import (STATUS_OK, STATUS_REJECT, STATUS_REVIEW, QualityThresholds, evaluate_circle,
                            evaluate_cylinder, evaluate_plane, evaluate_sphere, failed_report)
from ..model.candidate import (ADOPT, PROVISIONAL, AdoptionError, FitCandidate, QualityRejectedError, adopt,
                               adopt_many, inherit_quality, inherit_worst, selection_info)
from ..model.objects import (AxisFeature, CylinderFeature, HoleFeature, PlaneFeature, PointFeature,
                             SphereFeature)
from .dialogs import ParamDialog, ReportDialog
from .viewer import PickPointsTool, SmartSelectTool

log = logging.getLogger(__name__)


def _cyl_residuals(P, c, a, R):
    w = P - c
    t = w @ a
    return np.linalg.norm(w - np.outer(t, a), axis=1) - R


class FitCommands:
    pending = None   # 確認待ちの FitCandidate

    def _build_fit_actions(self, A):
        A("fit_plane", "平面フィット", self.cmd_fit_plane, "Ctrl+1",
          "選択領域に平面をフィット（RANSAC + 最小二乗）→ 品質判定 → 確認して採用")
        A("fit_cylinder", "円筒フィット", self.cmd_fit_cylinder, "Ctrl+2",
          "選択領域に円筒をフィット（法線RANSAC + 非線形最小二乗）→ 品質判定 → 確認して採用")
        A("fit_sphere", "球フィット", self.cmd_fit_sphere)
        A("fit_circle", "円フィット（穴の縁）", self.cmd_fit_circle, tip="穴の縁（円形エッジ）付近を選択して円を求める")
        A("hole_cyl", "穴中心（内壁から）", self.cmd_hole_from_cylinder, "Ctrl+3",
          "穴の内壁を選択 → 円筒フィット → 軸と基準平面（ツリーで選択）の交点")
        A("hole_section", "穴中心（平面断面から）", self.cmd_hole_section,
          tip="ツリーで穴のある平面を選択し、穴の近くをクリック。内周が不完全でも有効")
        A("hole_auto", "平面上の穴を自動検出", self.cmd_detect_holes, tip="ツリーで平面を選択して実行")
        A("pt_create", "基準点を作成（クリック）", self.cmd_create_point)
        A("pt_3planes", "基準点: 3平面の交点", self.cmd_point_3planes)
        A("axis_feature", "基準軸: 円筒/穴の軸から", self.cmd_axis_from_feature)
        A("axis_2pt", "基準軸: 2点から", self.cmd_axis_2points)
        A("axis_2planes", "基準軸: 2平面の交線", self.cmd_axis_2planes)
        A("fit_options", "フィッティング設定…", self.cmd_fit_options)
        A("quality_settings", "フィッティング品質判定の設定…", self.cmd_quality_settings)

    # ------------------------------------------------------------------
    # 共通
    # ------------------------------------------------------------------
    def qthr(self, overrides=None) -> QualityThresholds:
        d = dict(self.settings.quality or {})
        d.update(overrides or {})
        return QualityThresholds.from_dict(d)

    def _selection_or_warn(self):
        P, N, ids, excl = self.viewer.selected_points(self.settings.exclude_artificial_in_fit)
        if P is None or len(P) == 0:
            self.warn("選択がありません", "フィットする領域を選択してください。\n"
                      "G: スマート選択（面をクリック）/ R: 矩形選択 / B: ブラシ選択")
            return None
        if excl:
            log.info("人工面 %d 面をフィット対象から除外しました", excl)
        return P, N, ids, excl

    def _report_fit(self, feat, extra=""):
        st = feat.stats or {}
        L = self.fmt().length
        from ..model.candidate import quality_state
        q = quality_state(feat)["label"]
        msg = f"{feat.name}: [{q}] RMS {L(st.get('rms'))} mm / 最大 {L(st.get('max_abs'))} mm / " \
              f"使用 {st.get('n_used', 0):,}/{st.get('n_points', 0):,} 点" + extra
        self.set_guide(msg)
        log.info(msg)
        for w in feat.warnings:
            log.warning("%s: %s", feat.name, w)

    def _thr(self, v):
        return None if not v or v <= 0 else float(v)

    # ------------------------------------------------------------------
    # 候補の作成（ワーカースレッドで フィット + 品質判定）
    # ------------------------------------------------------------------
    def _fit_kind(self, kind, P, N, ids, overrides=None, extra_params=None):
        """kind のフィットを実行して候補を作り、確認パネルに表示する."""
        overrides = dict(overrides or {})
        fit_thr_override = overrides.pop("fit_threshold_mm", None)
        thr = self.qthr(overrides)
        s = self.settings
        doc = self.doc
        sel = selection_info(self.viewer.selection, ids)
        extra_params = dict(extra_params or {})
        hint = None if N is None else N.mean(axis=0)
        ref_plane = extra_params.get("ref_plane")

        def work(progress):
            if not np.all(np.isfinite(P)):
                rep = failed_report(kind, "点群に NaN / 無限大が含まれています", thr)
                return None, rep, None, None
            try:
                if kind == "plane":
                    t = fit_thr_override if fit_thr_override else self._thr(s.plane_threshold_mm)
                    fit = fit_plane(P, method=s.plane_method, threshold=t, max_iter=s.ransac_max_iter,
                                    orient_hint=hint, progress=progress)
                    rep = evaluate_plane(P, fit.origin, fit.normal, thr, fit.stats.threshold)
                    res = (P - fit.origin) @ fit.normal
                elif kind in ("cylinder", "hole_cyl"):
                    t = fit_thr_override if fit_thr_override else self._thr(s.cylinder_threshold_mm)
                    fit = fit_cylinder(P, N, threshold=t, progress=progress)
                    rep = evaluate_cylinder(P, fit.axis_point, fit.axis_dir, fit.radius, thr, fit.stats.threshold)
                    res = _cyl_residuals(P, fit.axis_point, fit.axis_dir, fit.radius)
                elif kind == "sphere":
                    fit = fit_sphere(P, threshold=fit_thr_override)
                    rep = evaluate_sphere(P, fit.center, fit.radius, thr, fit.stats.threshold)
                    res = np.linalg.norm(P - fit.center, axis=1) - fit.radius
                elif kind == "circle":
                    fit = fit_circle_3d(P, ransac=True, threshold=fit_thr_override, normal_hint=hint)
                    rep = evaluate_circle(P, fit.center, fit.normal, fit.radius, thr, fit.stats.threshold)
                    w = P - fit.center
                    h = w @ fit.normal
                    res = np.hypot(np.linalg.norm(w - np.outer(h, fit.normal), axis=1) - fit.radius, h)
                else:
                    raise ValueError(kind)
            except CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  フィット失敗は「不適切」として扱う
                log.info("%s のフィットに失敗: %s", kind, e)
                return None, failed_report(kind, str(e), thr), None, None
            progress.check()
            inl = np.abs(res) <= float(rep.metrics.get("inlier_tol") or thr.inlier_tol_mm)
            return fit, rep, res, inl

        def done(out):
            if self.doc is not doc:
                log.info("別のプロジェクトに切り替わったため、古いフィット結果を破棄しました")
                return
            fit, rep, res, inl = out
            feat = self._build_feature(kind, fit, rep, ref_plane) if fit is not None else None
            if feat is not None:
                feat.meta = self.feature_meta(ids + extra_params.get("extra_source_ids", []),
                                              {"kind": kind, "fit_threshold_mm": fit_thr_override,
                                               "quality_overrides": overrides})
            cand = FitCandidate(kind=kind, report=rep, feature=feat, points=P, residuals=res, inlier_mask=inl,
                                source_ids=list(ids), selection=sel, doc=doc,
                                params={"normals": N, "extra": extra_params, "overrides": overrides,
                                        "fit_threshold_mm": fit_thr_override})
            self.present_candidate(cand)

        titles = {"plane": "平面フィット", "cylinder": "円筒フィット", "sphere": "球フィット", "circle": "円フィット",
                  "hole_cyl": "穴中心（内壁）"}
        self.run(titles.get(kind, kind), work, on_done=done)

    def _build_feature(self, kind, fit, rep, ref_plane=None):
        if kind == "plane":
            return PlaneFeature.from_fit(fit, self.doc.auto_name("plane"))
        if kind == "cylinder":
            return CylinderFeature.from_fit(fit, self.doc.auto_name("cylinder"))
        if kind == "sphere":
            return SphereFeature.from_fit(fit, self.doc.auto_name("sphere"))
        if kind == "circle":
            from ..core.hole import HoleResult
            h = HoleResult(center=fit.center, axis=fit.normal, diameter=fit.diameter, method="circle3d",
                           rms=fit.stats.rms, max_abs=fit.stats.max_abs, n_points=fit.stats.n_used,
                           coverage_deg=fit.coverage_deg, sigma_diameter=2 * fit.sigma_radius,
                           sigma_center=fit.sigma_center, warnings=list(fit.warnings))
            return HoleFeature.from_result(h, self.doc.auto_name("hole"))
        if kind == "hole_cyl":
            h = hole_from_cylinder(fit, ref_plane)
            f = HoleFeature.from_result(h, self.doc.auto_name("hole"))
            f.stats = fit.stats.to_dict()
            if ref_plane is None:
                f.warnings.append("基準平面が指定されていないため、内壁の軸方向端を穴中心としました。"
                                  "穴のある平面をツリーで選択してから実行すると、軸と平面の交点を求めます。")
            return f
        raise ValueError(kind)

    def present_candidate(self, cand: FitCandidate):
        """候補を確認パネルとプレビューに表示する（正常で確認省略設定ならそのまま採用）."""
        self.discard_candidate(render=False)
        self.pending = cand
        log.info("フィット候補: %s / 判定 %s / %s", cand.kind, cand.report.label,
                 " / ".join(i.code for i in cand.report.issues) or "問題なし")
        thr = self.qthr()
        if cand.status == STATUS_OK and not thr.show_panel_when_ok:
            self.adopt_pending(ADOPT)
            return
        self.viewer.show_candidate(cand)
        self.review_panel.show_candidate(cand, self.fmt())
        self.review_dock.show()
        self.review_dock.raise_()
        msg = {STATUS_OK: "フィット結果: 正常。確認パネルで『採用』してください。",
               STATUS_REVIEW: "フィット結果: 要確認。判定理由を確認し、必要なら『暫定採用』（理由の入力が必要）。",
               STATUS_REJECT: "フィット結果: 不適切。この結果は登録できません。『再選択』してください。"}
        self.set_guide(msg.get(cand.status, ""))

    def discard_candidate(self, render=True):
        self.pending = None
        self.viewer.clear_candidate(render=render)
        self.review_panel.show_candidate(None, None)

    def adopt_pending(self, mode, reason=""):
        cand = self.pending
        if cand is None:
            return None
        try:
            objs = adopt(self.doc, cand, mode, reason)
        except (QualityRejectedError, AdoptionError) as e:
            self.warn("採用できません", str(e))
            return None
        self.discard_candidate()
        self.tree.select_ids([objs[0].id])
        f = objs[0]
        extra = ""
        if hasattr(f, "diameter"):
            extra = f" / φ{self.fmt().length(f.diameter)}"
        self._report_fit(f, extra)
        return objs

    # ---- 確認パネルのボタン --------------------------------------------------
    def on_review_adopt(self):
        self.adopt_pending(ADOPT)

    def on_review_provisional(self):
        cand = self.pending
        if cand is None:
            return
        text = cand.report.text()
        reason, ok = QtWidgets.QInputDialog.getMultiLineText(
            self, "暫定採用", f"{text}\n\n上記の警告を確認しました。暫定採用する理由を入力してください（必須）:", "")
        if not ok:
            return
        if not reason.strip():
            self.warn("暫定採用", "理由が入力されていないため、暫定採用しませんでした。")
            return
        self.adopt_pending(PROVISIONAL, reason)

    def on_review_reselect(self):
        self.discard_candidate()
        self.viewer.set_tool(SmartSelectTool(self.viewer))
        self.set_guide("再選択: 選択を修正してから、もう一度フィットを実行してください（Shift で追加 / Ctrl で解除）。")

    def on_review_refit(self):
        cand = self.pending
        if cand is None:
            return
        if cand.kind == "hole_section":
            fields = []
        else:
            fields = [("fit_threshold_mm", "フィットのインライア閾値 (0=自動)", "float",
                       cand.params.get("fit_threshold_mm") or 0.0, {"min": 0, "max": 100, "decimals": 4, "suffix": "mm"})]
        if cand.kind in ("cylinder", "hole_cyl", "circle", "sphere", "hole_section"):
            ov = cand.params.get("overrides", {})
            fields += [
                ("expected_d_min_mm", "予想直径の最小 (0=指定なし)", "float", ov.get("expected_d_min_mm", 0.0),
                 {"min": 0, "max": 1e5, "decimals": 3, "suffix": "mm"}),
                ("expected_d_max_mm", "予想直径の最大 (0=指定なし)", "float", ov.get("expected_d_max_mm", 0.0),
                 {"min": 0, "max": 1e5, "decimals": 3, "suffix": "mm"}),
            ]
        v = ParamDialog.ask(self, "再フィット", fields,
                            "同じ選択領域で再計算します。予想直径範囲は指定した場合のみ必須条件として判定に使います。")
        if v is None:
            return
        P, N, ids = cand.points, cand.params.get("normals"), cand.source_ids
        overrides = {k: v[k] for k in ("expected_d_min_mm", "expected_d_max_mm") if k in v}
        if v.get("fit_threshold_mm"):
            overrides["fit_threshold_mm"] = v["fit_threshold_mm"]
        extra = cand.params.get("extra", {})
        self.discard_candidate()
        if cand.kind == "hole_section":
            self._run_hole_section(extra["plane"], extra["mesh"], extra["pick"], overrides)
        else:
            self._fit_kind(cand.kind, P, N, ids, overrides, extra)

    def on_review_cancel(self):
        self.discard_candidate()
        self.set_guide("フィット結果を破棄しました（正式な要素は追加していません）。")

    def on_review_details(self):
        cand = self.pending
        if cand is None:
            return
        rep = cand.report
        body = rep.text() + "\n\n--- 評価指標 ---\n" + json.dumps(rep.to_dict()["metrics"], ensure_ascii=False, indent=1) \
            + "\n\n--- 使用した判定閾値 ---\n" + json.dumps(rep.thresholds, ensure_ascii=False, indent=1) \
            + f"\n\n判定アルゴリズム v{rep.version} / {rep.evaluated_at}" \
            + "\n選択領域: " + json.dumps(cand.selection, ensure_ascii=False)
        ReportDialog("フィット結果の詳細", body, self).exec()

    # ------------------------------------------------------------------
    # コマンド
    # ------------------------------------------------------------------
    def cmd_fit_plane(self):
        sel = self._selection_or_warn()
        if sel is not None:
            self._fit_kind("plane", sel[0], sel[1], sel[2])

    def cmd_fit_cylinder(self):
        sel = self._selection_or_warn()
        if sel is not None:
            self._fit_kind("cylinder", sel[0], sel[1], sel[2])

    def cmd_fit_sphere(self):
        sel = self._selection_or_warn()
        if sel is not None:
            self._fit_kind("sphere", sel[0], sel[1], sel[2])

    def cmd_fit_circle(self):
        sel = self._selection_or_warn()
        if sel is not None:
            self._fit_kind("circle", sel[0], sel[1], sel[2])

    def cmd_hole_from_cylinder(self):
        sel = self._selection_or_warn()
        if sel is None:
            return
        planes = self.selected_objects("plane")
        extra = {"ref_plane": (planes[0].origin, planes[0].normal) if planes else None,
                 "extra_source_ids": [planes[0].id] if planes else []}
        self._fit_kind("hole_cyl", sel[0], sel[1], sel[2], None, extra)

    def _plane_and_mesh(self):
        planes = self.selected_objects("plane")
        if not planes:
            self.warn("平面を選択", "モデルツリーで穴のある平面（平面フィットの結果）を選択してください。")
            return None, None
        pl = planes[0]
        src = [self.doc.get(i) for i in pl.meta.get("source_ids", [])]
        mesh = next((o for o in src if o is not None and o.kind == "mesh"), None)
        if mesh is None:
            mesh = self.target_scan(("mesh",))
        return pl, mesh

    def cmd_hole_section(self):
        pl, mesh = self._plane_and_mesh()
        if pl is None or mesh is None:
            return
        depth = self.settings.hole_section_depth_mm

        def cb(pts):
            self._run_hole_section(pl, mesh, pts[0][0])
        self.viewer.set_tool(PickPointsTool(self.viewer, 1, cb, [f"『{pl.name}』上の穴の近くをクリック（断面深さ {depth} mm）"],
                                            snap=False))

    def _run_hole_section(self, pl, mesh, pick, overrides=None):
        overrides = dict(overrides or {})
        overrides.pop("fit_threshold_mm", None)
        thr = self.qthr(overrides)
        depth = self.settings.hole_section_depth_mm
        doc = self.doc

        def work(progress):
            try:
                h = hole_from_section(mesh.V, mesh.F, pl.origin, pl.normal, pick, depth)
            except Exception as e:  # noqa: BLE001
                return None, failed_report("circle", str(e), thr), None, None, None
            L = h.extra["loop_points"]
            c = h.extra["section_center"]
            rep = evaluate_circle(L, c, h.axis, h.diameter / 2, thr, h.extra.get("fit_threshold"))
            w = L - c
            hh = w @ h.axis
            res = np.hypot(np.linalg.norm(w - np.outer(hh, h.axis), axis=1) - h.diameter / 2, hh)
            inl = np.abs(res) <= float(rep.metrics.get("inlier_tol") or thr.inlier_tol_mm)
            return h, rep, res, inl, L

        def done(out):
            if self.doc is not doc:
                log.info("別のプロジェクトに切り替わったため、古いフィット結果を破棄しました")
                return
            h, rep, res, inl, L = out
            feat = None
            if h is not None:
                feat = HoleFeature.from_result(h, self.doc.auto_name("hole"))
                feat.meta = self.feature_meta([mesh.id, pl.id], {"section_depth": depth, "quality_overrides": overrides})
            cand = FitCandidate(kind="hole_section", report=rep, feature=feat, points=L, residuals=res,
                                inlier_mask=inl, source_ids=[mesh.id, pl.id], doc=doc,
                                selection={"pick": [float(x) for x in pick], "plane": pl.id},
                                params={"extra": {"plane": pl, "mesh": mesh, "pick": pick}, "overrides": overrides})
            self.present_candidate(cand)
        self.run("穴中心（断面）", work, on_done=done)

    def cmd_detect_holes(self):
        pl, mesh = self._plane_and_mesh()
        if pl is None or mesh is None:
            return
        v = ParamDialog.ask(self, "平面上の穴を自動検出", [
            ("depth", "断面深さ（平面から材料側へ）", "float", self.settings.hole_section_depth_mm,
             {"min": 0.01, "max": 1000, "suffix": "mm"}),
            ("dmin", "最小穴径", "float", 2.0, {"min": 0.01, "max": 1e4, "suffix": "mm"}),
            ("dmax", "最大穴径", "float", 200.0, {"min": 0.01, "max": 1e5, "suffix": "mm"}),
            ("tol", "真円からの許容偏差", "float", 0.2, {"min": 0.001, "max": 10, "suffix": "mm"}),
            ("crit", "検出した穴を『安全上重要』にする", "bool", False, None),
        ], f"対象: {mesh.name} / 平面: {pl.name}\n平面の少し内側で断面を取り、円形の閉ループを穴として検出します。\n"
           "検出した穴はそれぞれ品質判定され、『正常』のみ自動で採用します（要確認は確認のうえ暫定採用）。")
        if not v:
            return
        thr = self.qthr()
        doc = self.doc

        def work(progress):
            holes = detect_holes_on_plane(mesh.V, mesh.F, pl.origin, pl.normal, v["depth"], v["dmin"], v["dmax"],
                                          abs_tol=v["tol"])
            out = []
            for h in holes:
                progress.check()
                rep = evaluate_circle(h.extra["loop_points"], h.extra["section_center"], h.axis, h.diameter / 2, thr)
                out.append((h, rep))
            return out

        def done(res):
            if self.doc is not doc:
                return
            if not res:
                self.info("穴の自動検出", "穴が見つかりませんでした。断面深さ・許容偏差を調整してください。")
                return
            cands = []
            for h, rep in res:
                f = HoleFeature.from_result(h, "")
                f.name = self.doc.unique_name(f"穴 φ{h.diameter:.2f}")
                f.meta = self.feature_meta([mesh.id, pl.id], {"auto": True, **v})
                f.critical = v["crit"]
                cands.append(FitCandidate(kind="hole_section", report=rep, feature=f, source_ids=[mesh.id, pl.id],
                                          doc=doc, selection={"auto": True, "plane": pl.id}))
            ok = [c for c in cands if c.status == STATUS_OK]
            rev = [c for c in cands if c.status == STATUS_REVIEW]
            rej = [c for c in cands if c.status == STATUS_REJECT]
            items = [(c, ADOPT, "") for c in ok]
            if rev:
                lines = "\n".join(f"・{c.feature.name}: " + " / ".join(i.message for i in c.report.issues) for c in rev)
                reason, accepted = QtWidgets.QInputDialog.getMultiLineText(
                    self, "要確認の穴", f"次の {len(rev)} 個は『要確認』です:\n{lines}\n\n"
                    "暫定採用する場合は理由を入力して OK（空欄またはキャンセルで採用しない）:", "")
                if accepted and reason.strip():
                    items += [(c, PROVISIONAL, reason) for c in rev]
            for c in rej:
                log.warning("穴の自動検出: %s は不適切のため採用しません（%s）", c.feature.name,
                            " / ".join(i.message for i in c.report.issues))
            if items:
                objs = adopt_many(self.doc, items, f"穴の自動検出 ({len(items)} 個)")
                self.tree.select_ids([o.id for o in objs])
            self.set_guide(f"穴の自動検出: 検出 {len(cands)} 個 / 正常 {len(ok)} / 要確認 {len(rev)} / 不適切 {len(rej)}、"
                           f"採用 {len(items)} 個")
            log.info("穴の自動検出: %s", ", ".join(f"φ{c.feature.diameter:.3f}[{c.report.label}]" for c in cands))
        self.run("穴の自動検出", work, on_done=done)

    # ------------------------------------------------------------------
    def cmd_create_point(self):
        def cb(pts):
            p, oid, lab = pts[0]
            f = PointFeature(self.doc.auto_name("point"), p)
            f.meta = self.feature_meta([oid], {"picked_on": lab})
            src = self.doc.get(oid)
            if src is not None and hasattr(src, "quality") and src.kind != "point":
                inherit_quality(f, src, "（特徴点へのスナップ）")
            self.add_object(f, "基準点作成")
        self.viewer.set_tool(PickPointsTool(self.viewer, 1, cb, ["基準点を作る位置をクリック（特徴点にスナップ）"]))

    def cmd_point_3planes(self):
        planes = self.selected_objects("plane")
        if len(planes) != 3:
            self.warn("3平面を選択", "ツリーで平面を3つ選択してください。")
            return
        p = three_plane_intersection([(o.origin, o.normal) for o in planes])
        if p is None:
            self.warn("交点なし", "3平面の交点が定まりません（平行な平面が含まれています）。")
            return
        f = PointFeature(self.doc.auto_name("point"), p)
        f.meta = self.feature_meta([o.id for o in planes], {"method": "3平面の交点"})
        inherit_worst(f, planes)
        self.add_object(f, "3平面の交点")

    def cmd_axis_from_feature(self):
        objs = self.selected_objects(("cylinder", "hole"))
        if not objs:
            self.warn("要素を選択", "ツリーで円筒または穴を選択してください。")
            return
        new = []
        for o in objs:
            if o.kind == "cylinder":
                a, b = o.end_points()
                ax = AxisFeature(self.doc.unique_name(o.name + "_軸"), 0.5 * (a + b), o.axis_dir,
                                 max(o.length, o.diameter))
            else:
                ax = AxisFeature(self.doc.unique_name(o.name + "_軸"), o.center, o.axis, 2 * o.diameter)
            ax.stats = o.stats
            ax.meta = self.feature_meta([o.id])
            ax.critical = o.critical
            inherit_quality(ax, o)
            new.append(ax)
        self.doc.add(new, "基準軸作成")
        self.tree.select_ids([a.id for a in new])

    def cmd_axis_2points(self):
        def cb(pts):
            (p1, o1, _), (p2, o2, _) = pts
            d = p2 - p1
            if np.linalg.norm(d) < 1e-9:
                self.warn("基準軸", "2点が一致しています。")
                return
            ax = AxisFeature(self.doc.auto_name("axis"), 0.5 * (p1 + p2), normalize(d), float(np.linalg.norm(d)))
            ax.meta = self.feature_meta([o1, o2])
            srcs = [self.doc.get(o) for o in (o1, o2)]
            srcs = [o for o in srcs if o is not None and hasattr(o, "quality")]
            if srcs:
                inherit_worst(ax, srcs)
            self.add_object(ax, "基準軸作成（2点）")
        self.viewer.set_tool(PickPointsTool(self.viewer, 2, cb, ["軸の1点目をクリック", "軸の2点目をクリック"]))

    def cmd_axis_2planes(self):
        planes = self.selected_objects("plane")
        if len(planes) != 2:
            self.warn("2平面を選択", "ツリーで平面を2つ選択してください。")
            return
        a, b = planes
        r = plane_plane_intersection(a.origin, a.normal, b.origin, b.normal)
        if r is None:
            self.warn("交線なし", "2平面が平行なため交線がありません。")
            return
        p, d = r
        c = 0.5 * (a.center() + b.center())
        p = p + np.dot(c - p, d) * d
        size = float(max(np.max(a.extent[1] - a.extent[0]), np.max(b.extent[1] - b.extent[0])))
        ax = AxisFeature(self.doc.auto_name("axis"), p, d, size)
        ax.meta = self.feature_meta([a.id, b.id], {"method": "2平面の交線"})
        inherit_worst(ax, [a, b])
        self.add_object(ax, "2平面の交線")

    def cmd_fit_options(self):
        s = self.settings
        v = ParamDialog.ask(self, "フィッティング設定", [
            ("plane_method", "平面フィットの手法", "choice", s.plane_method,
             [("ransac", "RANSAC + 最小二乗（外れ値に強い）"), ("lsq", "最小二乗のみ")]),
            ("plane_threshold_mm", "平面のインライア閾値 (0=自動)", "float", s.plane_threshold_mm,
             {"min": 0, "max": 100, "suffix": "mm", "decimals": 4}),
            ("cylinder_threshold_mm", "円筒のインライア閾値 (0=自動)", "float", s.cylinder_threshold_mm,
             {"min": 0, "max": 100, "suffix": "mm", "decimals": 4}),
            ("ransac_max_iter", "RANSAC 最大反復", "int", s.ransac_max_iter, {"min": 10, "max": 100000}),
            ("hole_section_depth_mm", "穴断面の深さ", "float", s.hole_section_depth_mm, {"min": 0.01, "max": 1000, "suffix": "mm"}),
            ("exclude_artificial_in_fit", "人工面（穴埋め）を除外", "bool", s.exclude_artificial_in_fit, None),
            ("smart_angle_deg", "スマート選択の角度許容", "float", s.smart_angle_deg, {"min": 0.1, "max": 90, "suffix": "°"}),
        ], "自動閾値は残差の中央絶対偏差（MAD）から決定します。実際に使用した閾値は結果に記録されます。\n"
           "品質判定の基準は『フィッティング品質判定の設定』で変更できます。")
        if v:
            for k, val in v.items():
                setattr(s, k, val)
            s.save()

    def cmd_quality_settings(self):
        q = self.qthr()
        fields = [
            ("rms_review_mm", "RMS残差: 要確認", "float", q.rms_review_mm, {"min": 0.001, "max": 100, "decimals": 3, "suffix": "mm"}),
            ("rms_strong_mm", "RMS残差: 強い警告", "float", q.rms_strong_mm, {"min": 0.001, "max": 100, "decimals": 3, "suffix": "mm"}),
            ("inlier_tol_mm", "評価時のインライア判定距離", "float", q.inlier_tol_mm, {"min": 0.001, "max": 100, "decimals": 3, "suffix": "mm"}),
            ("inlier_ratio_review", "インライア率: 要確認（未満）", "float", q.inlier_ratio_review, {"min": 0, "max": 1, "decimals": 2}),
            ("inlier_ratio_strong", "インライア率: 強い警告（未満）", "float", q.inlier_ratio_strong, {"min": 0, "max": 1, "decimals": 2}),
            ("coverage_review_deg", "円周カバー角度: 要確認（未満）", "float", q.coverage_review_deg, {"min": 0, "max": 360, "suffix": "°"}),
            ("coverage_strong_deg", "円周カバー角度: 強い警告（未満）", "float", q.coverage_strong_deg, {"min": 0, "max": 360, "suffix": "°"}),
            ("axial_min_ratio", "軸方向の有効長さ / 半径 の下限", "float", q.axial_min_ratio, {"min": 0, "max": 10, "decimals": 2}),
            ("diameter_ratio_review", "直径 / 選択幅: 要確認（超）", "float", q.diameter_ratio_review, {"min": 1, "max": 1000, "decimals": 1}),
            ("diameter_ratio_strong", "直径 / 選択幅: 強い警告（超）", "float", q.diameter_ratio_strong, {"min": 1, "max": 1000, "decimals": 1}),
            ("sigma_d_review_mm", "直径の不確かさ(1σ): 要確認", "float", q.sigma_d_review_mm, {"min": 0.0001, "max": 100, "decimals": 4, "suffix": "mm"}),
            ("sigma_d_strong_mm", "直径の不確かさ(1σ): 強い警告", "float", q.sigma_d_strong_mm, {"min": 0.0001, "max": 100, "decimals": 4, "suffix": "mm"}),
            ("sigma_d_rel_review", "直径の相対不確かさ: 要確認", "float", q.sigma_d_rel_review, {"min": 0, "max": 1, "decimals": 4}),
            ("sigma_d_rel_strong", "直径の相対不確かさ: 強い警告", "float", q.sigma_d_rel_strong, {"min": 0, "max": 1, "decimals": 4}),
            ("sigma_axis_review_deg", "軸方向の不確かさ(1σ): 要確認", "float", q.sigma_axis_review_deg, {"min": 0, "max": 90, "decimals": 3, "suffix": "°"}),
            ("sigma_axis_strong_deg", "軸方向の不確かさ(1σ): 強い警告", "float", q.sigma_axis_strong_deg, {"min": 0, "max": 90, "decimals": 3, "suffix": "°"}),
            ("plane_improvement_min", "平面との比較: 残差改善比の下限", "float", q.plane_improvement_min, {"min": 1, "max": 100, "decimals": 2}),
            ("curvature_k", "曲率の有意性: 矢高 > k × ノイズ の k", "float", q.curvature_k, {"min": 0, "max": 100, "decimals": 1}),
            ("expected_d_min_mm", "予想直径の最小 (0=指定なし)", "float", q.expected_d_min_mm, {"min": 0, "max": 1e5, "decimals": 3, "suffix": "mm"}),
            ("expected_d_max_mm", "予想直径の最大 (0=指定なし)", "float", q.expected_d_max_mm, {"min": 0, "max": 1e5, "decimals": 3, "suffix": "mm"}),
            ("show_panel_when_ok", "正常時も確認画面を表示する", "bool", q.show_panel_when_ok, None),
            ("reset", "すべて初期値に戻す", "bool", False, None),
        ]
        v = ParamDialog.ask(self, "フィッティング品質判定の設定", fields,
                            "これらはソフトウェア上の暫定的な判定基準で、測定器の精度保証値ではありません。用途・部品サイズ・要求公差に応じて調整してください。\n"
                            "『正常時も確認画面を表示する』をオフにしても、要確認・不適切の結果は必ず確認画面が表示されます。")
        if not v:
            return
        if v.pop("reset", False):
            self.settings.quality = QualityThresholds().to_dict()
        else:
            q2 = QualityThresholds.from_dict({**q.to_dict(), **v})
            self.settings.quality = q2.to_dict()
        self.settings.save()
        self.set_guide("フィッティング品質判定の設定を保存しました。")
