"""シルエット抽出ツール（ダイアログ）と輪郭編集コマンド."""
from __future__ import annotations

import logging
import os
import time

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core import silhouette as SIL
from ..core.silhouette import DIRECTION_LABELS, Contour
from ..model.objects import SilhouetteObject
from .dialogs import ParamDialog, ReportDialog
from .viewer import PickPointsTool

log = logging.getLogger(__name__)


def _spin(lo, hi, val, dec=3, suffix=" mm"):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    return w


class SilhouetteDialog(QtWidgets.QDialog):
    """シルエット抽出の設定（非モーダル）."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("シルエット抽出（メッシュ正投影の外周輪郭）")
        self.setModal(False)
        self.setMinimumWidth(470)
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        lay.addLayout(form)
        self.mesh = QtWidgets.QComboBox()
        form.addRow("対象メッシュ", self.mesh)
        self.sel_only = QtWidgets.QCheckBox("選択領域のみ（選択ツールで選んだ面）")
        form.addRow("メッシュ選択範囲", self.sel_only)
        self.direction = QtWidgets.QComboBox()
        for k in ("-Z", "+Z", "-Y", "+Y", "-X", "+X", "camera", "custom"):
            self.direction.addItem(DIRECTION_LABELS[k], k)
        form.addRow("投影方向", self.direction)
        cv = QtWidgets.QHBoxLayout()
        self.cx, self.cy, self.cz = (_spin(-1, 1, v, 4, "") for v in (0.0, 0.0, -1.0))
        for w in (self.cx, self.cy, self.cz):
            cv.addWidget(w)
        self.custom_box = QtWidgets.QWidget()
        self.custom_box.setLayout(cv)
        form.addRow("任意方向（視点側を向くベクトル）", self.custom_box)
        self.conv = QtWidgets.QComboBox()
        self.conv.addItem("ワールド座標を維持（Fusion の基準平面に重ねる。推奨）", "world")
        self.conv.addItem("見たままの向き（図面として自然な向き。底面図は Y が反転）", "view")
        form.addRow("2D 座標（DXF）", self.conv)
        pl = QtWidgets.QHBoxLayout()
        self.plane_auto = QtWidgets.QCheckBox("自動（視点側の端）")
        self.plane_auto.setChecked(True)
        self.plane_pos = _spin(-1e6, 1e6, 0.0)
        pl.addWidget(self.plane_auto)
        pl.addWidget(self.plane_pos)
        form.addRow("投影基準平面の位置", pl)
        hl = QtWidgets.QHBoxLayout()
        self.clip_on = QtWidgets.QCheckBox("範囲で切り取る")
        self.clip_lo = _spin(-1e6, 1e6, 0.0)
        self.clip_hi = _spin(-1e6, 1e6, 100.0)
        for w in (self.clip_on, QtWidgets.QLabel("最小"), self.clip_lo, QtWidgets.QLabel("最大"), self.clip_hi):
            hl.addWidget(w)
        self.clip_label = QtWidgets.QLabel("")
        self.clip_label.setObjectName("hint")
        form.addRow("高さ範囲", hl)
        form.addRow("", self.clip_label)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("外周のみ", "outer")
        self.mode.addItem("穴を含む全輪郭", "all")
        self.mode.addItem("最大輪郭のみ", "largest")
        form.addRow("外周抽出モード", self.mode)
        self.min_area = _spin(0, 1e7, 1.0, 3, " mm²")
        form.addRow("ノイズ除去（これ未満の輪郭を除去）", self.min_area)
        self.tol = _spin(0, 100, 0.1, 4)
        form.addRow("簡略化許容誤差", self.tol)
        self.spline = QtWidgets.QCheckBox("スプライン化する（許容誤差は簡略化と同じ）")
        form.addRow("スプライン化", self.spline)
        self.offset = _spin(-1e4, 1e4, 0.0)
        form.addRow("オフセット距離（+ 外側 / − 内側）", self.offset)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.status.setObjectName("hint")
        lay.addWidget(self.status)
        bl = QtWidgets.QGridLayout()
        self.b_prev = QtWidgets.QPushButton("高速プレビュー")
        self.b_ext = QtWidgets.QPushButton("高精度抽出")
        self.b_2d = QtWidgets.QPushButton("2D 表示")
        self.b_3d = QtWidgets.QPushButton("3D 表示")
        self.b_close = QtWidgets.QPushButton("閉じる")
        for i, b in enumerate((self.b_prev, self.b_ext, self.b_2d, self.b_3d, self.b_close)):
            bl.addWidget(b, i // 3, i % 3)
        lay.addLayout(bl)
        self.b_ext.setDefault(True)
        self.b_prev.clicked.connect(lambda: win._safe(lambda: self.run(precise=False)))
        self.b_ext.clicked.connect(lambda: win._safe(lambda: self.run(precise=True)))
        self.b_2d.clicked.connect(lambda: win._safe(self.view2d))
        self.b_3d.clicked.connect(lambda: win._safe(win.viewer.view_3d))
        self.b_close.clicked.connect(self.close)
        self.direction.currentIndexChanged.connect(self._dir_changed)
        self.mesh.currentIndexChanged.connect(self._dir_changed)
        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self):
        cur = self.mesh.currentData()
        self.mesh.blockSignals(True)
        self.mesh.clear()
        for o in self.win.doc.objects("mesh"):
            self.mesh.addItem(o.name, o.id)
        sel = [o.id for o in self.win.selected_objects("mesh")] + list(self.win.viewer.selection)
        for oid in [cur] + sel:
            i = self.mesh.findData(oid)
            if i >= 0:
                self.mesh.setCurrentIndex(i)
                break
        self.mesh.blockSignals(False)
        self._dir_changed()

    def _mesh(self):
        return self.win.doc.get(self.mesh.currentData())

    def _dir_changed(self, *_):
        d = self.direction.currentData()
        self.custom_box.setEnabled(d == "custom")
        m = self._mesh()
        try:
            plane = self.plane(probe=True)
        except Exception:
            return
        ax = "XYZ"[int(np.argmax(np.abs(plane.clip_axis)))] if d in ("+X", "-X", "+Y", "-Y", "+Z", "-Z") else "投影方向"
        if m is not None and len(m.V):
            c = m.V @ plane.clip_axis
            self.clip_label.setText(f"範囲の基準軸: {ax}（メッシュの範囲 {c.min():.2f} 〜 {c.max():.2f} mm）")
            if not self.clip_on.isChecked():
                self.clip_lo.setValue(float(np.floor(c.min())))
                self.clip_hi.setValue(float(np.ceil(c.max())))
            h = m.V @ plane.n
            if self.plane_auto.isChecked():
                self.plane_pos.setValue(float(h.max()))
        self.sel_only.setEnabled(m is not None and m.id in self.win.viewer.selection)
        if not self.sel_only.isEnabled():
            self.sel_only.setChecked(False)

    def plane(self, probe=False):
        d = self.direction.currentData()
        cam = self.win.viewer.plotter.camera
        camera = (np.array(cam.direction), np.array(cam.up))
        custom = (self.cx.value(), self.cy.value(), self.cz.value())
        pl = SIL.make_plane(d, self.conv.currentData(), 0.0, camera, custom)
        m = self._mesh()
        if self.plane_auto.isChecked() and m is not None and len(m.V):
            off = float((m.V @ pl.n).max())
        else:
            off = self.plane_pos.value()
        pl.origin = pl.n * off
        return pl

    def view2d(self):
        pl = self.plane()
        m = self._mesh()
        self.win.viewer.view_plane(pl, None if m is None else m.V.mean(0))

    def params(self):
        return {"direction": self.direction.currentData(), "convention": self.conv.currentData(),
                "mode": self.mode.currentData(), "min_area": self.min_area.value(), "tol": self.tol.value(),
                "spline": self.spline.isChecked(), "offset": self.offset.value(),
                "clip": [self.clip_lo.value(), self.clip_hi.value()] if self.clip_on.isChecked() else None,
                "selection_only": self.sel_only.isChecked() and self.sel_only.isEnabled()}

    def run(self, precise=True):
        m = self._mesh()
        if m is None or len(m.F) == 0:
            self.win.warn("シルエット抽出", "対象のメッシュがありません。STL などを読み込んでください。")
            return
        p = self.params()
        if p["clip"] and p["clip"][0] >= p["clip"][1]:
            self.win.warn("シルエット抽出", "高さ範囲の最小値は最大値より小さくしてください。")
            return
        plane = self.plane()
        mask = self.win.viewer.selection.get(m.id) if p["selection_only"] else None
        nF = int(mask.sum()) if mask is not None else len(m.F)
        if precise:
            need = SIL.estimate_memory_bytes(nF)
            avail = SIL.available_memory_bytes()
            if avail is not None and need > 0.8 * avail:
                if not self.win.confirm("メモリ不足の可能性", f"必要メモリの概算 {need / 1e9:.1f} GB に対して空きメモリが "
                                        f"{avail / 1e9:.1f} GB です。選択領域のみの処理や高速プレビューを推奨します。続行しますか？"):
                    return
        self.win.run_silhouette(m, plane, mask, p, precise, self)


class SilhouetteCommands:
    _sil_dialog = None

    def _build_silhouette_actions(self, A):
        A("sil_tool", "シルエット抽出…", self.cmd_silhouette_tool, "Ctrl+Shift+P",
          "メッシュを任意方向から正投影して外周輪郭を 2D スケッチとして抽出（BRep 変換なし）")
        A("sil_simplify", "シルエット: 簡略化…", self.cmd_sil_simplify)
        A("sil_spline", "シルエット: スプライン化…", self.cmd_sil_spline)
        A("sil_offset", "シルエット: オフセット…", self.cmd_sil_offset)
        A("sil_delete", "シルエット: 輪郭を削除…", self.cmd_sil_delete)
        A("sil_split", "シルエット: 輪郭を分割（クリック）", self.cmd_sil_split)
        A("sil_section", "シルエット: 区間を抽出（2点クリック）", self.cmd_sil_section)
        A("sil_connect", "シルエット: 開曲線の端点を接続…", self.cmd_sil_connect)
        A("sil_symmetry", "シルエット: 左右対称化…", self.cmd_sil_symmetry)
        A("sil_reset", "シルエット: 編集をリセット", self.cmd_sil_reset)
        A("sil_measure", "シルエット: 計測・形状偏差", self.cmd_sil_measure)
        A("sil_2d", "シルエット: 2D 表示", self.cmd_sil_2d)
        A("sil_3d", "シルエット: 3D 表示", lambda: self.viewer.view_3d())
        A("sil_dxf", "シルエットを DXF 出力…", self.cmd_sil_dxf)

    # ------------------------------------------------------------------
    def cmd_silhouette_tool(self):
        if self._sil_dialog is None:
            self._sil_dialog = SilhouetteDialog(self)
        self._sil_dialog.refresh()
        self._sil_dialog.show()
        self._sil_dialog.raise_()

    def run_silhouette(self, mesh, plane, mask, p, precise, dialog=None):
        doc = self.doc
        V, F = mesh.V, mesh.F

        def work(progress):
            t0 = time.perf_counter()
            if precise:
                res = SIL.extract_silhouette(V, F, plane, mask, p["clip"], p["mode"], p["min_area"],
                                             progress=progress)
            else:
                Vp, Fp = SIL.preview_mesh(V, F, 100000, mask)
                res = SIL.extract_silhouette(Vp, Fp, plane, None, p["clip"], p["mode"], p["min_area"],
                                             progress=progress)
            res.info["seconds"] = round(time.perf_counter() - t0, 2)
            edited, splines, labels = self._post_edit(res.contours, p) if precise else (None, None, [])
            return res, edited, splines, labels

        def done(out):
            if self.doc is not doc:
                return
            res, edited, splines, labels = out
            if not res.contours:
                self.viewer.clear_silhouette_preview()
                self.warn("シルエット抽出", "輪郭が得られませんでした。投影方向・高さ範囲・ノイズ除去の設定を確認してください。")
                return
            info = res.info
            msg = (f"{'高精度' if precise else '高速プレビュー'}: {len(res.contours)} 輪郭 / 面積 {info.get('geom_area', 0):.1f} mm² / "
                   f"{info.get('n_triangles', 0):,} 三角形 / {info.get('seconds')} 秒 / 方式 {info.get('method')}")
            if dialog is not None:
                dialog.status.setText(msg)
            self.set_guide(msg)
            if not precise:
                self.viewer.show_silhouette_preview(plane, res.contours)
                return
            self.viewer.clear_silhouette_preview(render=False)
            o = SilhouetteObject(self.doc.unique_name(f"シルエット {p['direction']} {mesh.name}"))
            o.plane = plane
            o.original = [c.copy() for c in res.contours]
            o.edited = [c.copy() for c in edited]
            o.splines = splines
            o.edits = labels
            o.spec = {**p, "precise": True, "source_unit": getattr(mesh, "source_unit", "mm"),
                      "source_mesh": mesh.name, "prep": res.prep}
            o.info = dict(info)
            o.meta = self.feature_meta([mesh.id], {"silhouette": p})
            self.add_object(o, "シルエット抽出")
            log.info("シルエット抽出: %s", msg)
        self.run("シルエット抽出" if precise else "シルエットのプレビュー", work, on_done=done)

    @staticmethod
    def _post_edit(contours, p):
        cs = [c.copy() for c in contours]
        labels = []
        if p.get("tol", 0) > 0:
            cs = SIL.simplify_contours(cs, p["tol"])
            labels.append(f"簡略化 {p['tol']:g}mm")
        if p.get("offset", 0):
            cs = SIL.offset_contours(cs, p["offset"])
            labels.append(f"オフセット {p['offset']:+g}mm")
        splines = [None] * len(cs)
        if p.get("spline"):
            splines = SilhouetteCommands._splines(cs, max(p.get("tol", 0.1), 0.01))
            labels.append("スプライン化")
        return cs, splines, labels

    @staticmethod
    def _splines(contours, tol):
        from ..core.sketch_fit import fit_spline_2d
        out = []
        for c in contours:
            try:
                out.append(fit_spline_2d(c.points, c.closed, tol, max_ctrl=400).to_dict() if len(c.points) >= 4 else None)
            except Exception as e:  # noqa: BLE001
                log.warning("スプライン化できない輪郭があります: %s", e)
                out.append(None)
        return out

    # ---- 編集 -------------------------------------------------------------
    def _target_sil(self):
        objs = self.selected_objects("silhouette")
        if objs:
            return objs[0]
        all_ = self.doc.objects("silhouette")
        if len(all_) == 1:
            return all_[0]
        self.warn("シルエットを選択", "モデルツリーでシルエット輪郭を選択してください。" if all_ else
                  "シルエットがありません。『シルエット抽出…』で作成してください。")
        return None

    def _apply_edit(self, sil, contours, label, splines=None):
        if not contours:
            self.warn("シルエット編集", "編集結果の輪郭が空になりました。設定を確認してください。")
            return
        self.doc.modify(sil.id, lambda o: o.set_edited(contours, label, splines), f"シルエット: {label}")
        dev = SIL.contours_deviation(sil.original, sil.edited).get("hausdorff")
        self.set_guide(f"{sil.name}: {label}（元輪郭との最大偏差 {self.fmt().length(dev)} mm）")

    def cmd_sil_simplify(self):
        sil = self._target_sil()
        if sil is None:
            return
        v = ParamDialog.ask(self, "輪郭の簡略化", [
            ("tol", "許容誤差", "float", 0.1, {"min": 0.0001, "max": 100, "decimals": 4, "suffix": "mm"}),
            ("src", "対象", "choice", "edited", [("edited", "編集後の輪郭"), ("original", "元輪郭から作り直す")]),
        ], "Douglas-Peucker 法（位相を保持）。簡略化後に元輪郭との最大偏差を表示します。")
        if not v:
            return
        src = sil.edited if v["src"] == "edited" else sil.original
        cs = SIL.simplify_contours(src, v["tol"])
        n0, n1 = sum(len(c.points) for c in src), sum(len(c.points) for c in cs)
        self._apply_edit(sil, cs, f"簡略化 {v['tol']:g}mm ({n0:,}→{n1:,} 点)")

    def cmd_sil_spline(self):
        sil = self._target_sil()
        if sil is None:
            return
        v = ParamDialog.ask(self, "スプライン化", [
            ("tol", "許容誤差", "float", 0.1, {"min": 0.001, "max": 100, "decimals": 4, "suffix": "mm"})],
            "編集後の各輪郭を3次 Bスプラインで近似します（DXF の SPLINE 出力に使用）。")
        if not v:
            return
        sp = self._splines(sil.edited, v["tol"])
        errs = [d["max_error"] for d in sp if d]
        self._apply_edit(sil, sil.edited, f"スプライン化 {v['tol']:g}mm（最大誤差 {max(errs) if errs else 0:.4f}mm）", sp)

    def cmd_sil_offset(self):
        sil = self._target_sil()
        if sil is None:
            return
        v = ParamDialog.ask(self, "オフセット", [
            ("d", "距離（+ 外側 / − 内側）", "float", 5.0, {"min": -1e4, "max": 1e4, "decimals": 3, "suffix": "mm"}),
            ("join", "角の処理", "choice", "round", [("round", "丸め"), ("mitre", "とがり（マイター）"), ("bevel", "面取り")]),
        ], "閉輪郭は外周を外側へ（穴は逆方向へ）、開曲線は進行方向左側を + としてオフセットします。")
        if not v:
            return
        self._apply_edit(sil, SIL.offset_contours(sil.edited, v["d"], v["join"]), f"オフセット {v['d']:+g}mm")

    def _contour_choices(self, sil):
        out = []
        for i, c in enumerate(sil.edited):
            kind = {"outer": "外周", "hole": "穴", "open": "開曲線"}.get(c.role, c.role)
            out.append((i, f"{i + 1}: {kind} 長さ {c.length():.1f}mm / 点 {len(c.points)}"))
        return out

    def cmd_sil_delete(self):
        sil = self._target_sil()
        if sil is None or not sil.edited:
            return
        v = ParamDialog.ask(self, "輪郭の削除", [("i", "削除する輪郭", "choice", 0, self._contour_choices(sil))])
        if v is None:
            return
        cs = [c for k, c in enumerate(sil.edited) if k != v["i"]]
        sp = [d for k, d in enumerate(sil.splines or [None] * len(sil.edited)) if k != v["i"]]
        self._apply_edit(sil, cs, f"輪郭 {v['i'] + 1} を削除", sp)

    def _nearest(self, sil, world_pt):
        q = sil.plane.to_2d(np.asarray(world_pt, float)[None])[0]
        best = None
        for ci, c in enumerate(sil.edited):
            if len(c.points) == 0:
                continue
            d = np.linalg.norm(c.points - q, axis=1)
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (float(d[k]), ci, k, q)
        return best

    def cmd_sil_split(self):
        sil = self._target_sil()
        if sil is None:
            return

        def cb(pts):
            a = self._nearest(sil, pts[0][0])
            b = self._nearest(sil, pts[1][0])
            if a is None or b is None or a[1] != b[1]:
                self.warn("輪郭の分割", "同じ輪郭上の2点をクリックしてください。")
                return
            c = sil.edited[a[1]]
            parts = SIL.split_contour(c, a[2], b[2] if b[2] != a[2] else None)
            cs = sil.edited[:a[1]] + parts + sil.edited[a[1] + 1:]
            self._apply_edit(sil, cs, f"輪郭 {a[1] + 1} を分割")
        self.viewer.set_tool(PickPointsTool(self.viewer, 2, cb, ["分割する位置 1 をクリック（輪郭の近く）",
                                                                "分割する位置 2 をクリック（同じ点なら1か所で開く）"],
                                            snap=False))

    def cmd_sil_section(self):
        sil = self._target_sil()
        if sil is None:
            return

        def cb(pts):
            a = self._nearest(sil, pts[0][0])
            b = self._nearest(sil, pts[1][0])
            if a is None or b is None or a[1] != b[1]:
                self.warn("区間の抽出", "同じ輪郭上の2点をクリックしてください。")
                return
            v = ParamDialog.ask(self, "区間の抽出", [
                ("which", "閉曲線の場合", "choice", "short", [("short", "短い側"), ("long", "長い側")]),
                ("only", "抽出した区間だけを残す", "bool", True, None)])
            if v is None:
                return
            c = sil.edited[a[1]]
            seg = SIL.extract_section(c, c.points[a[2]], c.points[b[2]], v["which"])
            cs = [seg] if v["only"] else sil.edited + [seg]
            self._apply_edit(sil, cs, f"区間抽出（輪郭 {a[1] + 1}, 長さ {seg.length():.1f}mm）")
        self.viewer.set_tool(PickPointsTool(self.viewer, 2, cb, ["区間の始点をクリック（輪郭の近く）", "区間の終点をクリック"],
                                            snap=False))

    def cmd_sil_connect(self):
        sil = self._target_sil()
        if sil is None:
            return
        v = ParamDialog.ask(self, "開曲線の端点接続", [
            ("tol", "接続する端点間の最大距離", "float", 1.0, {"min": 0, "max": 1e4, "decimals": 3, "suffix": "mm"}),
            ("close", "1本で端点が近い場合は閉じる", "bool", True, None)])
        if not v:
            return
        self._apply_edit(sil, SIL.connect_open_ends(sil.edited, v["tol"], v["close"]), f"端点接続 {v['tol']:g}mm")

    def cmd_sil_symmetry(self):
        sil = self._target_sil()
        if sil is None:
            return
        m = SIL.contour_metrics(sil.edited)
        v = ParamDialog.ask(self, "左右対称化", [
            ("axis", "対称軸の位置（2D の X 座標）", "float", 0.0, {"min": -1e6, "max": 1e6, "decimals": 3, "suffix": "mm"}),
            ("keep", "元にする側", "choice", "positive", [("positive", "X が大きい側（+側）"), ("negative", "X が小さい側（−側）")]),
        ], f"現在の X 範囲: {m['u_range'][0]:.2f} 〜 {m['u_range'][1]:.2f} mm。ワールド座標維持なら X=0 が車両中心線の場合に便利です。"
           if m.get("u_range") else "")
        if not v:
            return
        self._apply_edit(sil, SIL.symmetrize_contours(sil.edited, v["axis"], v["keep"]),
                         f"左右対称化（X={v['axis']:g}, {'+側' if v['keep'] == 'positive' else '−側'}基準）")

    def cmd_sil_reset(self):
        sil = self._target_sil()
        if sil is None:
            return
        self.doc.modify(sil.id, lambda o: (o.set_edited(o.original, "リセット"), setattr(o, "edits", [])),
                        "シルエット: 編集をリセット")

    def cmd_sil_measure(self):
        sil = self._target_sil()
        if sil is None:
            return
        L = self.fmt().length
        lines = [f"{sil.name}  投影方向 {sil.spec.get('direction')}  2D座標 {sil.plane.convention}", ""]
        for title, cs in (("元輪郭", sil.original), ("編集後輪郭", sil.edited)):
            m = SIL.contour_metrics(cs)
            lines.append(f"■ {title}: {m['n']} 本 / 全長 {L(m['length'])} mm / 面積 {L(m['area'])} mm² / "
                         f"最大幅 {L(m['width'])} mm / 最大奥行き {L(m['depth'])} mm")
            for i, c in enumerate(cs):
                lines.append(f"   {i + 1}: {c.role:5s} {'閉' if c.closed else '開'}  長さ {L(c.length())}  面積 {L(c.area())}  "
                             f"点 {len(c.points)}")
        dev = SIL.contours_deviation(sil.original, sil.edited)
        lines += ["", f"元輪郭 ⇔ 編集後: 最大偏差（ハウスドルフ距離）{L(dev.get('hausdorff'))} mm"]
        if len(sil.original) == len(sil.edited):
            for i, (a, b) in enumerate(zip(sil.original, sil.edited)):
                d = SIL.contour_deviation(a, b)
                lines.append(f"   輪郭 {i + 1}: 最大 {L(d['hausdorff'])} / 頂点の平均 {L(d['mean_vertex'])} mm")
        lines += ["", "編集履歴: " + (" → ".join(sil.edits) or "なし")]
        ReportDialog("シルエットの計測・形状偏差", "\n".join(lines), self).exec()

    def cmd_sil_2d(self):
        sil = self._target_sil()
        if sil is None:
            return
        b = sil.bounds_points()
        self.viewer.view_plane(sil.plane, None if b is None else b.mean(0))

    def cmd_sil_dxf(self):
        from ..io.dxf_export import export_silhouette_dxf, silhouette_sidecar
        sil = self._target_sil()
        if sil is None:
            return
        v = ParamDialog.ask(self, "シルエットを DXF 出力", [
            ("fmt", "曲線の形式", "choice", "lwpolyline", [("lwpolyline", "LWPOLYLINE（折れ線）"),
                                                       ("spline", "SPLINE（スプライン）"), ("both", "両方（別レイヤー）")]),
            ("orig", "元輪郭も出力（レイヤー SIL_ORIGINAL）", "bool", True, None),
        ], "単位 mm・原寸 1:1。座標は投影平面の 2D 座標です（ワールド座標維持なら Fusion の基準平面にそのまま重なります）。\n"
           "投影平面の原点・軸は同名の *_silhouette.json に記録します。")
        if not v:
            return
        p = self.ask_save("シルエット DXF", "DXF (*.dxf)", f"silhouette_{sil.spec.get('direction', '').replace('+', 'p').replace('-', 'm')}.dxf")
        if not p:
            return
        if not p.lower().endswith(".dxf"):
            p += ".dxf"
        counts = export_silhouette_dxf(sil, p, v["fmt"], v["orig"], True)
        silhouette_sidecar(sil, os.path.splitext(p)[0] + "_silhouette.json", os.path.basename(p))
        self.set_guide(f"DXF 出力: {p}  {counts}")
        log.info("シルエット DXF 出力 %s %s", p, counts)
