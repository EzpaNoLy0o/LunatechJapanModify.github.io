"""GUI テスト: 起動・ファイル読込・主要ワークフロー・全ボタンの動作確認・保存/再読込.

ダイアログはテスト用に自動応答させる（キャンセル / 既定値で OK）。
Linux ではディスプレイ（xvfb-run 等）が必要。
"""
import logging
import os

import numpy as np
import pytest

from conftest import has_display

if not has_display():
    pytest.skip("GUI テストにはディスプレイが必要です（xvfb-run を使用してください）", allow_module_level=True)

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from ljm_re.core import synthetic as S  # noqa: E402
from ljm_re.io.mesh_io import export_mesh  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from ljm_re.app import create_app
    a = create_app()
    return a


class DialogBot:
    """ダイアログの自動応答とエラー記録."""

    def __init__(self, monkeypatch, tmpdir, accept=False):
        self.errors = []
        self.warnings = []
        self.tmpdir = str(tmpdir)
        self.accept = accept
        from ljm_re.gui import dialogs, main_window
        bot = self

        def ask(parent, title, fields, description=""):
            if not bot.accept:
                return None
            d = dialogs.ParamDialog(title, fields, parent, description)
            return d.values()
        monkeypatch.setattr(dialogs.ParamDialog, "ask", staticmethod(ask))
        monkeypatch.setattr(dialogs.ReportDialog, "exec", lambda self: 0)
        monkeypatch.setattr(dialogs.MountPointsDialog, "exec", lambda self: 0)
        monkeypatch.setattr(dialogs.ImportUnitDialog, "exec", lambda self: QtWidgets.QDialog.Accepted)
        W = main_window.MainWindow
        monkeypatch.setattr(W, "info", lambda self, t, x: None)
        monkeypatch.setattr(W, "warn", lambda self, t, x: bot.warnings.append((t, x)))
        monkeypatch.setattr(W, "error", lambda self, t, x, d="": bot.errors.append((t, x, d)))
        monkeypatch.setattr(W, "confirm", lambda self, t, x: bot.accept)

        def ask_save(self_, title, filt, default_name):
            return os.path.join(bot.tmpdir, default_name) if bot.accept else None
        monkeypatch.setattr(W, "ask_save", ask_save)
        monkeypatch.setattr(W, "ask_open", lambda self_, *a, **k: [] if k.get("multi") else None)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
        monkeypatch.setattr(QtWidgets.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor()))


@pytest.fixture
def win(app, monkeypatch, tmp_path):
    from ljm_re.gui.main_window import MainWindow
    from ljm_re.utils.settings import AppSettings
    monkeypatch.setattr(AppSettings, "save", lambda self: None)
    s = AppSettings()
    # v0.2.0 からの既存テストは「正常なフィットは即登録」の流れを前提にしているため、
    # 設定『正常時の確認画面を省略』を使う（要確認・不適切は省略されない）。確認パネルは専用テストで検証する。
    s.quality["show_panel_when_ok"] = False
    w = MainWindow(s)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    yield w
    w.doc.undo_stack.set_clean()
    w.runner.wait(30000)
    w.close()
    app.processEvents()


def _import_bracket(w, d):
    mesh, truth = S.make_bracket()
    p = os.path.join(str(d), "ブラケット.stl")
    export_mesh(p, mesh.vertices, mesh.faces)
    w.import_files([p], unit="mm", ask_unit=False)
    assert w.runner.wait(30000)
    return w.doc.objects("mesh")[0], truth


def test_startup_and_all_actions_connected(win):
    from PySide6.QtCore import QMetaMethod
    assert win.windowTitle().startswith("LJM Reverse Engineering")
    assert len(win.actions) >= 120
    for key, a in win.actions.items():
        sig = QMetaMethod.fromSignal(a.toggled if a.isCheckable() else a.triggered)
        assert a.isSignalConnected(sig), f"未接続のアクション: {key}"
    # 指定されたツールバーカテゴリ
    tabs = [win.ribbon.tabText(i) for i in range(win.ribbon.count())]
    assert tabs == ["ファイル", "編集", "表示", "スキャンデータ", "測定", "位置合わせ", "形状認識", "CAD再構築",
                    "エクスポート", "設定"]


def test_workflow_bracket(win, monkeypatch, jp_dir, app, caplog):
    caplog.set_level(logging.INFO)
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    m, truth = _import_bracket(win, jp_dir)
    from ljm_re.core.selection import region_grow
    # 上面: スマート選択 → 平面フィット
    f = m.topology.nearest_face([0, -30, 8])
    win.viewer.set_selection(m.id, region_grow(m.topology, f, 5.0), "replace")
    win.cmd_fit_plane()
    assert win.runner.wait(30000)
    top = win.doc.objects("plane")[-1]
    assert abs(top.normal[2]) > 0.999999 and abs(top.origin[2] - 8) < 1e-6
    # 側面 2 面 → 3-2-1 座標系用
    topo = m.topology
    for nrm in ([1, 0, 0], [0, -1, 0]):
        cand = np.nonzero(topo.face_normals @ np.array(nrm, float) > 0.999)[0]
        f = int(cand[np.argmax(topo.centroids[cand] @ np.array(nrm, float))])
        win.viewer.set_selection(m.id, region_grow(topo, f, 5.0), "replace")
        win.cmd_fit_plane()
        assert win.runner.wait(30000)
    planes = win.doc.objects("plane")
    assert len(planes) == 3
    # 穴の内壁 → 穴中心（内壁から, 基準平面 = 上面）
    c = m.topology.centroids
    wall = (np.hypot(c[:, 0] - 30, c[:, 1] - 25) < 8.5) & (c[:, 2] > 0.5) & (c[:, 2] < 7.5)
    win.viewer.set_selection(m.id, wall, "replace")
    win.tree.select_ids([top.id])
    win.cmd_hole_from_cylinder()
    assert win.runner.wait(30000)
    hole = win.doc.objects("hole")[-1]
    assert np.allclose(hole.center, [30, 25, 8], atol=1e-5) and abs(hole.diameter - 16) < 0.01
    # 円筒フィット
    win.cmd_fit_cylinder()
    assert win.runner.wait(30000)
    cyl = win.doc.objects("cylinder")[-1]
    assert abs(cyl.diameter - 16) < 0.01
    # 平面上の穴の自動検出（4個）
    win.tree.select_ids([top.id])
    win.cmd_detect_holes()
    assert win.runner.wait(30000)
    assert len(win.doc.objects("hole")) == 5
    # 要素間測定: 穴中心間
    holes = [h for h in win.doc.objects("hole") if h.meta.get("params", {}).get("auto")]
    win.tree.select_ids([holes[0].id, holes[1].id])
    win.cmd_measure_between()
    meas = win.doc.objects("measurement")[-1]
    assert meas.mtype == "hole_hole"
    exp = np.linalg.norm(holes[0].center - holes[1].center)
    assert meas.result["distance"] == pytest.approx(exp)
    # 平面間（平行でない → 角度90°）
    win.tree.select_ids([planes[0].id, planes[1].id])
    win.cmd_measure_between()
    assert win.doc.objects("measurement")[-1].result["angle"] == pytest.approx(90, abs=1e-6)
    # 3-2-1 座標系
    win.tree.select_ids([p.id for p in planes])
    win.cmd_cs_321()
    assert win.doc.objects("cs"), bot.warnings
    cs = win.doc.objects("cs")[-1]
    assert np.allclose(cs.frame.origin, [75, -40, 8], atol=1e-6)
    win.cmd_activate_cs_id(cs.id)
    assert win.doc.active_frame_name == cs.name
    # 2点間距離（ピックツール経由）
    win.cmd_measure_distance()
    tool = win.viewer.tool
    tool.points = [(np.array([0, 0, 0.0]), m.id, "a")]
    tool.callback(tool.points + [(np.array([3, 4, 0.0]), m.id, "b")])
    assert win.doc.objects("measurement")[-1].result["distance"] == pytest.approx(5)
    win.viewer.set_tool(None)
    # 断面 → スケッチ化 → 押し出し → STEP 出力（検証付き）
    win.tree.select_ids([m.id])
    win.cmd_section_axis()
    sec = win.doc.objects("section")[-1]
    assert len(sec.polylines) >= 1
    win.tree.select_ids([sec.id])
    win.cmd_sketch_lines_arcs()
    assert any(len(s) for s in sec.sketch)
    win.tree.select_ids([top.id, cyl.id])
    win.cmd_cad_from_features()
    assert len(win.doc.objects("cad")) == 2
    win.tree.select_ids([])
    win.cmd_export_step()
    assert win.runner.wait(60000)
    assert os.path.exists(os.path.join(str(jp_dir), "reconstruction.step"))
    assert os.path.exists(os.path.join(str(jp_dir), "reconstruction_datums.csv"))
    # CSV
    win.cmd_export_csv_features(None)
    assert os.path.exists(os.path.join(str(jp_dir), "coordinates.csv"))
    # Undo / Redo
    n = len(win.doc)
    win.cmd_undo()
    assert len(win.doc) == n - 1 or win.doc.undo_stack.can_redo
    win.cmd_redo()
    # 保存 → 新規 → 再読込
    p = os.path.join(str(jp_dir), "ワーク.ljmre")
    assert win.save_project(p)
    win.set_document(type(win.doc)())
    win.open_project(p)
    assert win.runner.wait(30000)
    assert len(win.doc.objects("hole")) == 5 and win.doc.active_cs_id == cs.id
    win.viewer.set_view("iso")
    win.viewer.screenshot(os.path.join(str(jp_dir), "screen.png"))
    assert not bot.errors, bot.errors
    errs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert not errs, errs


@pytest.mark.parametrize("accept", [False, True])
def test_every_action_runs_without_error(win, monkeypatch, jp_dir, app, accept, caplog):
    caplog.set_level(logging.INFO)
    """全アクションを実行（空のドキュメント / データ読込後）して例外が出ないことを確認."""
    bot = DialogBot(monkeypatch, jp_dir, accept=accept)
    skip = {"exit", "new", "open"}
    failed = []
    for key, a in win.actions.items():
        if key in skip or not a.isEnabled():
            continue
        n0 = len(bot.errors)
        a.trigger()
        win.runner.wait(60000)
        win.viewer.set_tool(None)
        app.processEvents()
        if len(bot.errors) > n0:
            failed.append(("empty", key, bot.errors[-1][1]))
    m, _ = _import_bracket(win, jp_dir)
    # 選択状態と各種要素を用意
    from ljm_re.core.selection import region_grow
    win.viewer.set_selection(m.id, region_grow(m.topology, m.topology.nearest_face([0, -30, 8]), 5.0), "replace")
    win.cmd_fit_plane()
    win.runner.wait(30000)
    for key, a in win.actions.items():
        if key in skip or not a.isEnabled():
            continue
        if key == "align_to_cs":
            continue
        win.tree.select_ids([o.id for o in win.doc.objects()[:2]])
        n0 = len(bot.errors)
        a.trigger()
        win.runner.wait(60000)
        if len(bot.errors) > n0:
            failed.append(("data", key, bot.errors[-1][1]))
        if win.viewer.tool is not None:
            win.viewer.set_tool(None)
        app.processEvents()
        if win.doc.get(m.id) is None:  # 削除系アクションの後は元に戻す
            win.cmd_undo()
    assert not failed, failed
    errs = [r.getMessage()[:300] for r in caplog.records if r.levelno >= logging.ERROR]
    assert not errs, errs


def test_viewer_picking_and_selection(win, monkeypatch, jp_dir, app):
    """画面座標からのピック・スマート選択・矩形選択（深度バッファで前面のみ）・スナップ."""
    from ljm_re.core.selection import project_to_display
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    m, _ = _import_bracket(win, jp_dir)
    v = win.viewer
    v.set_view("top")
    app.processEvents()
    mvp, size, cam = v._display_info()

    def disp(p):
        d = project_to_display(np.array([p], float), mvp, size)[0]
        return int(round(d[0])), int(round(d[1]))

    # ピック: 上面の点
    x, y = disp([0, -30, 8])
    r = v.pick_point(x, y, snap=False)
    assert r is not None and r[1] == m.id
    assert abs(r[0][2] - 8) < 0.5 and np.linalg.norm(r[0][:2] - [0, -30]) < 2
    # スマート選択 → 上面のみ（z=8）
    v.smart_select(x, y, "replace")
    sel = v.selection[m.id]
    assert np.allclose(m.topology.centroids[sel][:, 2], 8)
    # 矩形選択（前面のみ）: 上から見てベース全体を囲む → 上面の面は選ばれ、底面（z=0）は選ばれない
    x0, y0 = disp([-80, -45, 8])
    x1, y1 = disp([80, 35, 8])
    win.settings.rect_front_only = True
    v.rect_select((x0, y0, x1, y1), "replace")
    sel = v.selection[m.id]
    z = m.topology.centroids[sel][:, 2]
    assert (z > 7.9).sum() > 0 and (z < 0.1).sum() == 0
    win.settings.rect_front_only = False
    v.rect_select((x0, y0, x1, y1), "replace")
    z2 = m.topology.centroids[v.selection[m.id]][:, 2]
    assert (z2 < 0.1).sum() > 0  # 裏側も選択される
    # スナップ: 穴中心の近くをクリックすると穴中心に吸着
    from ljm_re.model.objects import HoleFeature
    h = HoleFeature("穴S", [30, 25, 8], [0, 0, 1], 16)
    win.doc.add(h)
    app.processEvents()
    hx, hy = disp([30, 25, 8])
    r = v.pick_point(hx + 4, hy + 3, snap=True)
    assert r is not None and r[1] == h.id and np.allclose(r[0], [30, 25, 8])
    # ブラシ
    v.brush_select(x, y, "replace")
    assert v.selection[m.id].sum() > 0
    v.clear_selection()
    assert not v.selection
    assert not bot.errors


def test_move_to_origin(win, monkeypatch, jp_dir, app):
    """原点へ移動: 外形中心 / 底面中心を原点へ平行移動し、Undo で戻せる."""
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    m, _ = _import_bracket(win, jp_dir)
    T = np.eye(4)
    T[:3, 3] = [100.0, -200.0, -300.0]
    win.doc.transform(win.doc.ids(), T, "遠くへ移動")
    V0 = m.V.copy()
    win.tree.select_ids([m.id])
    win.cmd_move_to_origin()  # 既定: 外形の中心
    lo, hi = m.V.min(0), m.V.max(0)
    assert np.allclose((lo + hi) / 2, 0, atol=1e-9)
    assert np.allclose(m.V - V0, m.V[0] - V0[0])  # 平行移動のみ
    win.cmd_undo()
    assert np.allclose(m.V, V0)
    # 底面の中心
    from ljm_re.gui import dialogs
    monkeypatch.setattr(dialogs.ParamDialog, "ask", staticmethod(
        lambda parent, title, fields, description="": {"ref": m.id, "mode": "bottom", "all": True}))
    win.cmd_move_to_origin()
    lo, hi = m.V.min(0), m.V.max(0)
    assert abs(lo[2]) < 1e-9 and np.allclose(((lo + hi) / 2)[:2], 0, atol=1e-9)
    assert not bot.errors


# ======================================================================
# v0.2.1 フィッティング品質判定・採用管理（TEST-12, 13, 15, 17, 19 の GUI 部分）
# ======================================================================

def _wait_cand(win):
    assert win.runner.wait(60000)
    return win.pending


def test_13_review_panel_adopt_reject_cancel(win, monkeypatch, jp_dir, app):
    from ljm_re.core.quality import STATUS_OK, STATUS_REJECT, STATUS_REVIEW
    from ljm_re.model.candidate import ADOPT, quality_state
    from ljm_re.gui.viewer import SmartSelectTool
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    win.settings.quality["show_panel_when_ok"] = True
    rp = win.review_panel
    n0 = len(win.doc)
    # 正常 → 採用ボタンのみ有効 → 採用
    P, N = S.partial_cylinder_points(50, 60, 360, 4000, 0.03, seed=1)
    win._fit_kind("cylinder", P, N, [])
    c = _wait_cand(win)
    assert c.status == STATUS_OK and len(win.doc) == n0          # 確認前は登録しない
    assert rp.b_adopt.isEnabled() and not rp.b_prov.isEnabled()
    assert len(win.viewer._cand_actors) > 0                       # 3D プレビュー
    assert "正常" in rp.badge.text()
    rp.b_detail.click()
    rp.b_adopt.click()
    assert len(win.doc) == n0 + 1 and win.pending is None and not win.viewer._cand_actors
    f_ok = win.doc.objects("cylinder")[-1]
    assert quality_state(f_ok)["adoption"] == ADOPT
    # 要確認 → 採用は無効、暫定採用は理由が必要
    P, N = S.partial_cylinder_points(50, 60, 45, 3000, 0.03, seed=2)
    win._fit_kind("cylinder", P, N, [])
    c = _wait_cand(win)
    assert c.status == STATUS_REVIEW
    assert not rp.b_adopt.isEnabled() and rp.b_prov.isEnabled()
    win.adopt_pending(ADOPT)                                       # 内部処理でも拒否される
    assert len(win.doc) == n0 + 1 and bot.warnings
    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(lambda *a, **k: ("", True)))
    rp.b_prov.click()                                              # 理由なし → 採用しない
    assert len(win.doc) == n0 + 1
    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText",
                        staticmethod(lambda *a, **k: ("円周45°のみ。後で実測確認", True)))
    rp.b_prov.click()
    assert len(win.doc) == n0 + 2
    f_rev = win.doc.objects("cylinder")[-1]
    assert quality_state(f_rev)["label"] == "要確認（暫定採用）"
    # 不適切（平面に円筒フィット）→ 採用・暫定採用とも無効、内部でも拒否
    p = S.plane_points(4000, 80, 0.05, seed=5)
    win._fit_kind("cylinder", p, np.tile([0, 0, 1.0], (len(p), 1)), [])
    c = _wait_cand(win)
    assert c.status == STATUS_REJECT and "不適切" in rp.badge.text()
    assert not rp.b_adopt.isEnabled() and not rp.b_prov.isEnabled()
    win.adopt_pending(ADOPT)
    win.adopt_pending("provisional", "強制")
    assert len(win.doc) == n0 + 2
    # キャンセル → 要素数は変わらない
    rp.b_cancel.click()
    assert win.pending is None and len(win.doc) == n0 + 2 and not win.viewer._cand_actors
    # 再選択 → 候補を破棄してスマート選択ツールへ
    win._fit_kind("cylinder", P, N, [])
    _wait_cand(win)
    rp.b_resel.click()
    assert win.pending is None and isinstance(win.viewer.tool, SmartSelectTool)
    win.viewer.set_tool(None)
    # 再フィット: 予想直径範囲を指定 → 範囲外は不適切
    P, N = S.partial_cylinder_points(50, 60, 360, 4000, 0.03, seed=1)
    win._fit_kind("cylinder", P, N, [])
    _wait_cand(win)
    from ljm_re.gui import dialogs
    monkeypatch.setattr(dialogs.ParamDialog, "ask", staticmethod(
        lambda parent, title, fields, description="": {"fit_threshold_mm": 0.0, "expected_d_min_mm": 60.0,
                                                       "expected_d_max_mm": 80.0}))
    rp.b_refit.click()
    c = _wait_cand(win)
    assert c.status == STATUS_REJECT and any(i.code == "EXPECTED_D" for i in c.report.issues)
    rp.b_cancel.click()
    assert len(win.doc) == n0 + 2
    # ツリー表示: 判定ラベル
    assert win.tree.items[f_rev.id].text(1).startswith("[要確認（暫定採用）]")
    assert not bot.errors, bot.errors


def test_15_undo_redo_after_adoption(win, monkeypatch, jp_dir, app):
    from ljm_re.model.candidate import quality_state
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    win.settings.quality["show_panel_when_ok"] = True
    P, N = S.partial_cylinder_points(50, 60, 360, 4000, 0.03, seed=1)
    win._fit_kind("cylinder", P, N, [])
    _wait_cand(win)
    win.review_panel.b_adopt.click()
    f = win.doc.objects("cylinder")[-1]
    q = dict(f.quality)
    win.cmd_undo()
    assert f.id not in win.doc
    win.cmd_redo()
    assert win.doc.get(f.id) is f and f.quality["report"] == q["report"]
    assert quality_state(f)["adoption"] == "adopted"
    assert not bot.errors


def test_12_artificial_faces_excluded_from_fit_and_quality(win, monkeypatch, jp_dir, app):
    from ljm_re.core.mesh_ops import FLAG_ARTIFICIAL, merge_meshes
    from ljm_re.model.objects import MeshObject
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    win.settings.quality["show_panel_when_ok"] = True
    tube = S.make_tube_mesh(50, 60, 96, 12)
    disk = S.make_plane_mesh(40, 10)                       # 穴埋めで生成された人工面を模擬
    disk.apply_translation([0, 0, 30])
    V, F, fl, _ = merge_meshes([(tube.vertices, tube.faces, None, None), (disk.vertices, disk.faces, None, None)])
    fl[len(tube.faces):] |= FLAG_ARTIFICIAL
    m = MeshObject("人工面つき", V, F)
    m.face_flags = fl
    win.doc.add(m)
    win.viewer.set_selection(m.id, np.ones(len(F), bool), "replace")
    win.settings.exclude_artificial_in_fit = True
    win.cmd_fit_cylinder()
    c = _wait_cand(win)
    assert len(c.points) == len(tube.vertices)              # 人工面の点は評価にも使わない
    assert c.status == "ok" and abs(c.feature.diameter - 50) < 1e-4
    win.on_review_cancel()
    win.settings.exclude_artificial_in_fit = False
    win.cmd_fit_cylinder()
    c2 = _wait_cand(win)
    assert len(c2.points) == len(V)
    assert c2.report.metrics["inlier_ratio"] < c.report.metrics["inlier_ratio"]
    win.on_review_cancel()
    assert not bot.errors


def test_17_export_restrictions_gui(win, monkeypatch, jp_dir, app):
    import json as _json
    from ljm_re.gui import dialogs, main_window
    from ljm_re.model.candidate import quality_state
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    win.settings.quality["show_panel_when_ok"] = True
    P, N = S.partial_cylinder_points(50, 60, 45, 3000, 0.03, seed=2)
    win._fit_kind("cylinder", P, N, [])
    _wait_cand(win)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(lambda *a, **k: ("検討用", True)))
    win.review_panel.b_prov.click()
    f = win.doc.objects("cylinder")[-1]
    assert quality_state(f)["adoption"] == "provisional"
    # 暫定要素から CAD: 警告で「いいえ」→ 作成しない / 「はい」→ 設計検討用として作成
    monkeypatch.setattr(main_window.MainWindow, "confirm", lambda self, t, x: False)
    win.tree.select_ids([f.id])
    win.cmd_cad_from_features()
    assert not win.doc.objects("cad")
    monkeypatch.setattr(main_window.MainWindow, "confirm", lambda self, t, x: True)
    win.tree.select_ids([f.id])
    win.cmd_cad_from_features()
    cad = win.doc.objects("cad")[-1]
    assert cad.recipe["quality_class"] == "provisional"
    # 製作用 STEP は拒否
    opts = {"axes": False, "holes": False, "datum": False, "schema": "AP214IS", "purpose": "production"}
    monkeypatch.setattr(dialogs.ParamDialog, "ask", staticmethod(lambda *a, **k: dict(opts)))
    win.tree.select_ids([cad.id])
    nw = len(bot.warnings)
    win.cmd_export_step()
    win.runner.wait(60000)
    assert len(bot.warnings) == nw + 1 and "製作用" in bot.warnings[-1][0]
    assert not os.path.exists(os.path.join(str(jp_dir), "reconstruction.step"))
    # 設計検討用は確認のうえ出力し、品質情報ファイルを付ける
    opts["purpose"] = "design"
    win.tree.select_ids([cad.id])
    win.cmd_export_step()
    assert win.runner.wait(60000)
    qp = os.path.join(str(jp_dir), "reconstruction_quality.json")
    assert os.path.exists(os.path.join(str(jp_dir), "reconstruction.step")) and os.path.exists(qp)
    q = _json.load(open(qp, encoding="utf-8"))
    assert q["purpose"] == "design" and q["items"][0]["usage_class"] == "provisional"
    assert q["items"][0]["sources"][0]["reason"] == "検討用"
    # CSV に品質判定と採用状態
    win.cmd_export_csv_features(None)
    import csv
    rows = list(csv.reader(open(os.path.join(str(jp_dir), "coordinates.csv"), encoding="utf-8-sig")))
    hdr = next(r for r in rows if r and r[0] == "種類")
    row = next(r for r in rows if r and r[1] == f.name)
    assert row[hdr.index("品質判定")] == "要確認（暫定採用）" and row[hdr.index("採用状態")] == "暫定採用"
    assert not bot.errors, bot.errors


def test_19_cancel_and_project_switch(win, monkeypatch, jp_dir, app):
    from ljm_re.model.document import Document
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    win.settings.quality["show_panel_when_ok"] = False
    P, N = S.partial_cylinder_points(50, 60, 360, 200000, 0.05, seed=3)
    # 計算中にプロジェクトを切り替え → 古い結果は新しいプロジェクトに追加されない
    win._fit_kind("cylinder", P, N, [])
    win.set_document(Document())
    assert win.runner.wait(60000)
    app.processEvents()
    assert win.pending is None and len(win.doc) == 0
    # キャンセル → 候補も要素も作られない
    win._fit_kind("cylinder", P, N, [])
    win.runner.cancel()
    assert win.runner.wait(60000)
    assert win.pending is None and len(win.doc) == 0
    # 連続実行: 計算中の2回目は受け付けない（警告）
    win._fit_kind("cylinder", P, N, [])
    nw = len(bot.warnings)
    win._fit_kind("cylinder", P, N, [])
    assert len(bot.warnings) == nw + 1 and "処理中" in bot.warnings[-1][0]
    assert win.runner.wait(60000)
    assert len(win.doc.objects("cylinder")) == 1   # 正常・確認省略設定 → 1つだけ登録
    # NaN を含む点群 → 例外で止まらず「不適切」の候補になる
    win.settings.quality["show_panel_when_ok"] = True
    Pn = P[:2000].copy()
    Pn[5] = np.nan
    win._fit_kind("cylinder", Pn, None, [])
    c = _wait_cand(win)
    assert c.status == "reject" and c.feature is None
    win.on_review_cancel()
    assert not bot.errors, bot.errors


# ======================================================================
# シルエット抽出（完了条件: STL → BOTTOM → バンパー外周 → DXF）
# ======================================================================

def test_silhouette_bumper_bottom_to_dxf(win, monkeypatch, jp_dir, app):
    import json as _json
    import ezdxf
    import shapely
    from ljm_re.core import silhouette as SIL
    bot = DialogBot(monkeypatch, jp_dir, accept=True)
    b, truth = S.make_bumper()
    p = os.path.join(str(jp_dir), "フロントバンパー.stl")
    export_mesh(p, b.vertices, b.faces)
    win.import_files([p], unit="mm", ask_unit=False)
    assert win.runner.wait(30000)
    m = win.doc.objects("mesh")[0]
    win.cmd_silhouette_tool()
    dlg = win._sil_dialog
    assert dlg.isVisible() and dlg.mesh.currentData() == m.id
    dlg.direction.setCurrentIndex(dlg.direction.findData("-Z"))   # BOTTOM
    dlg.run(precise=False)                                         # 高速プレビュー（登録しない）
    assert win.runner.wait(60000)
    assert win.viewer._silprev is not None and not win.doc.objects("silhouette")
    dlg.run(precise=True)                                          # 高精度抽出
    assert win.runner.wait(60000)
    sil = win.doc.objects("silhouette")[-1]
    assert win.viewer._silprev is None
    ref = SIL.extract_silhouette(b.vertices, b.faces, SIL.make_plane("-Z"))
    assert SIL.contour_metrics(sil.original)["area"] == pytest.approx(ref.geometry.area, rel=1e-9)
    assert SIL.contours_deviation(sil.original, sil.edited)["hausdorff"] <= 0.1 + 1e-6   # 既定の簡略化 0.1mm
    assert sil.spec["source_unit"] == "mm" and sil.info["method"] == "arrangement"
    dlg.view2d()
    assert win.viewer.plotter.camera.GetParallelProjection()
    dlg.b_3d.click()
    # 編集（既定値で実行）
    for cmd in (win.cmd_sil_simplify, win.cmd_sil_offset, win.cmd_sil_measure, win.cmd_sil_spline,
                win.cmd_sil_symmetry, win.cmd_sil_reset, win.cmd_sil_simplify):
        win.tree.select_ids([sil.id])
        cmd()
    assert sil.edits and "簡略化" in sil.edits[-1]
    # 区間抽出（2点クリックをシミュレート）→ Undo
    win.tree.select_ids([sil.id])
    win.cmd_sil_section()
    c = sil.edited[0]
    tool = win.viewer.tool
    tool.callback([(sil.plane.to_3d(c.points[[0]])[0], sil.id, ""), (sil.plane.to_3d(c.points[[len(c.points) // 4]])[0], sil.id, "")])
    assert len(sil.edited) == 1 and not sil.edited[0].closed
    win.cmd_undo()
    assert sil.edited[0].closed
    # DXF 出力（LWPOLYLINE, mm, ワールド座標維持）
    win.tree.select_ids([sil.id])
    win.cmd_sil_dxf()
    dxf = os.path.join(str(jp_dir), "silhouette_mZ.dxf")
    assert os.path.exists(dxf) and os.path.exists(os.path.join(str(jp_dir), "silhouette_mZ_silhouette.json"))
    doc = ezdxf.readfile(dxf)
    assert doc.header["$INSUNITS"] == 4
    ed = [e for e in doc.modelspace().query("LWPOLYLINE") if e.dxf.layer == "SIL_EDITED"]
    assert len(ed) == 1 and ed[0].closed
    pts = np.array([(x, y) for x, y, *_ in ed[0].get_points()])
    assert pts[:, 0].min() == pytest.approx(-900, abs=0.1) and pts[:, 0].max() == pytest.approx(900, abs=0.1)
    lo = np.asarray(b.vertices)[:, 1].min()
    hi = np.asarray(b.vertices)[:, 1].max()
    assert pts[:, 1].min() == pytest.approx(lo, abs=0.1) and pts[:, 1].max() == pytest.approx(hi, abs=0.1)
    side = _json.load(open(os.path.join(str(jp_dir), "silhouette_mZ_silhouette.json"), encoding="utf-8"))
    assert side["dxf_x_axis_world"] == [1.0, 0.0, 0.0] and side["units"] == "mm"
    # 保存・再読込
    pp = os.path.join(str(jp_dir), "シルエット.ljmre")
    assert win.save_project(pp)
    win.open_project(pp)
    assert win.runner.wait(30000)
    s2 = win.doc.objects("silhouette")[-1]
    assert SIL.contour_metrics(s2.original)["area"] == pytest.approx(ref.geometry.area, rel=1e-9)
    assert not bot.errors, bot.errors
