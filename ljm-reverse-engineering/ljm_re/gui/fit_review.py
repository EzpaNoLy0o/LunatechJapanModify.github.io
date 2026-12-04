"""フィット結果確認パネル: 品質判定の表示と、採用 / 暫定採用 / 再選択 / 再フィット / キャンセル."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.quality import STATUS_COLORS, STATUS_LABELS, STATUS_REJECT, STATUS_OK, STATUS_REVIEW

KIND_TITLES = {"cylinder": "円筒", "plane": "平面", "sphere": "球", "circle": "円（穴の縁）",
               "hole_cyl": "穴中心（内壁の円筒）", "hole_section": "穴中心（断面の円）"}

NA = "算出不可"


def _f(v, d=3, unit=""):
    if v is None:
        return NA
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return NA
    return f"{fv:.{d}f}" + (f" {unit}" if unit else "")


def metric_rows(cand, fmt):
    """確認パネルに表示する (項目, 値) の一覧。計算できない項目は『算出不可』."""
    r = cand.report
    m = r.metrics
    f = cand.feature
    L = fmt.length_decimals
    rows = [("フィット形状", KIND_TITLES.get(cand.kind, cand.kind)), ("品質判定", r.label)]
    if "diameter" in m:
        rows += [("直径", _f(m.get("diameter"), L, "mm")), ("半径", _f(m.get("radius"), L, "mm"))]
    if "axis_dir" in m:
        a = m["axis_dir"]
        rows.append(("軸方向ベクトル" if cand.kind != "circle" else "円の法線", ", ".join(f"{x:.5f}" for x in a)))
    if "normal" in m:
        rows.append(("法線ベクトル", ", ".join(f"{x:.5f}" for x in m["normal"])))
    rows += [
        ("RMS残差（インライア）", _f(m.get("rms"), 4, "mm")),
        ("最大残差（インライア）", _f(m.get("max_abs"), 4, "mm")),
        ("残差 95パーセンタイル", _f(m.get("p95"), 4, "mm")),
        ("選択全体の RMS 残差", _f(m.get("rms_all"), 4, "mm")),
        ("使用点数（インライア / 選択）", f"{m.get('n_inliers', NA)} / {m.get('n_points', NA)}" if "n_points" in m else NA),
        ("有効な独立サンプル数", NA if m.get("effective_samples") is None else str(m.get("effective_samples"))),
        ("インライア率", NA if m.get("inlier_ratio") is None else f"{m['inlier_ratio'] * 100:.1f} %"),
    ]
    if cand.kind in ("cylinder", "circle", "hole_cyl", "hole_section"):
        rows += [
            ("円周カバー角度", _f(m.get("coverage_deg"), 1, "°")),
            ("円周方向の点分布", NA if m.get("bin_coverage_deg") is None else
             f"点が存在する角度 {m['bin_coverage_deg']:.0f}°（{m.get('occupied_bins')}/{m.get('n_bins')} ビン）"),
        ]
    if cand.kind in ("cylinder", "hole_cyl"):
        rows += [("軸方向の有効長さ", _f(m.get("axial_length"), L, "mm"))]
    if "diameter" in m:
        rows += [("直径の推定不確かさ (1σ)", _f(m.get("sigma_d"), 4, "mm"))]
    if cand.kind in ("cylinder", "hole_cyl"):
        rows += [("軸方向の推定不確かさ (1σ)", _f(m.get("sigma_axis_deg"), 4, "°"))]
    if cand.kind == "plane":
        rows += [("法線の推定不確かさ (1σ)", _f(m.get("sigma_normal_deg"), 4, "°")),
                 ("選択範囲の縦横比", _f(m.get("aspect"), 1))]
    if cand.kind == "sphere":
        rows += [("観測された球冠の半角", _f(m.get("cap_half_angle_deg"), 1, "°"))]
    if "projected_width" in m:
        rows += [("軸直交方向の選択幅", _f(m.get("projected_width"), L, "mm")),
                 ("直径と選択幅の比率", _f(m.get("diameter_ratio"), 2))]
    if "plane_improvement" in m:
        cmp_name = "平面" if cand.kind in ("cylinder", "hole_cyl") else "直線"
        rows += [(f"{cmp_name}フィットとの比較",
                  f"{cmp_name}残差 {_f(m.get('plane_rms'), 4)} mm / 改善比 {_f(m.get('plane_improvement'), 2)} / "
                  f"矢高 {_f(m.get('sagitta'), 3)} mm / 曲率 {'有意' if m.get('curvature_significant') else '有意でない'}")]
    if cand.kind in ("cylinder", "hole_cyl"):
        rows += [("直径の判定", STATUS_LABELS[r.scope_status("diameter")]),
                 ("軸方向の判定", STATUS_LABELS[r.scope_status("axis")])]
    return rows


class FitReviewPanel(QtWidgets.QWidget):
    adoptRequested = QtCore.Signal()
    provisionalRequested = QtCore.Signal()
    reselectRequested = QtCore.Signal()
    refitRequested = QtCore.Signal()
    cancelRequested = QtCore.Signal()
    detailsRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.badge = QtWidgets.QLabel("—")
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        f = self.badge.font()
        f.setPointSizeF(f.pointSizeF() * 1.4)
        f.setBold(True)
        self.badge.setFont(f)
        self.badge.setMinimumHeight(34)
        lay.addWidget(self.badge)
        self.subtitle = QtWidgets.QLabel("")
        self.subtitle.setObjectName("hint")
        self.subtitle.setWordWrap(True)
        lay.addWidget(self.subtitle)
        self.table = QtWidgets.QTreeWidget()
        self.table.setHeaderLabels(["項目", "値"])
        self.table.setColumnWidth(0, 190)
        self.table.setAlternatingRowColors(True)
        self.table.setRootIsDecorated(False)
        lay.addWidget(self.table, 3)
        lab = QtWidgets.QLabel("判定理由・推奨する改善方法")
        lab.setObjectName("hint")
        lay.addWidget(lab)
        self.reasons = QtWidgets.QPlainTextEdit()
        self.reasons.setReadOnly(True)
        lay.addWidget(self.reasons, 2)
        note = QtWidgets.QLabel("※ 推定不確かさはフィッティング計算上の値で、スキャナーの測定精度ではありません。")
        note.setObjectName("hint")
        note.setWordWrap(True)
        lay.addWidget(note)
        grid = QtWidgets.QGridLayout()
        self.b_adopt = QtWidgets.QPushButton("採用")
        self.b_prov = QtWidgets.QPushButton("暫定採用…")
        self.b_resel = QtWidgets.QPushButton("再選択")
        self.b_refit = QtWidgets.QPushButton("再フィット…")
        self.b_cancel = QtWidgets.QPushButton("キャンセル")
        self.b_detail = QtWidgets.QPushButton("詳細情報")
        for i, b in enumerate((self.b_adopt, self.b_prov, self.b_resel, self.b_refit, self.b_cancel, self.b_detail)):
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        self.b_adopt.clicked.connect(self.adoptRequested)
        self.b_prov.clicked.connect(self.provisionalRequested)
        self.b_resel.clicked.connect(self.reselectRequested)
        self.b_refit.clicked.connect(self.refitRequested)
        self.b_cancel.clicked.connect(self.cancelRequested)
        self.b_detail.clicked.connect(self.detailsRequested)
        self.show_candidate(None, None)

    def show_candidate(self, cand, fmt):
        self.table.clear()
        self.reasons.clear()
        if cand is None:
            self.badge.setText("候補なし")
            self.badge.setStyleSheet(f"background:{STATUS_COLORS['unevaluated']}; color:white; border-radius:4px;")
            self.subtitle.setText("フィットを実行すると、正式登録の前にここで結果を確認します。")
            for b in (self.b_adopt, self.b_prov, self.b_resel, self.b_refit, self.b_cancel, self.b_detail):
                b.setEnabled(False)
            return
        st = cand.status
        col = STATUS_COLORS.get(st, STATUS_COLORS["unevaluated"])
        self.badge.setText(f"{STATUS_LABELS.get(st, st)}  —  {KIND_TITLES.get(cand.kind, cand.kind)}")
        self.badge.setStyleSheet(f"background:{col}; color:white; border-radius:4px; padding:4px;")
        sub = {STATUS_OK: "品質基準を満たしています。内容を確認して『採用』してください。",
               STATUS_REVIEW: "要確認です。判定理由を確認し、採用する場合は『暫定採用』で理由を記録してください。",
               STATUS_REJECT: "不適切と判定されました。この結果は正式な要素として登録できません。再選択してください。"}
        self.subtitle.setText(sub.get(st, ""))
        for k, v in metric_rows(cand, fmt):
            it = QtWidgets.QTreeWidgetItem([k, str(v)])
            if k == "品質判定":
                it.setForeground(1, QtGui.QBrush(QtGui.QColor(col)))
                fnt = it.font(1)
                fnt.setBold(True)
                it.setFont(1, fnt)
            if v == NA:
                it.setForeground(1, QtGui.QBrush(QtGui.QColor("#9aa0a6")))
            self.table.addTopLevelItem(it)
        self.reasons.setPlainText(cand.report.text() if cand.report.issues else "判定: 正常（問題は検出されませんでした）")
        self.b_adopt.setEnabled(cand.can_adopt)
        self.b_prov.setEnabled(cand.can_provisional and st != STATUS_OK)
        self.b_resel.setEnabled(True)
        self.b_refit.setEnabled(cand.params.get("refit_supported", True))
        self.b_cancel.setEnabled(True)
        self.b_detail.setEnabled(True)
