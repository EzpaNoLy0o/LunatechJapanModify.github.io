"""フィット候補と正式採用（GUI 非依存）.

フィット結果はまず「候補」(FitCandidate) として作られ、品質判定を受ける。
正式な幾何要素としてドキュメントに登録できるのは adopt() を経た場合だけで、
不適切な候補はここで拒否する（GUI のボタン状態に依存しない内部での制限）。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core.quality import (STATUS_LABELS, STATUS_OK, STATUS_REJECT, STATUS_REVIEW, STATUS_UNEVALUATED,
                            QualityReport)

ADOPT = "adopted"
PROVISIONAL = "provisional"
DERIVED = "derived"
ADOPTION_LABELS = {ADOPT: "正式採用", PROVISIONAL: "暫定採用", DERIVED: "派生（元要素の判定を継承）", None: "—"}


class QualityRejectedError(Exception):
    """品質判定で不適切とされた候補・要素を使おうとした."""


class AdoptionError(Exception):
    """採用条件を満たしていない（例: 要確認の候補を理由なしで採用）."""


@dataclass
class FitCandidate:
    kind: str                              # cylinder / plane / sphere / circle / hole_cyl / hole_section
    report: QualityReport
    feature: Optional[object] = None       # 登録予定の要素（フィット失敗時は None）
    extra: list = field(default_factory=list)   # 一緒に登録する要素（例: 穴 + 円筒）
    points: Optional[np.ndarray] = None    # 評価に使った点（プレビュー用）
    residuals: Optional[np.ndarray] = None
    inlier_mask: Optional[np.ndarray] = None
    source_ids: list = field(default_factory=list)
    selection: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    doc: Optional[object] = None           # 候補を作ったドキュメント（別プロジェクトへの混入防止）

    @property
    def status(self) -> str:
        return self.report.status

    @property
    def can_adopt(self) -> bool:
        return self.feature is not None and self.status == STATUS_OK

    @property
    def can_provisional(self) -> bool:
        return self.feature is not None and self.status in (STATUS_OK, STATUS_REVIEW)


def selection_info(viewer_selection: dict, source_ids) -> dict:
    """選択領域の識別情報（どのデータのどの面/点か）."""
    out = {}
    for oid in source_ids:
        m = viewer_selection.get(oid)
        if m is None:
            continue
        idx = np.nonzero(np.asarray(m, bool))[0].astype(np.int64)
        out[oid] = {"count": int(len(idx)), "sha1": hashlib.sha1(idx.tobytes()).hexdigest()[:16]}
    return out


def quality_record(report: Optional[QualityReport], adoption: Optional[str], reason: str = "",
                   selection: Optional[dict] = None) -> dict:
    return {"report": None if report is None else report.to_dict(), "adoption": adoption,
            "reason": reason, "adopted_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "stale": False, "stale_reason": "", "selection": selection or {}}


def _check_adoptable(doc, cand: FitCandidate, mode: str, reason: str):
    if cand.doc is not None and cand.doc is not doc:
        raise AdoptionError("この候補は別のプロジェクトで作成されたため登録できません。")
    if cand.feature is None or cand.status == STATUS_REJECT:
        raise QualityRejectedError("品質判定が『不適切』の結果は正式な要素として登録できません。")
    if mode == ADOPT:
        if cand.status != STATUS_OK:
            raise AdoptionError("『要確認』の結果は暫定採用のみ可能です（理由の入力が必要）。")
    elif mode == PROVISIONAL:
        if not reason or not reason.strip():
            raise AdoptionError("暫定採用には理由の入力が必要です。")
        if cand.status not in (STATUS_OK, STATUS_REVIEW):
            raise QualityRejectedError("この結果は暫定採用できません。")
    else:
        raise ValueError(f"不明な採用モード: {mode}")


def adopt(doc, cand: FitCandidate, mode: str, reason: str = "", label: Optional[str] = None):
    """候補を正式な要素として登録する（Undo 可能）。条件を満たさなければ例外."""
    _check_adoptable(doc, cand, mode, reason)
    objs = [cand.feature] + list(cand.extra)
    for o in objs:
        o.quality = quality_record(cand.report, mode, reason.strip(), cand.selection)
    doc.add(objs, label or f"{cand.feature.name} を{'暫定' if mode == PROVISIONAL else ''}採用")
    return objs


def adopt_many(doc, items, label: str):
    """[(候補, モード, 理由), ...] をまとめて登録（1回の Undo）。1つでも条件外なら何も登録しない."""
    for cand, mode, reason in items:
        _check_adoptable(doc, cand, mode, reason)
    objs = []
    for cand, mode, reason in items:
        for o in [cand.feature] + list(cand.extra):
            o.quality = quality_record(cand.report, mode, (reason or "").strip(), cand.selection)
            objs.append(o)
    doc.add(objs, label)
    return objs


def quality_state(o) -> dict:
    """要素の品質状態: status / label / adoption / stale."""
    q = getattr(o, "quality", None) or {}
    rep = q.get("report") or {}
    status = rep.get("status", STATUS_UNEVALUATED) if rep else STATUS_UNEVALUATED
    adoption = q.get("adoption")
    stale = bool(q.get("stale"))
    if stale:
        label = "要再評価"
    else:
        label = STATUS_LABELS.get(status, status)
        if adoption == PROVISIONAL:
            label += "（暫定採用）"
    return {"status": status, "label": label, "adoption": adoption, "stale": stale}


def inherit_quality(target, source, note: str = ""):
    """派生要素（円筒→基準軸 等）へ元要素の品質判定を引き継ぐ."""
    q = getattr(source, "quality", None)
    if q is None:
        target.quality = None
        return
    nq = dict(q)
    nq["adoption"] = DERIVED if q.get("adoption") == ADOPT else q.get("adoption")
    nq["derived_from"] = source.id
    if note:
        nq["reason"] = (q.get("reason", "") + " " + note).strip()
    target.quality = nq


_WORST_ORDER = {"ok": 0, "unevaluated": 1, "provisional": 2, "stale": 3, "reject": 4}


def _usage_rank(o) -> int:
    try:
        return _WORST_ORDER[cad_usage_class(o)]
    except QualityRejectedError:
        return _WORST_ORDER["reject"]


def inherit_worst(target, sources):
    """複数の元要素から派生した要素: 最も状態の悪い元要素の判定を引き継ぐ."""
    srcs = [s for s in sources if s is not None and hasattr(s, "quality")]
    if not srcs:
        target.quality = None
        return
    worst = max(srcs, key=_usage_rank)
    inherit_quality(target, worst, f"（{len(srcs)} 要素から派生、最も悪い判定を継承）" if len(srcs) > 1 else "")


def mark_stale(o, reason: str):
    q = dict(getattr(o, "quality", None) or {"report": None, "adoption": None, "reason": "", "selection": {}})
    q["stale"] = True
    q["stale_reason"] = reason
    o.quality = q


def cad_usage_class(o) -> str:
    """CAD 生成の入力としての扱い: 'ok' / 'provisional' / 'review' / 'unevaluated' / 'stale'。
    不適切は例外（使用不可）。"""
    st = quality_state(o)
    if st["status"] == STATUS_REJECT:
        raise QualityRejectedError(f"『{o.name}』は品質判定が『不適切』のため CAD 形状の生成に使用できません。")
    if st["stale"]:
        return "stale"
    if st["status"] == STATUS_UNEVALUATED:
        return "unevaluated"
    if st["adoption"] == PROVISIONAL or st["status"] == STATUS_REVIEW:
        return "provisional"
    return "ok"


def is_quality_tracked(o) -> bool:
    return hasattr(o, "quality") and o.kind in ("plane", "cylinder", "hole", "sphere", "axis", "point")


USAGE_LABELS = {"ok": "正常（正式採用）", "provisional": "暫定採用/要確認", "unevaluated": "未評価",
                "stale": "要再評価", "reject": "不適切"}


def cad_quality_class(doc, cad, _seen=None) -> str:
    """CAD 形状の元になった幾何要素の状態のうち最も悪いもの（'ok' / 'provisional' / 'unevaluated' / 'stale' / 'reject'）.

    断面（メッシュから直接作った曲線）は品質判定の対象外のため 'ok' とみなす。
    """
    _seen = _seen or set()
    if cad.id in _seen:
        return "ok"
    _seen.add(cad.id)
    worst = "ok"
    srcs = list(cad.meta.get("source_ids", []))
    r = cad.recipe or {}
    for k in ("source", "a", "b"):
        if r.get(k):
            srcs.append(r[k])
    for sid in srcs:
        o = doc.get(sid)
        if o is None:
            continue
        if o.kind == "cad":
            c = cad_quality_class(doc, o, _seen)
        elif is_quality_tracked(o):
            try:
                c = cad_usage_class(o)
            except QualityRejectedError:
                c = "reject"
        else:
            continue
        if _WORST_ORDER[c] > _WORST_ORDER[worst]:
            worst = c
    return worst
