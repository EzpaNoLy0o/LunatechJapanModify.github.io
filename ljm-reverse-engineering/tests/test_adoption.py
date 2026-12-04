"""候補の採用管理・保存/再読込・CAD 出力制限・データ変更時の状態管理（TEST-13〜15, 17, 18 のコア部分）."""
import json
import os
import zipfile

import numpy as np
import pytest

from ljm_re.core import mesh_ops
from ljm_re.core import synthetic as S
from ljm_re.core.fitting import fit_cylinder
from ljm_re.core.quality import STATUS_OK, STATUS_REJECT, STATUS_REVIEW, evaluate_cylinder
from ljm_re.model.candidate import (ADOPT, PROVISIONAL, AdoptionError, FitCandidate, QualityRejectedError,
                                   adopt, adopt_many, cad_quality_class, cad_usage_class, quality_state)
from ljm_re.model.document import Document
from ljm_re.model.objects import CadObject, CylinderFeature, MeshObject
from ljm_re.model.project_io import load_project, save_project


def make_cand(doc, kind="ok", mesh=None):
    if kind == "ok":
        P, N = S.partial_cylinder_points(50, 60, 360, 4000, 0.03, seed=1)
    elif kind == "review":
        P, N = S.partial_cylinder_points(50, 60, 45, 3000, 0.03, seed=2)
    else:
        P, N = S.partial_cylinder_points(90, 40, 120, 3000, 0.03, seed=3)
    f = fit_cylinder(P, N)
    if kind == "reject":
        rep = evaluate_cylinder(P, [0, 45 - 227.5, 0], [0, 0, 1.0], 227.5)
    else:
        rep = evaluate_cylinder(P, f.axis_point, f.axis_dir, f.radius, None, f.stats.threshold)
    feat = CylinderFeature.from_fit(f, f"円筒_{kind}")
    src = [mesh.id] if mesh is not None else []
    feat.meta = {"source_ids": src}
    return FitCandidate(kind="cylinder", report=rep, feature=feat, points=P, source_ids=src,
                        selection={"x": {"count": 1, "sha1": "abc"}}, doc=doc)


def test_13_core_adoption_rules():
    doc = Document()
    ok, rev, rej = make_cand(doc, "ok"), make_cand(doc, "review"), make_cand(doc, "reject")
    assert (ok.status, rev.status, rej.status) == (STATUS_OK, STATUS_REVIEW, STATUS_REJECT)
    # 不適切: 採用も暫定採用もできない（GUI に依存しない内部の制限）
    with pytest.raises(QualityRejectedError):
        adopt(doc, rej, ADOPT)
    with pytest.raises(QualityRejectedError):
        adopt(doc, rej, PROVISIONAL, "理由")
    # 要確認: 正式採用は不可、暫定採用は理由が必須
    with pytest.raises(AdoptionError):
        adopt(doc, rev, ADOPT)
    with pytest.raises(AdoptionError):
        adopt(doc, rev, PROVISIONAL, "  ")
    assert len(doc) == 0
    adopt(doc, rev, PROVISIONAL, "片側しかスキャンできないため。実測で確認予定")
    adopt(doc, ok, ADOPT)
    assert len(doc) == 2
    st = quality_state(rev.feature)
    assert st["adoption"] == PROVISIONAL and st["status"] == STATUS_REVIEW
    assert rev.feature.quality["reason"].startswith("片側")
    # 別プロジェクトの候補は登録できない
    other = Document()
    with pytest.raises(AdoptionError):
        adopt(other, make_cand(doc, "ok"), ADOPT)
    # まとめて採用: 1つでも条件外なら何も登録しない
    n = len(doc)
    with pytest.raises(QualityRejectedError):
        adopt_many(doc, [(make_cand(doc, "ok"), ADOPT, ""), (make_cand(doc, "reject"), ADOPT, "")], "まとめて")
    assert len(doc) == n


def test_15_undo_redo_restores_feature_and_quality():
    doc = Document()
    c = make_cand(doc, "review")
    adopt(doc, c, PROVISIONAL, "検討用")
    q = json.dumps(c.feature.quality, sort_keys=True)
    doc.undo()
    assert len(doc) == 0
    doc.redo()
    f = doc.objects("cylinder")[0]
    assert f is c.feature and json.dumps(f.quality, sort_keys=True) == q
    assert quality_state(f)["adoption"] == PROVISIONAL


def test_14_save_load_quality_and_old_format(jp_dir):
    doc = Document()
    a, b = make_cand(doc, "ok"), make_cand(doc, "review")
    adopt(doc, a, ADOPT)
    adopt(doc, b, PROVISIONAL, "実測予定")
    p = str(jp_dir / "品質.ljmre")
    save_project(doc, p)
    d2, _ = load_project(p)
    fa, fb = d2.get(a.feature.id), d2.get(b.feature.id)
    assert quality_state(fa)["status"] == STATUS_OK and quality_state(fa)["adoption"] == ADOPT
    assert quality_state(fb)["adoption"] == PROVISIONAL and fb.quality["reason"] == "実測予定"
    rep = fb.quality["report"]
    assert rep["thresholds"]["coverage_review_deg"] == 60.0 and rep["version"]
    assert [i["code"] for i in rep["issues"]] == [i.code for i in b.report.issues]
    assert fb.quality["selection"] == {"x": {"count": 1, "sha1": "abc"}}
    # 旧形式（v0.2.0: 品質情報なし）→ 未評価として読み込む（正常を自動付与しない）
    old = str(jp_dir / "旧形式.ljmre")
    with zipfile.ZipFile(p) as zi, zipfile.ZipFile(old, "w") as zo:
        for n in zi.namelist():
            data = zi.read(n)
            if n == "project.json":
                d = json.loads(data.decode("utf-8"))
                for o in d["objects"]:
                    o["data"].pop("quality", None)
                data = json.dumps(d, ensure_ascii=False).encode("utf-8")
            zo.writestr(n, data)
    d3, _ = load_project(old)
    st = quality_state(d3.get(a.feature.id))
    assert st["status"] == "unevaluated" and st["label"] == "未評価"


def test_17_cad_generation_restricted():
    occ = pytest.importorskip("ljm_re.cad.occ_backend")
    if not occ.available():
        pytest.skip("OCP なし")
    from ljm_re.cad import reconstruct as rc
    doc = Document()
    rej = make_cand(doc, "reject")
    # 不適切な候補は登録できないが、何らかの経路で不適切な要素があっても CAD 生成は内部で拒否
    feat = rej.feature
    from ljm_re.model.candidate import quality_record
    feat.quality = quality_record(rej.report, None)
    with pytest.raises(QualityRejectedError):
        rc.cylinder_to_shape(feat, "solid")
    from ljm_re.model.objects import HoleFeature
    h = HoleFeature("h", [0, 0, 0], [0, 0, 1], 10)
    h.quality = quality_record(rej.report, None)
    with pytest.raises(QualityRejectedError):
        rc.hole_to_shape(h, "cylinder")
    # 暫定採用 → CAD 生成は可能だが『暫定』として追跡される
    rev = make_cand(doc, "review")
    adopt(doc, rev, PROVISIONAL, "検討")
    assert cad_usage_class(rev.feature) == "provisional"
    s, recipe = rc.cylinder_to_shape(rev.feature, "solid")
    cad = CadObject("c", s, recipe)
    cad.meta = {"source_ids": [rev.feature.id]}
    doc.add(cad)
    assert cad_quality_class(doc, cad) == "provisional"
    ok = make_cand(doc, "ok")
    adopt(doc, ok, ADOPT)
    s2, r2 = rc.cylinder_to_shape(ok.feature, "face")
    cad2 = CadObject("c2", s2, r2)
    doc.add(cad2)
    assert cad_quality_class(doc, cad2) == "ok"
    # 由来を辿る（ブーリアン）: 最も悪い状態を継承
    cad3 = CadObject("b", s, {"type": "boolean", "a": cad.id, "b": cad2.id})
    doc.add(cad3)
    assert cad_quality_class(doc, cad3) == "provisional"


def test_18_data_change_marks_dependents_stale():
    doc = Document()
    tube = S.make_tube_mesh(50, 60, 64, 10)
    mesh = MeshObject("スキャン", tube.vertices, tube.faces)
    doc.add(mesh)
    c = make_cand(doc, "ok", mesh)
    adopt(doc, c, ADOPT)
    f = c.feature
    assert not quality_state(f)["stale"]
    # トリミング（メッシュ編集）→ 要再評価
    doc.modify(mesh.id, lambda o: o.set_geometry(*mesh_ops.remove_faces(o.V, o.F, np.arange(len(o.F)) < 10)), "トリミング")
    assert quality_state(f)["stale"] and quality_state(f)["label"] == "要再評価"
    assert cad_usage_class(f) == "stale"
    doc.undo()  # 1回の Undo でメッシュと状態の両方が戻る
    assert not quality_state(f)["stale"] and len(mesh.F) == len(tube.faces)
    # 全体を一緒に剛体移動 → 対応関係は保たれるので再評価不要
    T = np.eye(4)
    T[:3, 3] = [5, 0, 0]
    doc.transform(doc.ids(), T, "移動")
    assert not quality_state(f)["stale"]
    # メッシュだけ移動 → 要素と一致しなくなるので要再評価
    doc.transform([mesh.id], T, "メッシュのみ移動")
    assert quality_state(f)["stale"]
    doc.undo()
    assert not quality_state(f)["stale"]
    # スケール補正 → 一緒に拡大した要素も要再評価
    doc.scale(doc.ids(), 1.01)
    assert quality_state(f)["stale"] and "スケール" in f.quality["stale_reason"]
    doc.undo()
    assert not quality_state(f)["stale"]
    # 元データの削除 → 要再評価（Undo で元に戻る）
    doc.remove([mesh.id])
    assert quality_state(f)["stale"] and "削除" in f.quality["stale_reason"]
    doc.undo()
    assert mesh.id in doc and not quality_state(f)["stale"]
    # オリジナルに戻す（メッシュ編集）
    doc.modify(mesh.id, lambda o: o.restore_original(), "復元")
    assert quality_state(f)["stale"]
