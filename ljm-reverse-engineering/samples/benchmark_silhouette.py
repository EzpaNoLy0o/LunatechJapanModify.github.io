"""シルエット抽出の性能測定（10万 / 50万 / 100万 三角形のバンパー形状）.

    python samples/benchmark_silhouette.py

各サイズを別プロセスで実行し、処理時間とピークメモリを測る。
比較: 全三角形の union_all（10万のみ）と trimesh.path.polygons.projected。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = {"10万": (354, 143), "50万": (791, 317), "100万": (1118, 448)}


def peak_rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB
    except ImportError:
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 1e6  # Windows
        except Exception:
            return float("nan")


def child(label):
    sys.path.insert(0, ROOT)
    import numpy as np
    from ljm_re.core import silhouette as SIL
    from ljm_re.core import synthetic as S
    nu, nv = SIZES[label]
    b, _ = S.make_bumper(nu, nv)
    V, F = np.asarray(b.vertices), np.asarray(b.faces)
    base = peak_rss_mb()
    pl = SIL.make_plane("-Z")
    t = time.perf_counter()
    r = SIL.extract_silhouette(V, F, pl)
    t_precise = time.perf_counter() - t
    t = time.perf_counter()
    Vp, Fp = SIL.preview_mesh(V, F, 100000)
    rp = SIL.extract_silhouette(Vp, Fp, pl)
    t_prev = time.perf_counter() - t
    out = {"label": label, "n_tri": int(len(F)), "precise_s": round(t_precise, 2), "preview_s": round(t_prev, 2),
           "area": round(r.geometry.area, 2), "preview_area": round(rp.geometry.area, 2), "method": r.info["method"],
           "candidate_edges": r.info.get("n_candidate_edges"), "peak_mb": round(peak_rss_mb(), 0),
           "mesh_mb": round(base, 0)}
    import trimesh
    t = time.perf_counter()
    try:
        pr = trimesh.path.polygons.projected(trimesh.Trimesh(V, F, process=False), normal=[0, 0, 1], precise=True)
        out["trimesh_projected_s"] = round(time.perf_counter() - t, 2)
        out["trimesh_projected_area"] = round(float(pr.area), 2)
    except Exception as e:  # noqa: BLE001
        out["trimesh_projected_error"] = str(e)[:80]
    if label == "10万":
        t = time.perf_counter()
        u = SIL.extract_silhouette(V, F, pl, method="union_all")
        out["union_all_s"] = round(time.perf_counter() - t, 2)
        out["union_all_area"] = round(u.geometry.area, 2)
    print(json.dumps(out, ensure_ascii=False))


def main():
    rows = []
    for label in SIZES:
        r = subprocess.run([sys.executable, __file__, label], capture_output=True, text=True, cwd=ROOT)
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print(label, "失敗", r.stderr[-500:])
            continue
        rows.append(json.loads(line[-1]))
    print("| 三角形数 | 高精度抽出 | 高速プレビュー | ピークメモリ | 面積（高精度） | 面積（プレビュー） | trimesh.projected（参考） |")
    print("|---|---|---|---|---|---|---|")
    for d in rows:
        tp = (f"{d['trimesh_projected_s']} 秒 / 面積 {d['trimesh_projected_area']}" if "trimesh_projected_s" in d
              else d.get("trimesh_projected_error", ""))
        print(f"| {d['n_tri']:,} | {d['precise_s']} 秒 | {d['preview_s']} 秒 | {d['peak_mb']:.0f} MB | {d['area']} | "
              f"{d['preview_area']} | {tp} |")
    for d in rows:
        if "union_all_s" in d:
            print(f"\n参考: 全三角形の union_all（{d['n_tri']:,} 三角形）: {d['union_all_s']} 秒 / 面積 {d['union_all_area']}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1])
    else:
        main()
