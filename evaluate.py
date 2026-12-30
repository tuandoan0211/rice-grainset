"""
Đánh giá trên tập test của GrainSet và trên ảnh nhiều hạt của GrainSet-raw.
  python evaluate.py single   (cần results/features_test.csv)
  python evaluate.py batch
"""
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import CODE_TO_LABEL, LABELS, RAW_ZIP, RESULTS, UNKNOWN
from src.dataset import decode
from src.rules import classify
from src.splits import split_batch


def scores(truth: pd.Series, pred: pd.Series) -> pd.DataFrame:
    rows = []
    for lab in LABELS:
        tp = int(((truth == lab) & (pred == lab)).sum())
        p = tp / max(int((pred == lab).sum()), 1)
        r = tp / max(int((truth == lab).sum()), 1)
        rows.append({"nhãn": lab, "số hạt": int((truth == lab).sum()), "precision": p, "recall": r,
                     "F1": 2 * p * r / (p + r) if p + r else 0.0})
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, pred: str, title: str) -> None:
    s = scores(df.label, df[pred])
    print(f"\n== {title}: {len(df)} hạt")
    print(f"accuracy {np.mean(df.label == df[pred]):.3f} | recall cân bằng {s['recall'].mean():.3f} | macro F1 {s['F1'].mean():.3f}")
    print(s.round(3).to_string(index=False))
    print(pd.crosstab(df.label, df[pred]).reindex(index=LABELS, columns=[*LABELS, UNKNOWN], fill_value=0).to_string())
    print("Theo mã GrainSet (tỷ lệ):")
    print(pd.crosstab(df.code, df[pred], normalize="index").round(2).to_string())


def single() -> None:
    df = pd.read_csv(RESULTS / "features_test.csv", encoding="utf-8-sig")
    rows = []
    for gid, g in df.groupby("id"):
        views = g.to_dict("records")
        rows.append({"id": gid, "code": views[0]["code"], "label": views[0]["label"],
                     "pred": classify(views)[0], "pred_1_goc": classify(views[:1])[0]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "predictions_test.csv", index=False, encoding="utf-8-sig")
    print(f"Tách hạt: IoU {df.iou.mean():.3f}, Dice {df.dice.mean():.3f}")
    report(out, "pred", "Tập test, dùng cả hai góc chụp")
    report(out, "pred_1_goc", "Tập test, chỉ một góc chụp")


def _align(t: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Khung trong XML của GrainSet-raw bị lệch một đoạn gần như không đổi trong cả ảnh
    (khoảng 50 px theo chiều dọc). Tìm một độ dịch chung (tối đa 120 px) được nhiều cặp
    khung cùng kích thước ủng hộ nhất rồi bù lại.
    """
    if not len(t) or not len(p):
        return t, np.zeros(2)
    delta = (p[None, :, :2] + p[None, :, 2:] / 2) - (t[:, None, :2] + t[:, None, 2:] / 2)
    same_size = np.abs(p[None, :, 2:] - t[:, None, 2:]).max(axis=2) <= 12
    d = delta[same_size & (np.abs(delta).max(axis=2) <= 120)]
    if not len(d):
        return t, np.zeros(2)
    votes = (np.abs(d[:, None] - d[None]).max(axis=2) <= 8)
    shift = np.median(d[votes[votes.sum(axis=1).argmax()]], axis=0)
    out = t.copy()
    out[:, :2] += shift
    return out, shift


def _batch_one(name: str) -> tuple[list[dict], dict]:
    import cv2
    from src.pipeline import analyze_image

    cv2.setNumThreads(1)
    code = name.split("/")[-2]
    with zipfile.ZipFile(RAW_ZIP) as z:
        img = decode(z.read(name))
        xml = next(n for n in z.namelist() if n.lower() == name.replace("/images/", "/xmls/").replace(".png", ".xml").lower())
        # File gốc ghi "F&S" mà không mã hóa dấu &, nên XML không hợp lệ.
        text = re.sub(r"&(?!\w+;)", "&amp;", z.read(xml).decode("utf-8"))
        objs = ET.fromstring(text.encode("utf-8")).iter("object")
        truth = [[int(float(o.find(f"bndbox/{k}").text)) for k in "xywh"] for o in objs]
    grains = analyze_image(img)["grains"]
    t = np.array(truth, float).reshape(-1, 4)
    p = np.array([[g[k] for k in "xywh"] for g in grains], float).reshape(-1, 4)
    t, shift = _align(t, p)
    ix = np.clip(np.minimum(t[:, None, 0] + t[:, None, 2], p[None, :, 0] + p[None, :, 2]) - np.maximum(t[:, None, 0], p[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(t[:, None, 1] + t[:, None, 3], p[None, :, 1] + p[None, :, 3]) - np.maximum(t[:, None, 1], p[None, :, 1]), 0, None)
    inter = ix * iy
    iou = inter / np.maximum((t[:, 2] * t[:, 3])[:, None] + (p[:, 2] * p[:, 3])[None] - inter, 1)
    rows, used = [], set()
    for ti, pi in sorted(np.argwhere(iou >= 0.5).tolist(), key=lambda q: -iou[q[0], q[1]]):
        if ti in {r["t"] for r in rows} or pi in used:
            continue
        used.add(pi)
        rows.append({"image": name.rsplit("/", 1)[1], "t": ti, "code": code, "label": CODE_TO_LABEL[code], "pred": grains[pi]["label"],
                     **{k: v for k, v in grains[pi].items() if k not in ("label", "contour", "grain_id")}})
    return rows, {"image": name.rsplit("/", 1)[1], "code": code, "truth": len(t), "detected": len(p), "matched": len(rows),
                  "dx": round(float(shift[0]), 1), "dy": round(float(shift[1]), 1)}


def batch() -> None:
    with zipfile.ZipFile(RAW_ZIP) as z:
        names = [n for n in z.namelist() if re.search(r"/images/rice/[^/]+/.+\.png$", n)]
    with ProcessPoolExecutor(4) as ex:
        parts = list(ex.map(_batch_one, names))
    det = pd.DataFrame([d for _, d in parts])
    det.to_csv(RESULTS / "batch_detection.csv", index=False, encoding="utf-8-sig")
    s = det[["truth", "detected", "matched"]].sum()
    print(f"{len(det)} ảnh | nhãn chuẩn {s.truth} hạt, máy tách {s.detected}, khớp {s.matched}")
    print(f"recall {s.matched / s.truth:.3f}, precision {s.matched / s.detected:.3f}, lệch đếm TB {np.abs(det.truth - det.detected).mean():.1f} hạt/ảnh")
    print("Độ dịch nhãn đã bù (px):", det[["dx", "dy"]].describe().loc[["min", "50%", "max"]].to_dict())
    print(det.groupby("code")[["truth", "detected", "matched"]].sum().to_string())
    df = pd.DataFrame([r for rows, _ in parts for r in rows]).drop(columns="t")
    df.insert(1, "part", split_batch(df))
    df.to_csv(RESULTS / "predictions_batch.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    report(df[df.part == "chấm"], "pred", "Ảnh nhiều hạt, phần chấm (không dùng để chọn ngưỡng)")
    report(df, "pred", "Ảnh nhiều hạt, tất cả")


if __name__ == "__main__":
    {"single": single, "batch": batch}[sys.argv[1] if len(sys.argv) > 1 else "single"]()
