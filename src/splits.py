"""Chia dữ liệu thành phần 'chọn' (chọn ngưỡng) và 'chấm' (chỉ để kiểm tra)."""
import pandas as pd


def split_kernels(df: pd.DataFrame) -> pd.Series:
    """Tập train từng hạt: chia đôi theo mã hạt, hai góc của một hạt luôn cùng phần."""
    return df["id"].map(lambda s: "chọn" if sum(map(ord, s)) % 2 == 0 else "chấm")


def split_batch(df: pd.DataFrame) -> pd.Series:
    """
    Ảnh nhiều hạt: chia theo lần chụp trong từng nhãn (ảnh trên và dưới luôn cùng phần).
    Tạp chất chỉ có một lần chụp nên phải chia theo nửa trái/phải của ảnh.
    """
    shot = df["image"].str.replace(r"_[UD]_p600s\.png$", "", regex=True)
    part = pd.Series("chấm", index=df.index)
    for code, idx in df.groupby("code").groups.items():
        shots = sorted(shot[idx].unique())
        if len(shots) == 1:
            part[idx] = (df.loc[idx, "x"] < df.loc[idx, "x"].median()).map({True: "chọn", False: "chấm"})
        else:
            part[idx] = shot[idx].isin(shots[: len(shots) // 2]).map({True: "chọn", False: "chấm"})
    return part
