
# -*- coding: utf-8 -*-
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================
# 設定
# ============================
INPUT_PATH = os.path.join("point_data", "test.csv")  # あなたの点群CSV
IMG_W = 1280
IMG_H = 1280
CENTER_X = IMG_W / 2.0
CENTER_Y = IMG_H / 2.0
TOL = 1e-7
OUT_IMG_CENTERED = "ellipse_fit_centered.jpg"
OUT_IMG_IMAGE = "ellipse_fit_image.jpg"
OUT_LOG = "ellipse_fit_stats.txt"

# ============================
# 座標変換
#  画像座標 (左上原点, +y下) -> 数学座標 (中心原点, +y上)
#  x' = x - W/2,  y' = -(y - H/2)
# ============================
def image_to_math_coords(xy_img, w=IMG_W, h=IMG_H):
    xy_img = np.asarray(xy_img, float)
    xm = xy_img[:, 0] - w / 2.0
    ym = -(xy_img[:, 1] - h / 2.0)
    return np.column_stack([xm, ym])

def math_to_image_coords(xy_math, w=IMG_W, h=IMG_H):
    xy_math = np.asarray(xy_math, float)
    xi = xy_math[:, 0] + w / 2.0
    yi = -(xy_math[:, 1]) + h / 2.0
    return np.column_stack([xi, yi])

# ============================
# CSV 読み込み（pandas）
# ============================
def read_points_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"入力ファイルが見つかりません: {path}")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, delim_whitespace=True)
    cols = [c.strip().lower() for c in df.columns]
    df.columns = cols
    if ("x" in cols) and ("y" in cols):
        xy = df[["x", "y"]].to_numpy(dtype=float)
    else:
        xy = df.iloc[:, :2].to_numpy(dtype=float)
    return xy

# ============================
# MVEE（Khachiyan）: (x-c)^T A (x-c) <= 1
# A = (1/d) * inv( sum_i u_i (p_i - c)(p_i - c)^T )
# ============================
def mvee_2d(P, tol=TOL, max_iter=10000, jitter=1e-12):
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("P は (N,2) である必要があります")
    N, d = P.shape
    if N < 3:
        raise ValueError("3点未満では楕円を定義できません")
    if np.linalg.matrix_rank(P - P.mean(axis=0)) < 2:
        raise ValueError("点群が退化（ほぼ直線）。最小包含楕円は定義できません。")

    Q = np.column_stack([P, np.ones(N)]).T  # (3, N)
    u = np.full(N, 1.0 / N)

    for _ in range(max_iter):
        X = Q @ np.diag(u) @ Q.T
        X_inv = np.linalg.inv(X)
        # M_i = q_i^T X_inv q_i
        M = np.einsum("ij,jk,ki->i", Q.T, X_inv, Q)
        j = int(np.argmax(M))
        Mj = M[j]
        eps = (Mj - (d + 1)) / ((d + 1) * (Mj - 1.0))  # d+1（同次座標）での更新式
        if eps <= tol:
            break
        u = (1 - eps) * u
        u[j] += eps
    else:
        print("警告: MVEE が最大反復に達しました。tol を緩めるなど調整してください。")

    # 中心
    c = P.T @ u  # (2,)

    # 共分散っぽい和 S = Σ u_i (p_i - c)(p_i - c)^T
    S = np.zeros((d, d))
    for i in range(N):
        diff = (P[i] - c).reshape(d, 1)
        S += u[i] * (diff @ diff.T)

    # 数値安定化
    S += jitter * np.eye(d)

    # ★ 正しい式：A = (1/d) * inv(S)  （以前は 1/d が抜けて小さい楕円になっていました）
    A = np.linalg.inv(S) / d
    return c, A

# ============================
# A, c -> (a, b, theta), c
# ============================
def ellipse_params_from_A(A, c):
    eigvals, eigvecs = np.linalg.eigh(A)  # 対称
    order = np.argsort(eigvals)  # 小 -> 大
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    a = 1.0 / np.sqrt(eigvals[0])  # 長軸半径
    b = 1.0 / np.sqrt(eigvals[1])  # 短軸半径
    v = eigvecs[:, 0]
    theta = np.arctan2(v[1], v[0])  # x軸から反時計回り
    return float(a), float(b), float(theta), np.asarray(c, float)

def sample_ellipse(c, a, b, theta, n=720):
    t = np.linspace(0, 2*np.pi, n)
    ct, st = np.cos(theta), np.sin(theta)
    x = c[0] + a*np.cos(t)*ct - b*np.sin(t)*st
    y = c[1] + a*np.cos(t)*st + b*np.sin(t)*ct
    return np.column_stack([x, y])

def to_conic_coeffs(A, c):
    # (x-c)^T A (x-c) = 1 -> x^T A x - 2(Ac)^T x + c^T A c - 1 = 0
    Ac = A @ c
    D = -2.0 * Ac[0]
    E = -2.0 * Ac[1]
    F = c.T @ A @ c - 1.0
    A11 = A[0, 0]
    A12 = A[0, 1]
    A22 = A[1, 1]
    return (A11, 2.0*A12, A22, D, E, F)

# ============================
# 外接保証（全点が楕円内になるようスケール）
# A' = A / max_i ( (p_i-c)^T A (p_i-c) )
# ============================
def enforce_enclosure(P, c, A, margin=1e-9):
    diff = P - c
    vals = np.sum(diff @ A * diff, axis=1)  # (x-c)^T A (x-c)
    vmax = float(np.max(vals))
    scale = max(1.0, vmax + margin)
    A_adj = A / scale
    return A_adj, vals, vmax

# ============================
# 可視化
# ============================
def plot_centered_and_image(xy_img, c_math, a, b, theta,
                            out_centered=OUT_IMG_CENTERED, out_image=OUT_IMG_IMAGE):
    xy_math = image_to_math_coords(xy_img)
    ell = sample_ellipse(c_math, a, b, theta)

    # 中心原点系
    plt.figure(figsize=(8, 8), dpi=150)
    plt.scatter(xy_math[:, 0], xy_math[:, 1], s=6, c="#1f77b4", alpha=0.5, label="点群（中心原点）")
    plt.plot(ell[:, 0], ell[:, 1], c="crimson", lw=2.0, label="MVEE（最小面積包含楕円）")
    plt.scatter([c_math[0]], [c_math[1]], c="crimson", s=35, marker="x", label="中心")
    plt.axhline(0, color="gray", lw=0.7); plt.axvline(0, color="gray", lw=0.7)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True, ls="--", alpha=0.3)
    plt.title("中心原点座標系での点群と最小面積包含楕円")
    plt.xlabel("x（中心原点）"); plt.ylabel("y（中心原点, 上が+）")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_centered, bbox_inches="tight")
    plt.close()

    # 画像座標系
    ell_img = math_to_image_coords(ell)
    c_img = math_to_image_coords(c_math.reshape(1, 2))[0]
    plt.figure(figsize=(8, 8), dpi=150)
    plt.scatter(xy_img[:, 0], xy_img[:, 1], s=6, c="#1f77b4", alpha=0.5, label="点群（画像座標）")
    plt.plot(ell_img[:, 0], ell_img[:, 1], c="crimson", lw=2.0, label="MVEE")
    plt.scatter([c_img[0]], [c_img[1]], c="crimson", s=35, marker="x", label="中心")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.gca().invert_yaxis()
    plt.grid(True, ls="--", alpha=0.3)
    plt.title("画像座標系での点群と最小面積包含楕円")
    plt.xlabel("x（左→右）"); plt.ylabel("y（上→下）")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_image, bbox_inches="tight")
    plt.close()

# ============================
# ログ出力
# ============================
def write_log(path, xy_img, c_math, a, b, theta, A, conic, inside_ratio, vmax):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c_img = math_to_image_coords(c_math.reshape(1, 2))[0]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"楕円フィット（MVEE）ログ 生成: {now}\n")
        f.write(f"点数: {xy_img.shape[0]}\n")
        f.write(f"画像サイズ: {IMG_W} x {IMG_H}\n")
        f.write("\n[幾何パラメータ]\n")
        f.write("※中心原点（+Y上）系 / 画像座標（左上原点 +Y下）\n")
        f.write(f"中心（中心原点系） c = ({c_math[0]:.6f}, {c_math[1]:.6f})\n")
        f.write(f"中心（画像座標系）   c_img = ({c_img[0]:.6f}, {c_img[1]:.6f})\n")
        f.write(f"長軸 a = {a:.6f}\n")
        f.write(f"短軸 b = {b:.6f}\n")
        f.write(f"角度 θ (rad) = {theta:.6f}\n")
        f.write(f"角度 θ (deg) = {np.degrees(theta):.6f}\n")
        f.write(f"楕円面積 = {np.pi * a * b:.6f}\n")

        f.write("\n[行列表現 A（(x-c)^T A (x-c) <= 1）]\n")
        f.write(str(np.round(A, 6)) + "\n")

        f.write("\n[二次形式係数（Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0）]\n")
        f.write(f"A={conic[0]:.9f}, B={conic[1]:.9f}, C={conic[2]:.9f}, D={conic[3]:.9f}, E={conic[4]:.9f}, F={conic[5]:.9f}\n")

        f.write("\n[包含判定]\n")
        f.write(f"max( (x-c)^T A (x-c) ) = {vmax:.9f}\n")
        f.write(f"点が楕円内に入っている割合: {inside_ratio*100:.3f}%\n")

        f.write("\n[備考]\n")
        f.write("- A は (1/d) * inv(Σ u_i (p_i - c)(p_i - c)^T) で算出しています。\n")
        f.write("- 数値誤差に備え、max 値で割って外接を保証しています。\n")

# ============================
# メイン
# ============================
def main():
    # 1) 読込（画像座標）
    xy_img = read_points_csv(INPUT_PATH)

    # 2) 中心原点の数学座標へ
    P = image_to_math_coords(xy_img)

    # 3) MVEE
    c, A = mvee_2d(P, tol=TOL)

    # 4) 外接保証（全点が楕円内）
    A_adj, vals, vmax = enforce_enclosure(P, c, A, margin=1e-9)

    # 5) 楕円パラメータ
    a, b, theta, c_math = ellipse_params_from_A(A_adj, c)

    # 6) もう一度包含率（安全策後）
    diff = P - c_math
    val2 = np.sum(diff @ A_adj * diff, axis=1)
    inside_ratio = float(np.mean(val2 <= 1.0 + 1e-12))

    # 7) 二次形式係数
    conic = to_conic_coeffs(A_adj, c_math)

    # 8) プロット保存
    plot_centered_and_image(xy_img, c_math, a, b, theta,
                            out_centered=OUT_IMG_CENTERED,
                            out_image=OUT_IMG_IMAGE)

    # 9) ログ保存
    write_log(OUT_LOG, xy_img, c_math, a, b, theta, A_adj, conic, inside_ratio, vmax)

    # 10) 標準出力
    c_img = math_to_image_coords(c_math.reshape(1, 2))[0]
    print({
        "xc_centered": float(c_math[0]),
        "yc_centered": float(c_math[1]),
        "xc_image": float(c_img[0]),
        "yc_image": float(c_img[1]),
        "a": float(a),
        "b": float(b),
        "theta_rad": float(theta),
        "theta_deg": float(np.degrees(theta)),
        "area": float(np.pi * a * b),
        "inside_ratio": inside_ratio,
        "max_quadratic_before_enforce": vmax,
        "out_centered_jpg": OUT_IMG_CENTERED,
        "out_image_jpg": OUT_IMG_IMAGE,
        "out_log": OUT_LOG
    })

if __name__ == "__main__":
    main()
