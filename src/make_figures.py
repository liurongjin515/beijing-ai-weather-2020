"""生成论文所需六张图。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
VARS = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
COLOR = {"graphcast": "#1f77b4", "pangu": "#ff7f0e", "hres": "#7f7f7f"}
LABEL = {"graphcast": "GraphCast", "pangu": "Pangu-Weather", "hres": "IFS HRES"}
# 纬度方向：南→北 的数据集区域场需上下翻转才能与 ERA5 对齐
FLIP = {"graphcast": True, "hres": True, "pangu": False, "era5": False}


def load(name):
    z = np.load(os.path.join(DATA, f"{name}.npz"))
    df = pd.DataFrame({"init": pd.to_datetime(z["meta_time"]), "lead": z["meta_lead"].astype(int)})
    for v in VARS:
        df[v] = z[f"{v}__point"].astype(float)
        df[f"reg_{v}"] = list(z[f"{v}__region"].astype(float))
    df["t2m"] = df["2m_temperature"] - 273.15
    df["valid"] = df["init"] if name == "era5" else df["init"] + pd.to_timedelta(df["lead"], unit="h")
    df["season"] = df["valid"].dt.month.map(SEASON)
    return df


def build():
    era = load("era5")[["valid", "t2m", "reg_2m_temperature"]].drop_duplicates("valid")
    era = era.set_index("valid")
    out = {}
    for n in ["graphcast", "pangu", "hres"]:
        m = load(n)
        m = m.join(era, on="valid", rsuffix="_obs").dropna(subset=["t2m_obs"])
        out[n] = m
    return out


def fig1_framework():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    boxes = [
        (0.3, 4.6, "ERA5 真值\n(0.25°, 6h)"),
        (0.3, 3.0, "GraphCast /\nPangu / HRES\n预报场"),
        (3.6, 3.8, "对齐有效时刻\n(起报+时效)"),
        (6.4, 3.8, "误差诊断\nRMSE / MAE / ME"),
        (6.4, 1.9, "偏差订正\n线性 / 分位数映射 / GBM"),
        (3.6, 1.2, "订正前后对比\nBootstrap 置信区间"),
    ]
    for x, y, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 1.2, boxstyle="round,pad=0.08",
                                    fc="#eaf2fb", ec="#2b5d8a", lw=1.2))
        ax.text(x + 1.3, y + 0.6, t, ha="center", va="center", fontsize=9)
    arrows = [((2.9, 5.0), (3.6, 4.4)), ((2.9, 3.6), (3.6, 4.2)), ((6.2, 4.4), (6.4, 4.4)),
              ((7.7, 3.8), (7.7, 3.1)), ((6.4, 2.5), (6.2, 2.0)), ((3.6, 1.8), (2.9, 1.8))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="#2b5d8a", lw=1.2))
    ax.text(5, 0.35, "图 1  研究技术路线", ha="center", fontsize=10, color="#333")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig1_framework.png"), bbox_inches="tight"); plt.close()


def fig2_case(frames):
    gc = frames["graphcast"]
    d = gc[(gc["lead"] == 24) & (gc["valid"] >= "2020-12-01") & (gc["valid"] <= "2020-12-28")]
    d = d.sort_values("valid")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(d["valid"], d["t2m_obs"], "k-", lw=2, label="ERA5 真值")
    for n in ["graphcast", "pangu", "hres"]:
        s = frames[n]
        s = s[(s["lead"] == 24)].set_index("valid").reindex(d["valid"])
        ax.plot(s.index, s["t2m"], "--", marker="o", ms=3, color=COLOR[n], label=LABEL[n])
    ax.set_ylabel("2 米气温 (℃)"); ax.set_xlabel("有效时刻 (2020 年 12 月，24 小时预报)")
    ax.legend(fontsize=8, ncol=4); ax.grid(alpha=0.3)
    ax.set_title("图 2  典型时段预报与真值对比", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig2_case.png"), bbox_inches="tight"); plt.close()


def fig3_rmse():
    met = pd.read_csv(os.path.join(RES, "metrics.csv"))
    p = met[(met["var"] == "t2m") & (met["season"] == "ALL") & (met["sample"] == "common")]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for n in ["graphcast", "pangu", "hres"]:
        s = p[p["model"] == n].sort_values("lead")
        ax.plot(s["lead"], s["rmse"], "o-", color=COLOR[n], label=LABEL[n], lw=1.8)
    ax.set_xlabel("预报时效 (小时)"); ax.set_ylabel("RMSE (℃)")
    ax.set_title("图 3  2 米气温 RMSE 随预报时效的变化", fontsize=10)
    ax.legend(); ax.grid(alpha=0.3); ax.set_xticks([24, 48, 72, 96, 120])
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_rmse_lead.png"), bbox_inches="tight"); plt.close()


def fig4_bias(frames):
    eras = load("era5")
    eras["valid"] = eras["valid"].dt.floor("h")
    era_map = eras.drop_duplicates("valid").set_index("valid")
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6))
    for ax, s in zip(axes.ravel(), ["DJF", "MAM", "JJA", "SON"]):
        acc = []
        for n in ["graphcast", "hres"]:
            m = frames[n]
            m = m[(m["lead"] == 48) & (m["season"] == s)]
            obs = np.stack(m["reg_2m_temperature_obs"].values) - 273.15
            fc = np.stack(m["reg_2m_temperature"].values) - 273.15
            if FLIP[n]:
                fc = fc[:, ::-1, :]
            acc.append(np.mean(fc - obs, axis=0))
        bias = np.mean(acc, axis=0)
        im = ax.imshow(bias, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        ax.set_title(f"{s}", fontsize=9)
        ax.set_xticks([0, 30, 60]); ax.set_xticklabels(["110E", "117.5E", "125E"], fontsize=7)
        ax.set_yticks([0, 20, 40]); ax.set_yticklabels(["45N", "40N", "35N"], fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.7, label="平均偏差 (℃)")
    fig.suptitle("图 4  京津冀区域 2 米气温平均偏差（48 小时预报，AI 模型平均）", fontsize=10)
    plt.savefig(os.path.join(FIG, "fig4_bias_map.png"), bbox_inches="tight"); plt.close()


def fig5_structure(frames):
    gc = frames["graphcast"]
    gc = gc[gc["lead"] == 48]
    d = gc["t2m"] - gc["t2m_obs"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter(gc["t2m_obs"], d, s=10, alpha=0.6, color="#1f77b4")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("ERA5 真值 (℃)"); axes[0].set_ylabel("预报误差 (℃)")
    axes[0].set_title("(a) 误差随气温的变化", fontsize=9); axes[0].grid(alpha=0.3)

    q = np.linspace(0.02, 0.98, 60)
    axes[1].plot(np.quantile(gc["t2m_obs"], q), np.quantile(gc["t2m"], q), "o-", ms=3,
                 color="#1f77b4", label="GraphCast")
    lo, hi = gc["t2m_obs"].min(), gc["t2m_obs"].max()
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1 线")
    axes[1].set_xlabel("观测分位数 (℃)"); axes[1].set_ylabel("预报分位数 (℃)")
    axes[1].set_title("(b) 分位数-分位数对比", fontsize=9); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.suptitle("图 5  预报误差的结构特征（GraphCast, 48 小时）", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig5_structure.png"), bbox_inches="tight"); plt.close()


def fig6_correction():
    c = pd.read_csv(os.path.join(RES, "correction.csv"))
    c = c[(c["var"] == "t2m") & (c["method"] != "raw")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.26
    methods = ["linear", "qmap", "gbm"]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    models = ["graphcast", "pangu", "hres"]
    x = np.arange(len(models))
    for i, (mth, col) in enumerate(zip(methods, colors)):
        vals = [c[(c["model"] == n) & (c["method"] == mth)]["improve_pct"].mean() for n in models]
        ax.bar(x + (i - 1) * width, vals, width, label=mth, color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[n] for n in models])
    ax.set_ylabel("RMSE 平均改善率 (%)")
    ax.set_title("图 6  三种订正方法的平均改善效果（2 米气温）", fontsize=10)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig6_correction.png"), bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    frames = build()
    fig1_framework(); print("图1 完成", flush=True)
    fig2_case(frames); print("图2 完成", flush=True)
    fig3_rmse(); print("图3 完成", flush=True)
    fig4_bias(frames); print("图4 完成", flush=True)
    fig5_structure(frames); print("图5 完成", flush=True)
    fig6_correction(); print("图6 完成", flush=True)
    print("全部图片已保存到", FIG)
