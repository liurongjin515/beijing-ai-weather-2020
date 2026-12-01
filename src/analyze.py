"""
对齐预报与真值，计算误差指标，并做偏差订正。

公平性处理：三个模型可用时段不同（GraphCast 存档自 2019-11 起），
主比较统一取三者共有的有效时刻。

订正协议：按季节分层，同季节内 70/30 划分训练与测试，
重复 20 次随机划分取平均，避免跨季节迁移造成的虚假结论。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

VARS = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
REPEATS = 20


def load(name):
    z = np.load(os.path.join(DATA, f"{name}.npz"))
    df = pd.DataFrame({"init": pd.to_datetime(z["meta_time"]),
                       "lead": z["meta_lead"].astype(int)})
    for v in VARS:
        df[v] = z[f"{v}__point"].astype(float)
        df[f"{v}__region"] = list(z[f"{v}__region"].astype(float))
    df["t2m"] = df["2m_temperature"] - 273.15
    df["ws10"] = np.hypot(df["10m_u_component_of_wind"], df["10m_v_component_of_wind"])
    df["valid"] = df["init"] if name == "era5" else df["init"] + pd.to_timedelta(df["lead"], unit="h")
    df["model"] = name
    return df


def metrics(f, o):
    d = np.asarray(f) - np.asarray(o)
    return dict(n=len(d), rmse=float(np.sqrt(np.mean(d ** 2))),
                mae=float(np.mean(np.abs(d))), me=float(np.mean(d)),
                r=float(np.corrcoef(f, o)[0, 1]) if len(d) > 2 else np.nan)


def main():
    truth = load("era5")[["valid", "t2m", "ws10"]].drop_duplicates("valid").set_index("valid")
    frames = {}
    for name in ["graphcast", "pangu", "hres"]:
        fc = load(name)
        fc["valid"] = fc["valid"].dt.floor("h")
        m = fc.join(truth, on="valid", rsuffix="_obs").dropna(subset=["t2m_obs", "ws10_obs"])
        m["season"] = m["valid"].dt.month.map(SEASON)
        frames[name] = m
        print(f"{name}: 配对 {len(m)} 条, {m['valid'].min().date()} ~ {m['valid'].max().date()}", flush=True)

    common = set(frames["graphcast"]["valid"])
    for f in frames.values():
        common &= set(f["valid"])
    common = sorted(common)
    print(f"\n共同时刻 {len(common)} 个，主比较基于此时段", flush=True)

    rows = []
    for name, m in frames.items():
        mc = m[m["valid"].isin(common)]
        for var, obs in [("t2m", "t2m_obs"), ("ws10", "ws10_obs")]:
            for lead, g in mc.groupby("lead"):
                rows.append(dict(model=name, var=var, lead=int(lead), season="ALL",
                                 sample="common", **metrics(g[var], g[obs])))
            for (lead, s), g in mc.groupby(["lead", "season"]):
                rows.append(dict(model=name, var=var, lead=int(lead), season=s,
                                 sample="common", **metrics(g[var], g[obs])))
        for var, obs in [("t2m", "t2m_obs")]:
            for lead, g in m.groupby("lead"):
                rows.append(dict(model=name, var=var, lead=int(lead), season="ALL",
                                 sample="all", **metrics(g[var], g[obs])))

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(OUT, "metrics.csv"), index=False, encoding="utf-8-sig")

    # ---------- 订正 ----------
    rng = np.random.default_rng(42)
    corr = []
    for name, m in frames.items():
        for var, obs in [("t2m", "t2m_obs"), ("ws10", "ws10_obs")]:
            for lead, g in m.groupby("lead"):
                g = g.reset_index(drop=True)
                acc = {k: [] for k in ["raw", "linear", "qmap", "gbm"]}
                n_eval = 0
                for _ in range(REPEATS):
                    tr, te = [], []
                    for s, gs in g.groupby("season"):
                        idx = gs.index.values
                        perm = rng.permutation(len(idx))
                        k = max(1, int(0.7 * len(idx)))
                        tr += list(idx[perm[:k]])
                        te += list(idx[perm[k:]])
                    if len(te) < 3:
                        continue
                    n_eval = len(te)
                    f_tr, o_tr = g.loc[tr, var].values, g.loc[tr, obs].values
                    f_te, o_te = g.loc[te, var].values, g.loc[te, obs].values

                    acc["raw"].append(metrics(f_te, o_te)["rmse"])

                    a, b = np.polyfit(f_tr, o_tr, 1)
                    acc["linear"].append(metrics(a * f_te + b, o_te)["rmse"])

                    qs = np.linspace(0, 1, 101)
                    acc["qmap"].append(metrics(
                        np.interp(f_te, np.quantile(f_tr, qs), np.quantile(o_tr, qs)), o_te)["rmse"])

                    try:
                        from sklearn.ensemble import GradientBoostingRegressor
                        Xtr = np.c_[f_tr, g.loc[tr, "valid"].dt.month, np.full(len(tr), lead)]
                        Xte = np.c_[f_te, g.loc[te, "valid"].dt.month, np.full(len(te), lead)]
                        gb = GradientBoostingRegressor(n_estimators=80, max_depth=2,
                                                       learning_rate=0.05, subsample=0.8,
                                                       random_state=0)
                        gb.fit(Xtr, o_tr)
                        acc["gbm"].append(metrics(gb.predict(Xte), o_te)["rmse"])
                    except Exception:
                        pass

                if not acc["raw"]:
                    continue
                base = float(np.mean(acc["raw"]))
                for k, vals in acc.items():
                    if not vals:
                        continue
                    corr.append(dict(model=name, var=var, lead=int(lead), method=k,
                                     rmse=float(np.mean(vals)), n_eval=n_eval,
                                     improve_pct=float(100 * (base - np.mean(vals)) / base)))

    cdf = pd.DataFrame(corr)
    cdf.to_csv(os.path.join(OUT, "correction.csv"), index=False, encoding="utf-8-sig")

    print("\n=== 共同时段 RMSE（t2m, °C）===")
    p = met[(met["var"] == "t2m") & (met["season"] == "ALL") & (met["sample"] == "common")]
    print(p.pivot(index="lead", columns="model", values="rmse").round(2).to_string())
    print("\n=== 分季节 RMSE（t2m, 48h, °C）===")
    p2 = met[(met["var"] == "t2m") & (met["lead"] == 48) & (met["sample"] == "common")]
    print(p2.pivot(index="season", columns="model", values="rmse").round(2).to_string())
    print("\n=== 订正改善率（t2m, %）===")
    p3 = cdf[cdf["var"] == "t2m"].pivot_table(index=["model", "lead"], columns="method", values="improve_pct")
    print(p3.round(1).to_string())
    print(f"\n结果已写入 {OUT}")


if __name__ == "__main__":
    main()
