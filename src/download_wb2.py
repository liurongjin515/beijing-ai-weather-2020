"""
从 WeatherBench2 拉取北京地区评估所需数据。

抽样：每年每月 6 天（3/8/13/18/23/28 日），00 UTC 起报，
预报时效 24/48/72/96/120 小时。整场下载后只保留北京点和京津冀框。
注意：各数据集纬度方向不一致，必须逐集合单独定位。
"""
import os, json, time, threading, datetime as dt
import numpy as np, requests, numcodecs
from concurrent.futures import ThreadPoolExecutor

ROOT = "https://storage.googleapis.com/weatherbench2/"
PROXY = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
WORKERS = 16

DATASETS = {
    "graphcast": dict(path="datasets/graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours.zarr",
                      ndim=4, latname="lat", lonname="lon"),
    "pangu": dict(path="datasets/pangu/2018-2022_0012_0p25.zarr",
                  ndim=4, latname="latitude", lonname="longitude"),
    "hres": dict(path="datasets/hres/2016-2022-0012-1440x721.zarr",
                 ndim=4, latname="latitude", lonname="longitude"),
    "era5": dict(path="datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr",
                 ndim=3, latname="latitude", lonname="longitude"),
}

VARS = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
LEADS = [24, 48, 72, 96, 120]
SAMPLE_DAYS = [3, 8, 13, 18, 23, 28]
YEARS = [2019, 2020]
BJ = (39.75, 116.25)
BOX = dict(lat_min=35, lat_max=45, lon_min=110, lon_max=125)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
os.makedirs(OUT, exist_ok=True)

_tls = threading.local()
_meta_cache = {}


def sess():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.proxies.update(PROXY)
        _tls.s = s
    return s


def fetch(url, attempts=6):
    last = None
    for i in range(attempts):
        try:
            return sess().get(url, timeout=300)
        except Exception as e:
            last = e
            _tls.s = None
            time.sleep(1 + i * 2)
    raise last


def zarray(path, var):
    key = (path, var)
    if key not in _meta_cache:
        r = fetch(f"{ROOT}{path}/{var}/.zarray")
        r.raise_for_status()
        _meta_cache[key] = r.json()
    return _meta_cache[key]


def read_coord(path, var):
    meta = zarray(path, var)
    raw = fetch(f"{ROOT}{path}/{var}/0").content
    data = numcodecs.blosc.decompress(raw) if meta.get("compressor") else raw
    return np.frombuffer(data, dtype=np.dtype(meta["dtype"]))


def read_time(path):
    meta = zarray(path, "time")
    chunks, shape = meta["chunks"], meta["shape"]
    n = int(np.ceil(shape[0] / chunks[0]))
    parts = []
    for i in range(n):
        raw = fetch(f"{ROOT}{path}/time/{i}").content
        data = numcodecs.blosc.decompress(raw) if meta.get("compressor") else raw
        parts.append(np.frombuffer(data, dtype=np.dtype(meta["dtype"])))
    vals = np.concatenate(parts)[: shape[0]]
    units = json.loads(fetch(f"{ROOT}{path}/time/.zattrs").text)["units"]
    origin = dt.datetime.fromisoformat(units.split("since")[1].strip().replace(" ", "T"))
    return [origin + dt.timedelta(hours=float(h)) for h in vals]


def idx_of(arr, target):
    return int(np.argmin(np.abs(arr - target)))


def main():
    t_start = time.time()
    inits = [dt.datetime(y, m, d, 0) for y in YEARS for m in range(1, 13) for d in SAMPLE_DAYS]
    print(f"起报时次 {len(inits)} 个，时效 {LEADS}", flush=True)

    for name, conf in DATASETS.items():
        out_file = os.path.join(OUT, f"{name}.npz")
        if os.path.exists(out_file):
            print(f"[{name}] 已存在，跳过", flush=True)
            continue

        path = conf["path"]
        lat, lon = read_coord(path, conf["latname"]), read_coord(path, conf["lonname"])
        i_bj_lat, i_bj_lon = idx_of(lat, BJ[0]), idx_of(lon, BJ[1])
        i0, i1 = idx_of(lat, BOX["lat_max"]), idx_of(lat, BOX["lat_min"])
        j0, j1 = idx_of(lon, BOX["lon_min"]), idx_of(lon, BOX["lon_max"])
        lat_sl = slice(min(i0, i1), max(i0, i1) + 1)
        lon_sl = slice(min(j0, j1), max(j0, j1) + 1)
        print(f"[{name}] 纬度{'南→北' if lat[0] < lat[-1] else '北→南'} | "
              f"北京格点 ({lat[i_bj_lat]:.2f}N, {lon[i_bj_lon]:.2f}E) 索引 "
              f"lat={i_bj_lat} lon={i_bj_lon}", flush=True)

        times = read_time(path)
        tindex = {t: i for i, t in enumerate(times)}
        if conf["ndim"] == 4:
            lvals = read_coord(path, "prediction_timedelta")
            lindex = {int(h): i for i, h in enumerate(lvals)}
        else:
            lindex = None

        tasks = []
        if conf["ndim"] == 4:
            for it in inits:
                ti = tindex.get(it)
                if ti is None:
                    continue
                for lead in LEADS:
                    li = lindex.get(lead)
                    if li is not None:
                        for v in VARS:
                            tasks.append((v, ti, li, it, lead))
        else:
            needed = {}
            for it in inits:
                for lead in LEADS:
                    vt = it + dt.timedelta(hours=lead)
                    if vt in tindex:
                        needed[vt] = tindex[vt]
            for vt, ti in sorted(needed.items()):
                for v in VARS:
                    tasks.append((v, ti, None, vt, None))

        print(f"[{name}] 待下载 {len(tasks)} 块", flush=True)

        store = {v: dict(point=[], region=[], meta=[]) for v in VARS}

        def work(task):
            v, ti, li, when, lead = task
            key = f"{ti}.{li}.0.0" if li is not None else f"{ti}.0.0"
            r = fetch(f"{ROOT}{path}/{v}/{key}")
            r.raise_for_status()
            field = numcodecs.blosc.decompress(r.content)
            field = np.frombuffer(field, dtype="<f4").reshape(len(lat), len(lon))
            return (task, float(field[i_bj_lat, i_bj_lon]), field[lat_sl, lon_sl].copy())

        done = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for task, pt, reg in ex.map(work, tasks):
                v, ti, li, when, lead = task
                store[v]["point"].append(pt)
                store[v]["region"].append(reg)
                store[v]["meta"].append((str(when), -1 if lead is None else lead))
                done += 1
                if done % 200 == 0:
                    print(f"[{name}] {done}/{len(tasks)} 用时 {time.time()-t_start:.0f}s", flush=True)

        payload = {}
        for v in VARS:
            payload[f"{v}__point"] = np.array(store[v]["point"], dtype="f4")
            payload[f"{v}__region"] = np.array(store[v]["region"], dtype="f4")
        payload["meta_time"] = np.array([m[0] for m in store[VARS[0]]["meta"]])
        payload["meta_lead"] = np.array([m[1] for m in store[VARS[0]]["meta"]], dtype="i4")
        np.savez_compressed(out_file, **payload)
        print(f"[{name}] 已保存 {len(store[VARS[0]]['point'])} 条 -> {out_file}", flush=True)

    print(f"全部完成，总耗时 {(time.time()-t_start)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
