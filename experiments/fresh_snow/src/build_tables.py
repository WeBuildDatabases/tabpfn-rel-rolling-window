"""Build the three linked tables for the Fresh Snow smoke test.

stations          one row per station (pkey station_id), static
daily_obs         one row per station-day, Oct-Mar only (time_col obs_date)
station_neighbors one row per (station, neighbour) pair: the 5 nearest good
                  stations within 100 km, with distance and height difference

"Good" stations report snow depth on most winter days. Target stations are a
seeded random sample of good stations with at least 3 good neighbours; the
database holds the targets plus all of their neighbours.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/tables")
    ap.add_argument("--first-winter", type=int, default=2019)  # winter starting Nov 2019
    ap.add_argument("--last-winter", type=int, default=2023)   # winter starting Nov 2023
    ap.add_argument("--select-last-winter", type=int, default=None,
                    help="last winter used to choose stations (default: --last-winter)")
    ap.add_argument("--n-targets", type=int, default=500)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--radius-km", type=float, default=100.0)
    ap.add_argument("--min-completeness", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    years = range(args.first_winter, args.last_winter + 2)
    files = [f"{args.raw}/by_year/YEAR={y}/ELEMENT=*/*.parquet" for y in years]
    first = f"{args.first_winter}-10-01"
    last = f"{args.last_winter + 1}-03-31"
    con.sql(f"""
    CREATE TABLE obs AS
    SELECT ID, strptime(DATE, '%Y%m%d')::DATE AS dt, ELEMENT AS el, DATA_VALUE AS v
    FROM read_parquet({files}, hive_partitioning=true)
    WHERE ELEMENT IN ('SNWD','SNOW','PRCP','TMAX','TMIN')
      AND (ID LIKE 'US%' OR ID LIKE 'CA%') AND Q_FLAG IS NULL
      AND month(strptime(DATE, '%Y%m%d')) IN (10, 11, 12, 1, 2, 3)
      AND strptime(DATE, '%Y%m%d')::DATE BETWEEN DATE '{first}' AND DATE '{last}'
    """)
    con.sql("""
    CREATE TABLE daily AS
    SELECT ID, dt,
      max(v) FILTER (WHERE el='SNWD') AS snwd,          -- mm
      max(v) FILTER (WHERE el='SNOW') AS snow,          -- mm
      max(v) FILTER (WHERE el='PRCP') / 10.0 AS prcp,   -- mm
      max(v) FILTER (WHERE el='TMAX') / 10.0 AS tmax,   -- C
      max(v) FILTER (WHERE el='TMIN') / 10.0 AS tmin    -- C
    FROM obs GROUP BY ID, dt
    """)
    con.sql("DROP TABLE obs")

    # Completeness: share of core-window days (15 Nov - 15 Mar) with a snow-depth
    # report, averaged over winters; every winter must be at least half complete.
    sel_last = args.select_last_winter if args.select_last_winter is not None else args.last_winter
    comp = con.sql(f"""
    WITH w AS (
      SELECT ID, CASE WHEN month(dt) >= 7 THEN year(dt) ELSE year(dt) - 1 END AS winter,
             count(snwd) AS n
      FROM daily
      WHERE (month(dt) = 11 AND day(dt) >= 15) OR month(dt) IN (12, 1, 2)
         OR (month(dt) = 3 AND day(dt) <= 15)
      GROUP BY 1, 2
    )
    SELECT ID, avg(least(n / 121.0, 1.0)) AS comp, min(n / 121.0) AS worst, count(*) AS winters
    FROM w WHERE winter <= {sel_last} GROUP BY ID
    """).df()
    n_w = sel_last - args.first_winter + 1
    good = comp[(comp.winters == n_w) & (comp.comp >= args.min_completeness)
                & (comp.worst >= 0.5)].ID

    meta = pd.read_fwf(
        f"{args.raw}/ghcnd-stations.txt", colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (38, 40)],
        names=["station_id", "lat", "lon", "elev", "state"], dtype={"state": str},
    )
    meta = meta[meta.station_id.isin(set(good))].reset_index(drop=True)
    print(f"good stations: {len(meta):,}")

    tree = BallTree(np.radians(meta[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(np.radians(meta[["lat", "lon"]].to_numpy()), k=args.k + 1)
    dist_km = dist * EARTH_KM
    rows = []
    for i in range(len(meta)):
        for r, (j, d) in enumerate(zip(idx[i, 1:], dist_km[i, 1:]), start=1):
            if d <= args.radius_km:
                rows.append((meta.station_id[i], meta.station_id[j], r, d,
                             meta.elev[j] - meta.elev[i]))
    links = pd.DataFrame(rows, columns=["station_id", "neighbor_id", "rank", "dist_km", "elev_diff_m"])
    n_nb = links.groupby("station_id").size()
    eligible = n_nb[n_nb >= 3].index.to_numpy()
    rng = np.random.default_rng(args.seed)
    targets = set(rng.choice(np.sort(eligible), size=min(args.n_targets, len(eligible)), replace=False))
    links = links[links.station_id.isin(targets)].reset_index(drop=True)
    keep = targets | set(links.neighbor_id)
    stations = meta[meta.station_id.isin(keep)].copy()
    stations["is_target"] = stations.station_id.isin(targets).astype(int)
    stations = stations.sort_values("station_id").reset_index(drop=True)
    print(f"targets: {len(targets)}, stations in db: {len(stations)}, links: {len(links)}, "
          f"median link km: {links.dist_km.median():.0f}")

    con.register("keep_ids", pd.DataFrame({"ID": sorted(keep)}))
    daily = con.sql("""
    SELECT d.ID AS station_id, CAST(d.dt AS TIMESTAMP) AS obs_date, snwd, snow, prcp, tmax, tmin
    FROM daily d SEMI JOIN keep_ids USING (ID) ORDER BY station_id, obs_date
    """).df()
    print(f"daily_obs rows: {len(daily):,}")

    stations.to_parquet(out / "stations.parquet", index=False)
    daily.to_parquet(out / "daily_obs.parquet", index=False)
    links.to_parquet(out / "station_neighbors.parquet", index=False)


if __name__ == "__main__":
    main()
