import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

# Physical & GNSS constants
C_LIGHT = 299792458.0
MU_GPS = 3.986005e14
OMEGA_E_GPS = 7.2921151467e-5
MU_BDS = 3.986004418e14
OMEGA_E_BDS = 7.2921150e-5
GPST_MINUS_BDT = 14.0
F_REL = -4.442807633e-10

# GLONASS PZ-90 constants
MU_GLO = 3.9860044e14
OMEGA_E_GLO = 7.292115e-5
RE_GLO = 6378136.0
J2_GLO = 1.0826257e-3
LEAP_SEC = 18.0  # GPST - UTC (s)

# WGS-84 ellipsoid
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def resolve_data_paths(obs_name: str = "f9p_collected_walk.obs", nav_name: str = "f9p_collected_walk.nav"):
    """Finds the raw RINEX files in collecteded_data_walk/ or the current directory."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "collecteded_data_walk",
        Path("collecteded_data_walk"),
        script_dir,
        Path("."),
    ]
    for folder in candidates:
        obs_p = folder / obs_name
        nav_p = folder / nav_name
        if obs_p.exists() and nav_p.exists():
            return obs_p, nav_p
    raise FileNotFoundError(
        f"Could not find {obs_name} and {nav_name} in collecteded_data_walk/ or current directory."
    )


def dt_to_gps_sow(dt: datetime):
    tot = (dt - datetime(1980, 1, 6)).total_seconds()
    wk = int(tot // 604800)
    return wk, tot - wk * 604800


def read_d(s: str) -> float:
    s = s.strip().replace("D", "E")
    return float(s) if s else 0.0


def ecef_to_lla(x: float, y: float, z: float):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-6:
        lat = math.copysign(math.pi / 2.0, z)
        h = abs(z) - WGS84_A * math.sqrt(1.0 - WGS84_E2)
        return math.degrees(lat), math.degrees(lon), h
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    h = 0.0
    for _ in range(10):
        sl = math.sin(lat)
        n_rad = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
        h = p / math.cos(lat) - n_rad
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (n_rad / (n_rad + h))))
    return math.degrees(lat), math.degrees(lon), h


def lla_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    la = math.radians(lat_deg)
    lo = math.radians(lon_deg)
    sl, cl = math.sin(la), math.cos(la)
    so, co = math.sin(lo), math.cos(lo)
    n_rad = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
    return np.array(
        [
            (n_rad + alt_m) * cl * co,
            (n_rad + alt_m) * cl * so,
            (n_rad * (1.0 - WGS84_E2) + alt_m) * sl,
        ],
        dtype=float,
    )


def glo_deriv(state: np.ndarray, acc: np.ndarray) -> np.ndarray:
    x, y, z, vx, vy, vz = state
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    r3 = r2 * r
    a_j2 = 1.5 * J2_GLO * MU_GLO * (RE_GLO ** 2) / (r3 * r2)
    z_fac = 5.0 * (z * z) / r2
    w2 = OMEGA_E_GLO ** 2
    ax = -MU_GLO * x / r3 - a_j2 * x * (1.0 - z_fac) + w2 * x + 2.0 * OMEGA_E_GLO * vy + acc[0]
    ay = -MU_GLO * y / r3 - a_j2 * y * (1.0 - z_fac) + w2 * y - 2.0 * OMEGA_E_GLO * vx + acc[1]
    az = -MU_GLO * z / r3 - a_j2 * z * (3.0 - z_fac) + acc[2]
    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def parse_rinex3_nav_all(nav_path: Path):
    """Parses G, C, J (Keplerian) and R (GLONASS state-vector) broadcast ephemerides."""
    ephems_kepler = defaultdict(list)
    ephems_glo = defaultdict(list)

    with nav_path.open("r", encoding="utf-8", errors="ignore") as f:
        in_hdr = True
        while True:
            line = f.readline()
            if not line:
                break
            if in_hdr:
                if "END OF HEADER" in line:
                    in_hdr = False
                continue
            if len(line) < 23 or line[0] not in "GREJCIS" or not line[1:3].strip().isdigit():
                continue

            sys = line[0]
            sat = f"{sys}{int(line[1:3]):02d}"
            yr, mo, dy = int(line[4:8]), int(line[9:11]), int(line[12:14])
            hr, mn, sc = int(line[15:17]), int(line[18:20]), float(line[21:23])
            toc_dt = datetime(yr, mo, dy, hr, mn, int(sc)) + timedelta(seconds=sc - int(sc))

            n_extra = 3 if sys in ("R", "S") else 7
            ex = [f.readline() for _ in range(n_extra)]

            if sys == "R":
                tau_n = read_d(line[23:42])
                gamma_n = read_d(line[42:61])
                x, vx, ax, health = (
                    read_d(ex[0][4:23]) * 1e3,
                    read_d(ex[0][23:42]) * 1e3,
                    read_d(ex[0][42:61]) * 1e3,
                    read_d(ex[0][61:80]),
                )
                y, vy, ay = (
                    read_d(ex[1][4:23]) * 1e3,
                    read_d(ex[1][23:42]) * 1e3,
                    read_d(ex[1][42:61]) * 1e3,
                )
                z, vz, az = (
                    read_d(ex[2][4:23]) * 1e3,
                    read_d(ex[2][23:42]) * 1e3,
                    read_d(ex[2][42:61]) * 1e3,
                )
                toc_gpst = toc_dt + timedelta(seconds=LEAP_SEC)
                _, tb_sow = dt_to_gps_sow(toc_gpst)
                eph = {
                    "sat": sat,
                    "sys": "R",
                    "toc_dt": toc_gpst,
                    "tb_sow": tb_sow,
                    "tau_n": tau_n,
                    "gamma_n": gamma_n,
                    "health": health,
                    "pos": np.array([x, y, z]),
                    "vel": np.array([vx, vy, vz]),
                    "acc": np.array([ax, ay, az]),
                }
                # Precompute 30 s RK4 lookup grid (+-2400 s) for fast evaluation
                grid = {}
                st = np.concatenate([eph["pos"], eph["vel"]]).astype(float)
                grid[0] = st.copy()
                for t in range(30, 2401, 30):
                    h = 30.0
                    k1 = glo_deriv(st, eph["acc"])
                    k2 = glo_deriv(st + 0.5 * h * k1, eph["acc"])
                    k3 = glo_deriv(st + 0.5 * h * k2, eph["acc"])
                    k4 = glo_deriv(st + h * k3, eph["acc"])
                    st = st + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                    grid[t] = st.copy()
                st = np.concatenate([eph["pos"], eph["vel"]]).astype(float)
                for t in range(-30, -2401, -30):
                    h = -30.0
                    k1 = glo_deriv(st, eph["acc"])
                    k2 = glo_deriv(st + 0.5 * h * k1, eph["acc"])
                    k3 = glo_deriv(st + 0.5 * h * k2, eph["acc"])
                    k4 = glo_deriv(st + h * k3, eph["acc"])
                    st = st + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                    grid[t] = st.copy()
                eph["grid"] = grid
                ephems_glo[sat].append(eph)

            elif sys in ("G", "C", "J"):
                af0, af1, af2 = read_d(line[23:42]), read_d(line[42:61]), read_d(line[61:80])
                crs, delta_n, m0 = read_d(ex[0][23:42]), read_d(ex[0][42:61]), read_d(ex[0][61:80])
                cuc, e, cus, sqrt_a = (
                    read_d(ex[1][4:23]),
                    read_d(ex[1][23:42]),
                    read_d(ex[1][42:61]),
                    read_d(ex[1][61:80]),
                )
                toe, cic, omega0, cis = (
                    read_d(ex[2][4:23]),
                    read_d(ex[2][23:42]),
                    read_d(ex[2][42:61]),
                    read_d(ex[2][61:80]),
                )
                i0, crc, omega, omega_dot = (
                    read_d(ex[3][4:23]),
                    read_d(ex[3][23:42]),
                    read_d(ex[3][42:61]),
                    read_d(ex[3][61:80]),
                )
                idot, week = read_d(ex[4][4:23]), int(read_d(ex[4][42:61]))
                sv_health, tgd = read_d(ex[5][23:42]), read_d(ex[5][42:61])
                _, toc_sow = dt_to_gps_sow(toc_dt)
                ephems_kepler[sat].append(
                    {
                        "sat": sat,
                        "sys": sys,
                        "toc_dt": toc_dt,
                        "toc_sow": toc_sow,
                        "af0": af0,
                        "af1": af1,
                        "af2": af2,
                        "crs": crs,
                        "delta_n": delta_n,
                        "m0": m0,
                        "cuc": cuc,
                        "e": e,
                        "cus": cus,
                        "sqrt_a": sqrt_a,
                        "toe": toe,
                        "cic": cic,
                        "omega0": omega0,
                        "cis": cis,
                        "i0": i0,
                        "crc": crc,
                        "omega": omega,
                        "omega_dot": omega_dot,
                        "idot": idot,
                        "week": week,
                        "health": sv_health,
                        "tgd": tgd,
                    }
                )

    return ephems_kepler, ephems_glo


def is_healthy_eph(eph: dict) -> bool:
    """Checks SV health flag per RINEX 3.04 ICD.
    - GPS / BeiDou / GLONASS: health == 0.
    - QZSS (J): bit 5 (0x20) is L1C/A health (0 = healthy); bit 0 (1) is L1C/B only.
    """
    if eph["sys"] == "J":
        return (int(eph["health"]) & 0x20) == 0
    return eph["health"] == 0.0


def compute_glo_pos_clk(eph: dict, tx_gpst_sow: float):
    dt = tx_gpst_sow - eph["tb_sow"]
    if dt > 302400:
        dt -= 604800
    elif dt < -302400:
        dt += 604800
    sat_clk = eph["tau_n"] + eph["gamma_n"] * dt
    t_rel = dt - sat_clk
    t0 = max(-2400, min(2400, int(round(t_rel / 30.0)) * 30))
    st = eph["grid"][t0].copy()
    h = t_rel - t0
    if abs(h) > 1e-9:
        k1 = glo_deriv(st, eph["acc"])
        k2 = glo_deriv(st + 0.5 * h * k1, eph["acc"])
        k3 = glo_deriv(st + 0.5 * h * k2, eph["acc"])
        k4 = glo_deriv(st + h * k3, eph["acc"])
        st = st + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return st[:3], sat_clk


def compute_kepler_pos_clk(eph: dict, tx_gpst_sow: float):
    sys = eph["sys"]
    if sys == "C":
        mu, om_e, t_eval = MU_BDS, OMEGA_E_BDS, tx_gpst_sow - GPST_MINUS_BDT
    else:
        mu, om_e, t_eval = MU_GPS, OMEGA_E_GPS, tx_gpst_sow

    dt_clk = t_eval - eph["toc_sow"]
    if dt_clk > 302400:
        dt_clk -= 604800
    elif dt_clk < -302400:
        dt_clk += 604800
    sat_clk = eph["af0"] + eph["af1"] * dt_clk + eph["af2"] * (dt_clk ** 2)
    t_sv = t_eval - sat_clk

    tk = t_sv - eph["toe"]
    if tk > 302400:
        tk -= 604800
    elif tk < -302400:
        tk += 604800

    a = eph["sqrt_a"] ** 2
    n = math.sqrt(mu / (a ** 3)) + eph["delta_n"]
    m = eph["m0"] + n * tk
    e_val = eph["e"]
    ek = m
    for _ in range(10):
        ek = m + e_val * math.sin(ek)

    sin_ek, cos_ek = math.sin(ek), math.cos(ek)
    sat_clk = sat_clk + F_REL * e_val * eph["sqrt_a"] * sin_ek - eph["tgd"]

    nu = math.atan2(math.sqrt(1.0 - e_val ** 2) * sin_ek, cos_ek - e_val)
    phi = nu + eph["omega"]
    du = eph["cus"] * math.sin(2 * phi) + eph["cuc"] * math.cos(2 * phi)
    dr = eph["crs"] * math.sin(2 * phi) + eph["crc"] * math.cos(2 * phi)
    di = eph["cis"] * math.sin(2 * phi) + eph["cic"] * math.cos(2 * phi)
    u = phi + du
    r = a * (1.0 - e_val * cos_ek) + dr
    inc = eph["i0"] + di + eph["idot"] * tk
    xp, yp = r * math.cos(u), r * math.sin(u)

    prn = int(eph["sat"][1:])
    is_bds_geo = (sys == "C") and (
        (prn in {1, 2, 3, 4, 5, 59, 60, 61, 62}) or (abs(eph["i0"]) < math.radians(15.0))
    )
    if is_bds_geo:
        om_k = eph["omega0"] + eph["omega_dot"] * tk - om_e * eph["toe"]
        xg = xp * math.cos(om_k) - yp * math.cos(inc) * math.sin(om_k)
        yg = xp * math.sin(om_k) + yp * math.cos(inc) * math.cos(om_k)
        zg = yp * math.sin(inc)
        ang = math.radians(-5.0)
        ca, sa = math.cos(ang), math.sin(ang)
        x = xg * math.cos(om_e * tk) + (ca * yg + sa * zg) * math.sin(om_e * tk)
        y = -xg * math.sin(om_e * tk) + (ca * yg + sa * zg) * math.cos(om_e * tk)
        z = -sa * yg + ca * zg
    else:
        om_k = eph["omega0"] + (eph["omega_dot"] - om_e) * tk - om_e * eph["toe"]
        x = xp * math.cos(om_k) - yp * math.cos(inc) * math.sin(om_k)
        y = xp * math.sin(om_k) + yp * math.cos(inc) * math.cos(om_k)
        z = yp * math.sin(inc)

    return np.array([x, y, z], dtype=float), sat_clk


def parse_rinex3_obs_all(obs_path: Path):
    """Parses primary code pseudoranges (C1C for G/R/E/J/S, C2I for C) and APPROX POSITION."""
    obs_types = {}
    approx_pos = np.array([-2321201.8383, 5391597.9343, 2486436.1563], dtype=float)
    epochs = []

    with obs_path.open("r", encoding="utf-8", errors="ignore") as f:
        in_hdr = True
        curr_sys = None
        for line in f:
            if in_hdr:
                if "APPROX POSITION XYZ" in line:
                    approx_pos = np.array([float(v) for v in line[:60].split()[:3]], dtype=float)
                if "SYS / # / OBS TYPES" in line:
                    sys = line[0]
                    if sys != " ":
                        obs_types[sys] = line[7:60].split()
                        curr_sys = sys
                    else:
                        obs_types[curr_sys].extend(line[7:60].split())
                if "END OF HEADER" in line:
                    in_hdr = False
                continue

            if line.startswith(">"):
                parts = line[1:].split()
                yr, mo, dy, hr, mn = map(int, parts[:5])
                sc = float(parts[5])
                nsat = int(parts[7])
                dt = datetime(yr, mo, dy, hr, mn, int(sc)) + timedelta(seconds=sc - int(sc))
                sats = []
                for _ in range(nsat):
                    sline = f.readline()
                    sat = f"{sline[0]}{int(sline[1:3]):02d}"
                    sys = sat[0]
                    types = obs_types.get(sys, [])
                    target = "C2I" if sys == "C" else "C1C"
                    pr = None
                    if target in types:
                        idx = types.index(target)
                        val = sline[3 + idx * 16 : 3 + idx * 16 + 14].strip()
                        if val:
                            pr = float(val)
                    sats.append((sat, sys, pr))
                epochs.append((dt, sats))

    return approx_pos, epochs


def precompute_epoch_satellites(epochs, approx_pos, ephems_kepler, ephems_glo):
    """Computes healthy satellite ECEF positions and clock biases once per epoch (G, C, R, J)."""
    precomp = []
    for ep_idx, (dt, sats) in enumerate(epochs):
        _, obs_sow = dt_to_gps_sow(dt)
        items = []
        for sat, sys, pr in sats:
            if sys not in ("G", "C", "R", "J") or pr is None or pr <= 0:
                continue
            recs = ephems_glo.get(sat, []) if sys == "R" else ephems_kepler.get(sat, [])
            recs = [r for r in recs if is_healthy_eph(r)]
            if not recs:
                continue
            eph = min(recs, key=lambda r: abs((r["toc_dt"] - dt).total_seconds()))
            age = abs((eph["toc_dt"] - dt).total_seconds())
            if (sys == "R" and age > 2400.0) or (sys != "R" and age > 14400.0):
                continue

            tau = pr / C_LIGHT
            if sys == "R":
                sp, sc = compute_glo_pos_clk(eph, obs_sow - tau)
                tau = np.linalg.norm(sp - approx_pos) / C_LIGHT
                sp, sc = compute_glo_pos_clk(eph, obs_sow - tau)
            else:
                sp, sc = compute_kepler_pos_clk(eph, obs_sow - tau)
                tau = np.linalg.norm(sp - approx_pos) / C_LIGHT
                sp, sc = compute_kepler_pos_clk(eph, obs_sow - tau)
            items.append((sat, sys, pr, sp, sc))
        precomp.append((ep_idx, dt, items))
    return precomp


def solve_dataset(precomp_epochs, approx_pos, systems_allowed, pdop_thresh: float = 6.0):
    """Runs raw SPP using the specified healthy systems and labels Problems #6, #7, #8."""
    rows = []
    for ep_idx, dt, all_items in precomp_epochs:
        items = [it for it in all_items if it[1] in systems_allowed]

        # QZSS (J) shares GPS time; C and R each get their own system clock unknown
        def clk_group(s):
            return "G" if s == "J" else s

        groups = sorted(set(clk_group(it[1]) for it in items))
        n_unk = 3 + len(groups) if groups else 4
        grp_col = {g: 3 + i for i, g in enumerate(groups)}
        n_sat = len(items)

        if n_sat < n_unk:
            rows.append(
                {
                    "epoch_idx": ep_idx,
                    "timestamp_utc": dt.isoformat(),
                    "n_sat": n_sat,
                    "n_unknowns": n_unk,
                    "redundancy": n_sat - n_unk,
                    "has_fix": False,
                    "pdop": None,
                    "lat_deg": None,
                    "lon_deg": None,
                    "alt_m": None,
                    "flag_6_no_fix": True,
                    "flag_7_cannot_check": False,
                    "flag_8_poor_geometry": False,
                    "label": "no_fix",
                }
            )
            continue

        x = np.zeros(n_unk, dtype=float)
        x[:3] = approx_pos
        converged = False
        H = None
        for _ in range(10):
            H = np.zeros((n_sat, n_unk), dtype=float)
            v = np.zeros(n_sat, dtype=float)
            for i, (sat, sys, pr, sp, sc) in enumerate(items):
                diff = sp - x[:3]
                dist = np.linalg.norm(diff)
                om_e = OMEGA_E_BDS if sys == "C" else (OMEGA_E_GLO if sys == "R" else OMEGA_E_GPS)
                sag = om_e * (sp[0] * x[1] - sp[1] * x[0]) / C_LIGHT
                u = diff / dist
                col = grp_col[clk_group(sys)]
                v[i] = pr - (dist + sag + x[col] - C_LIGHT * sc)
                H[i, :3] = -u
                H[i, col] = 1.0
            hth = H.T @ H
            if np.linalg.matrix_rank(hth) < n_unk:
                break
            dx = np.linalg.solve(hth, H.T @ v)
            x += dx
            if np.linalg.norm(dx[:3]) < 1e-4:
                converged = True
                break

        if not converged:
            rows.append(
                {
                    "epoch_idx": ep_idx,
                    "timestamp_utc": dt.isoformat(),
                    "n_sat": n_sat,
                    "n_unknowns": n_unk,
                    "redundancy": n_sat - n_unk,
                    "has_fix": False,
                    "pdop": None,
                    "lat_deg": None,
                    "lon_deg": None,
                    "alt_m": None,
                    "flag_6_no_fix": True,
                    "flag_7_cannot_check": False,
                    "flag_8_poor_geometry": False,
                    "label": "no_fix",
                }
            )
            continue

        Q = np.linalg.inv(H.T @ H)
        pdop = float(math.sqrt(max(0.0, Q[0, 0] + Q[1, 1] + Q[2, 2])))
        lat, lon, alt = ecef_to_lla(*x[:3])

        is_cannot_check = n_sat == n_unk
        is_poor_geom = pdop > pdop_thresh
        if is_cannot_check and is_poor_geom:
            label = "cannot_check+poor_geometry"
        elif is_cannot_check:
            label = "cannot_check"
        elif is_poor_geom:
            label = "poor_geometry"
        else:
            label = "ok"

        rows.append(
            {
                "epoch_idx": ep_idx,
                "timestamp_utc": dt.isoformat(),
                "n_sat": n_sat,
                "n_unknowns": n_unk,
                "redundancy": n_sat - n_unk,
                "has_fix": True,
                "pdop": pdop,
                "lat_deg": lat,
                "lon_deg": lon,
                "alt_m": alt,
                "flag_6_no_fix": False,
                "flag_7_cannot_check": is_cannot_check,
                "flag_8_poor_geometry": is_poor_geom,
                "label": label,
            }
        )
    return rows


def save_rows_csv(rows, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    obs_path, nav_path = resolve_data_paths()
    ephems_kepler, ephems_glo = parse_rinex3_nav_all(nav_path)
    approx_pos, epochs = parse_rinex3_obs_all(obs_path)
    precomp = precompute_epoch_satellites(epochs, approx_pos, ephems_kepler, ephems_glo)

    configs = [
        ("GPS only (G)", {"G"}),
        ("GPS + BeiDou (G+C)", {"G", "C"}),
        ("GPS + BeiDou + GLONASS (G+C+R)", {"G", "C", "R"}),
        ("ALL healthy systems (G+C+R+J)", {"G", "C", "R", "J"}),
    ]

    print(f"Loaded: {obs_path.name} ({len(epochs)} epochs) + {nav_path.name}\n")
    print(f"{'Configuration':34s} | {'#6 no_fix':>9s} | {'#7 cannot_check':>15s} | {'#8 PDOP>6':>9s} | {'Med PDOP':>8s}")
    print("-" * 88)

    all_healthy_rows = None
    for name, syss in configs:
        rows = solve_dataset(precomp, approx_pos, syss)
        n6 = sum(r["flag_6_no_fix"] for r in rows)
        n7 = sum(r["flag_7_cannot_check"] for r in rows)
        n8 = sum(r["flag_8_poor_geometry"] for r in rows)
        pdops = [r["pdop"] for r in rows if r["pdop"] is not None]
        print(f"{name:34s} | {n6:9d} | {n7:15d} | {n8:9d} | {np.median(pdops):8.2f}")
        if syss == {"G", "C", "R", "J"}:
            all_healthy_rows = rows

    out_csv = Path("outputs_geometry") / "member3_all_healthy_spp.csv"
    save_rows_csv(all_healthy_rows, out_csv)
    print(f"\nSaved per-epoch results to {out_csv}")


if __name__ == "__main__":
    main()