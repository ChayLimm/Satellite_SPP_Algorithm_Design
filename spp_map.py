"""
Basic SPP (Single Point Positioning), GPS L1 only.
Uses only Python's "math" and "csv": no GNSS library, no matrix library,
no outlier rejection, no weighting, no smoothing.

PART 1  satellite position (lecture slide, steps 1-11)
PART 2  satellite clock correction
PART 3  receiver position by least squares
"""
import csv
import math

OBS_FILE = "collecteded_data_walk/f9p_collected_walk.obs"
NAV_FILE = "collecteded_data_walk/f9p_collected_walk.nav"
EPOCH = "2026 12 12 07 16 18"      # the epoch printed step by step (GPS time)
SHOW_SAT = "G08"                   # the satellite printed step by step
DAY_START = 6 * 86400              # Saturday: 6 full days since Sunday 00:00

C = 299792458.0                    # speed of light (m/s)
MU = 3.986005e14                   # Earth's gravity constant, GPS (m^3/s^2)
OMEGA_E = 7.2921151467e-5          # Earth's rotation rate (rad/s)
F = -4.442807633e-10               # relativity constant (s/sqrt(m))


# ---------------------------------------------------------------- read files
def num(text):
    return float(text.replace("D", "E"))


def read_nav(path):
    """Return {satellite: [ephemeris, ...]} for GPS."""
    lines = open(path).read().splitlines()
    eph = {}
    for i, line in enumerate(lines):
        if not line.startswith("G"):
            continue

        def get(row, col):
            start = 4 + 19 * col
            return num(lines[i + row][start:start + 19])

        eph.setdefault(line[:3], []).append({
            "af0": get(0, 1), "af1": get(0, 2), "af2": get(0, 3),
            "Crs": get(1, 1), "dn": get(1, 2), "M0": get(1, 3),
            "Cuc": get(2, 0), "e": get(2, 1), "Cus": get(2, 2), "sqrtA": get(2, 3),
            "toe": get(3, 0), "Cic": get(3, 1), "Omega0": get(3, 2), "Cis": get(3, 3),
            "i0": get(4, 0), "Crc": get(4, 1), "omega": get(4, 2), "OmegaDot": get(4, 3),
            "IDOT": get(5, 0), "health": get(6, 1), "TGD": get(6, 2),
        })
    return eph


def read_obs(path, signals=None):
    """Return [(time text, seconds of GPS week, {satellite: pseudorange})]."""
    epochs = []
    header = True
    for line in open(path):
        if header:
            header = "END OF HEADER" not in line
        elif line.startswith(">"):
            p = line.split()
            t = DAY_START + int(p[4]) * 3600 + int(p[5]) * 60 + float(p[6])
            epochs.append((" ".join(p[1:6]) + " " + p[6][:2], t, {}))
        elif line.startswith("G") and line[3:17].strip():
            epochs[-1][2][line[:3]] = float(line[3:17])
            # In this walk file S1C is the fourth GPS observation.
            if signals is not None and line[51:65].strip():
                signals.setdefault(t, {})[line[:3]] = float(line[51:65])
    return epochs


def choose_ephemeris(records, t):
    """Healthy record with toe closest to t, at most 2 hours away."""
    good = [r for r in records if r["health"] == 0 and abs(t - r["toe"]) <= 7200]
    return min(good, key=lambda r: abs(t - r["toe"])) if good else None


# ---------------------------------------------------------- PART 1 and PART 2
def satellite(eph, t_receive, P, show=False):
    """Satellite X, Y, Z (ECEF, at sending time) and clock error in seconds."""
    # Time the signal was sent
    t = t_receive - P / C
    t = t - (eph["af0"] + eph["af1"] * (t - eph["toe"]))

    # Step 1: orbit size and mean motion (Kepler's 3rd law)
    a = eph["sqrtA"] ** 2
    n0 = math.sqrt(MU / a ** 3)
    n = n0 + eph["dn"]
    # Step 2: time from the reference time
    tk = t - eph["toe"]
    # Step 3: mean anomaly
    Mk = eph["M0"] + n * tk
    # Step 4: eccentric anomaly, by iteration
    e = eph["e"]
    Ek = Mk
    for _ in range(12):
        Ek = Mk + e * math.sin(Ek)
    # Step 5: true anomaly
    fk = math.atan2(math.sqrt(1 - e * e) * math.sin(Ek), math.cos(Ek) - e)
    # Step 6: argument of latitude
    Phik = fk + eph["omega"]
    # Step 7: harmonic corrections
    s2, c2 = math.sin(2 * Phik), math.cos(2 * Phik)
    du = eph["Cus"] * s2 + eph["Cuc"] * c2
    dr = eph["Crs"] * s2 + eph["Crc"] * c2
    di = eph["Cis"] * s2 + eph["Cic"] * c2
    # Step 8: corrected angle, radius and inclination
    u = Phik + du
    r = a * (1 - e * math.cos(Ek)) + dr
    i = eph["i0"] + di + eph["IDOT"] * tk
    # Step 9: position in the orbit plane
    xp, yp = r * math.cos(u), r * math.sin(u)
    # Step 10: longitude of the ascending node
    Omegak = (eph["Omega0"] + (eph["OmegaDot"] - OMEGA_E) * tk
              - OMEGA_E * eph["toe"])
    # Step 11: rotate into ECEF
    X = xp * math.cos(Omegak) - yp * math.cos(i) * math.sin(Omegak)
    Y = xp * math.sin(Omegak) + yp * math.cos(i) * math.cos(Omegak)
    Z = yp * math.sin(i)

    # PART 2: satellite clock error (clock polynomial + relativity - TGD).
    # toc equals toe in these GPS records.
    dts = (eph["af0"] + eph["af1"] * tk + eph["af2"] * tk ** 2
           + F * e * eph["sqrtA"] * math.sin(Ek) - eph["TGD"])

    if show:
        print(f"  sending time t = {t:.6f} s")
        print(f"  1. a = {a:.3f} m, n0 = {n0:.9e}, n = {n:.9e} rad/s")
        print(f"  2. tk = {tk:.6f} s")
        print(f"  3. Mk = {Mk:.9f} rad")
        print(f"  4. Ek = {Ek:.9f} rad")
        print(f"  5. fk = {fk:.9f} rad")
        print(f"  6. Phik = {Phik:.9f} rad")
        print(f"  7. du = {du:.3e} rad, dr = {dr:.3f} m, di = {di:.3e} rad")
        print(f"  8. u = {u:.9f} rad, r = {r:.3f} m, i = {i:.9f} rad")
        print(f"  9. x' = {xp:.3f} m, y' = {yp:.3f} m")
        print(f" 10. Omegak = {Omegak:.9f} rad")
        print(f" 11. X = {X:.3f}  Y = {Y:.3f}  Z = {Z:.3f} m")
        print(f"  satellite clock dts = {dts:.12f} s = {C * dts:.3f} m")
    return X, Y, Z, dts


# -------------------------------------------------------------------- PART 3
def solve_linear(A, b):
    """Solve A x = b by Gaussian elimination."""
    n = len(b)
    M = [list(A[r]) + [b[r]] for r in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            k = M[r][c] / M[c][c]
            for j in range(c, n + 1):
                M[r][j] -= k * M[c][j]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][j] * x[j] for j in range(r + 1, n))) / M[r][r]
    return x


def spp(sats, show=False, weights=None):
    """sats = {name: (X, Y, Z, dts, P)}. Return position, clock, PDOP, residuals."""
    if len(sats) < 4:
        return None
    scales = [math.sqrt(weights[s]) for s in sats] if weights else None
    x = y = z = b = 0.0                       # start at Earth's centre
    for k in range(20):
        H, dP = [], []
        for X, Y, Z, dts, P in sats.values():
            # Earth turns while the signal travels
            rho = math.dist((X, Y, Z), (x, y, z))
            th = OMEGA_E * rho / C
            Xr = X * math.cos(th) + Y * math.sin(th)
            Yr = -X * math.sin(th) + Y * math.cos(th)
            rho = math.dist((Xr, Yr, Z), (x, y, z))
            # measured - predicted, and one row of H
            dP.append(P + C * dts - (rho + b))
            H.append([(x - Xr) / rho, (y - Yr) / rho, (z - Z) / rho, 1.0])
        # Scale rows for weighted least squares. Keep raw H and dP for
        # residuals in metres and ordinary geometric PDOP.
        A, vobs = H, dP
        if scales:
            A = [[a * scale for a in row] for row, scale in zip(H, scales)]
            vobs = [v * scale for v, scale in zip(dP, scales)]
        N = [[sum(h[r] * h[c] for h in A) for c in range(4)] for r in range(4)]
        w = [sum(h[r] * v for h, v in zip(A, vobs)) for r in range(4)]
        d = solve_linear(N, w)
        if d is None:
            return None
        x, y, z, b = x + d[0], y + d[1], z + d[2], b + d[3]
        move = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if show:
            print(f"  round {k + 1}: X = {x:.3f}  Y = {y:.3f}  Z = {z:.3f}"
                  f"  c*dtr = {b:.3f}  moved {move:.4f} m")
        if move < 1e-3:
            break
    else:
        return None
    res = {s: v - sum(h[j] * d[j] for j in range(4))
           for s, v, h in zip(sats, dP, H)}
    if scales:
        N = [[sum(h[r] * h[c] for h in H) for c in range(4)] for r in range(4)]
    q = []
    for j in range(3):
        col = solve_linear(N, [1.0 if r == j else 0.0 for r in range(4)])
        if col is None:
            return None
        q.append(col[j])
    return x, y, z, b, math.sqrt(sum(q)), res


def ecef_to_llh(x, y, z):
    """WGS-84 latitude (deg), longitude (deg), ellipsoid height (m)."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - e2))
    for _ in range(10):
        N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        lat = math.atan2(z + e2 * N * math.sin(lat), p)
    N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    h = p * math.cos(lat) + z * math.sin(lat) - a * a / N
    return math.degrees(lat), math.degrees(math.atan2(y, x)), h


def prepare(eph, t, obs, show=False):
    sats = {}
    for s, P in obs.items():
        rec = choose_ephemeris(eph.get(s, []), t)
        if rec is None:
            if show:
                print(f"{s}: no usable ephemeris, skipped")
            continue
        sats[s] = (*satellite(rec, t, P), P)
    return sats


# ----------------------------------------------------------------------- map
def write_map(points, highlight, path="spp_map.html"):
    """Write a Leaflet map (opens in any browser) of every solved epoch.
    points: [(time, lat, lon, height, satellites, PDOP)], highlight: one of them."""
    import json
    lats = sorted(p[1] for p in points)
    lons = sorted(p[2] for p in points)
    mlat, mlon = lats[len(lats) // 2], lons[len(lons) // 2]
    # zoom to the main track; far-off epochs are still drawn
    core = [p for p in points if abs(p[1] - mlat) < 0.01 and abs(p[2] - mlon) < 0.01]
    bounds = [[min(p[1] for p in core), min(p[2] for p in core)],
              [max(p[1] for p in core), max(p[2] for p in core)]]
    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SPP epochs</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}
.info{background:#fff;padding:6px 10px;font:13px sans-serif;border-radius:4px;box-shadow:0 1px 4px #0004}</style>
</head><body><div id="map"></div><script>
const P = __POINTS__, H = __HIGHLIGHT__;
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 19, attribution: 'Imagery &copy; Esri'});
const map = L.map('map', {layers: [osm]});
L.control.layers({'Street': osm, 'Satellite': sat}).addTo(map);
L.polyline(P.map(p => [p[1], p[2]]), {color: '#3366cc', weight: 2, opacity: 0.6}).addTo(map);
const col = n => n >= 8 ? '#1a9850' : n >= 6 ? '#fdae61' : '#d73027';
P.forEach(p => L.circleMarker([p[1], p[2]], {radius: 3, weight: 0,
    fillColor: col(p[4]), fillOpacity: 0.8})
  .bindPopup(`<b>${p[0]}</b><br>lat ${p[1].toFixed(7)}<br>lon ${p[2].toFixed(7)}`
    + `<br>h ${p[3].toFixed(1)} m<br>${p[4]} sats, PDOP ${p[5].toFixed(2)}`).addTo(map));
L.marker([P[0][1], P[0][2]]).bindPopup('Start ' + P[0][0]).addTo(map);
L.marker([P[P.length-1][1], P[P.length-1][2]]).bindPopup('End ' + P[P.length-1][0]).addTo(map);
L.circleMarker([H[1], H[2]], {radius: 9, color: '#000', weight: 2, fillColor: '#ff00ff', fillOpacity: 0.9})
  .bindPopup(`<b>Step-by-step epoch</b><br>${H[0]}<br>lat ${H[1].toFixed(7)}<br>lon ${H[2].toFixed(7)}`
    + `<br>${H[4]} sats, PDOP ${H[5].toFixed(2)}`).addTo(map).openPopup();
map.fitBounds(__BOUNDS__, {padding: [20, 20]});
const info = L.control({position: 'bottomleft'});
info.onAdd = () => { const d = L.DomUtil.create('div', 'info');
  d.innerHTML = `${P.length} solved epochs<br>`
   + '<span style="color:#1a9850">&#9679;</span> 8+ sats &nbsp;'
   + '<span style="color:#fdae61">&#9679;</span> 6-7 &nbsp;'
   + '<span style="color:#d73027">&#9679;</span> 4-5<br>'
   + '<span style="color:#ff00ff">&#9679;</span> step-by-step epoch'; return d; };
info.addTo(map);
</script></body></html>"""
    html = (html.replace("__POINTS__", json.dumps(points))
                .replace("__HIGHLIGHT__", json.dumps(highlight))
                .replace("__BOUNDS__", json.dumps(bounds)))
    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------- main
def main():
    eph, epochs = read_nav(NAV_FILE), read_obs(OBS_FILE)

    # One epoch, step by step
    name, t, obs = next(e for e in epochs if e[0] == EPOCH)
    print(f"EPOCH {name} GPS time, t = {t:.3f} s of week\n")
    print(f"PART 1-2: {SHOW_SAT}, pseudorange {obs[SHOW_SAT]:.3f} m")
    satellite(choose_ephemeris(eph[SHOW_SAT], t), t, obs[SHOW_SAT], show=True)
    print("\nALL SATELLITES")
    sats = prepare(eph, t, obs, show=True)
    for s, (X, Y, Z, dts, P) in sats.items():
        print(f"{s}: X = {X:.3f}  Y = {Y:.3f}  Z = {Z:.3f}"
              f"  P + c*dts = {P + C * dts:.3f}")
    print("\nPART 3: least squares")
    x, y, z, b, pdop, res = spp(sats, show=True)
    lat, lon, h = ecef_to_llh(x, y, z)
    print(f"\nRESULT  lat = {lat:.7f}  lon = {lon:.7f}  height = {h:.2f} m")
    print(f"        receiver clock = {b / C * 1000:.6f} ms, PDOP = {pdop:.2f}")
    print("        residuals (m):", {s: round(v, 1) for s, v in res.items()})
    highlight = (name, lat, lon, h, len(sats), pdop)

    # Every epoch
    solved = 0
    points = []
    with open("spp_basic_results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["gps_time", "lat", "lon", "height_m", "X", "Y", "Z",
                      "satellites", "PDOP", "worst_satellite", "worst_residual_m"])
        for name, t, obs in epochs:
            sats = prepare(eph, t, obs)
            sol = spp(sats)
            if sol is None:
                out.writerow([name] + [""] * 6 + [len(sats), "", "", ""])
                continue
            solved += 1
            x, y, z, b, pdop, res = sol
            lat, lon, h = ecef_to_llh(x, y, z)
            points.append((name, round(lat, 8), round(lon, 8), round(h, 2),
                           len(sats), round(pdop, 2)))
            worst = max(res, key=lambda s: abs(res[s]))
            out.writerow([name, f"{lat:.8f}", f"{lon:.8f}", f"{h:.3f}",
                          f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", len(sats),
                          f"{pdop:.2f}", worst, f"{res[worst]:.2f}"])
    print(f"\nALL EPOCHS: {solved} of {len(epochs)} solved -> spp_basic_results.csv")
    write_map(points, highlight)
    print("MAP -> spp_map.html (open in a browser)")


if __name__ == "__main__":
    main()