import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sat_geometry_spp import (
    lla_to_ecef,
    parse_rinex3_nav_all,
    parse_rinex3_obs_all,
    precompute_epoch_satellites,
    resolve_data_paths,
    save_rows_csv,
    solve_dataset,
)


def compute_walk_center(rows):
    """Median (lat, lon, alt) of clean 'ok' epochs to anchor local ENU & map viewport."""
    ok_rows = [r for r in rows if r["label"] == "ok" and r["lat_deg"] is not None]
    if not ok_rows:
        ok_rows = [r for r in rows if r["has_fix"] and r["lat_deg"] is not None]
    if not ok_rows:
        return None
    lat0 = float(np.median([r["lat_deg"] for r in ok_rows]))
    lon0 = float(np.median([r["lon_deg"] for r in ok_rows]))
    alt0 = float(np.median([r["alt_m"] for r in ok_rows]))
    return lat0, lon0, alt0


def to_local_enu(lat_deg: float, lon_deg: float, alt_m: float, center):
    ref_lat, ref_lon, ref_alt = center
    p_ref = lla_to_ecef(ref_lat, ref_lon, ref_alt)
    dx, dy, dz = lla_to_ecef(lat_deg, lon_deg, alt_m) - p_ref
    la0, lo0 = math.radians(ref_lat), math.radians(ref_lon)
    east = -math.sin(lo0) * dx + math.cos(lo0) * dy
    north = (
        -math.sin(la0) * math.cos(lo0) * dx
        - math.sin(la0) * math.sin(lo0) * dy
        + math.cos(la0) * dz
    )
    up = (
        math.cos(la0) * math.cos(lo0) * dx
        + math.cos(la0) * math.sin(lo0) * dy
        + math.sin(la0) * dz
    )
    return east, north, up


def wgs84_to_gcj02(lat: float, lon: float):
    """Converts WGS-84 to GCJ-02 for display alignment on Gaode (Amap) 2D campus tiles."""
    a = 6378245.0
    ee = 0.00669342162296594323

    def _t_lat(x, y):
        ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
        return ret

    def _t_lon(x, y):
        ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
        return ret

    dlat = _t_lat(lon - 105.0, lat - 35.0)
    dlon = _t_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = 1.0 - ee * (math.sin(radlat) ** 2)
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1.0 - ee)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    return lat + dlat, lon + dlon


def save_diagnostics_figure(config_summary, all_rows, center, out_png: Path, max_radius_m: float = 1200.0):
    """Generates a 4-panel verification figure for Problems #6 (56), #7 (23), and #8 (38)."""
    ok_e, ok_n, ok_h, ok_idx = [], [], [], []
    f7_e, f7_n, f7_h, f7_idx = [], [], [], []
    f8_e, f8_n, f8_h, f8_idx = [], [], [], []
    pdop_idx, pdop_val = [], []
    out_view = 0

    for r in all_rows:
        if not r["has_fix"]:
            continue
        idx = r["epoch_idx"]
        pdop_idx.append(idx)
        pdop_val.append(r["pdop"])
        ee, nn, _ = to_local_enu(r["lat_deg"], r["lon_deg"], r["alt_m"], center)
        if math.hypot(ee, nn) > max_radius_m:
            out_view += 1
            continue
        if r["flag_7_cannot_check"]:
            f7_e.append(ee); f7_n.append(nn); f7_h.append(r["alt_m"]); f7_idx.append(idx)
        elif r["flag_8_poor_geometry"]:
            f8_e.append(ee); f8_n.append(nn); f8_h.append(r["alt_m"]); f8_idx.append(idx)
        else:
            ok_e.append(ee); ok_n.append(nn); ok_h.append(r["alt_m"]); ok_idx.append(idx)

    fig = plt.figure(figsize=(13, 8.5), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.35, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    labels = [c[0] for c in config_summary]
    counts = [c[1] for c in config_summary]
    bars = ax1.bar(labels, counts, color=["#94a3b8", "#64748b", "#3b82f6", "#16a34a"], width=0.55)
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 3, str(c), ha="center", va="bottom", fontweight="bold")
    ax1.set_title("Problem #6: No-Fix Epochs by Healthy Systems Used", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Epochs with no position")
    ax1.set_ylim(0, max(counts) + 25)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(pdop_idx, pdop_val, color="#2563eb", linewidth=0.85, alpha=0.85, label="PDOP (G+C+R+J)")
    ax2.axhline(6.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Threshold: PDOP = 6.0")
    ax2.set_yscale("log")
    ax2.set_title("Problems #7 & #8: PDOP Across Walk (38 Epochs > 6)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch index")
    ax2.set_ylabel("PDOP (log scale)")
    ax2.set_ylim(0.8, 500)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(ok_e, ok_n, s=4, color="#16a34a", alpha=0.65, label=f"OK ({len(ok_e)} in view)")
    ax3.scatter(f8_e, f8_n, s=26, color="#f59e0b", edgecolors="black", linewidths=0.4, zorder=4,
                label=f"#8 Poor geometry only ({len(f8_e)} in view)")
    ax3.scatter(f7_e, f7_n, s=30, color="#dc2626", marker="x", linewidths=1.4, zorder=5,
                label=f"#7 Cannot check + PDOP>6 ({len(f7_e)} in view)")
    ax3.set_title(f"Campus Track (All Healthy G+C+R+J, {out_view} outside 1.2 km view)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("East (m)")
    ax3.set_ylabel("North (m)")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(ok_idx, np.clip(ok_h, -400, 500), s=3, color="#16a34a", alpha=0.5, label="OK (clipped to [-400, 500] m)")
    ax4.scatter(f8_idx, np.clip(f8_h, -400, 500), s=24, color="#f59e0b", edgecolors="black", linewidths=0.4, zorder=4,
                label="#8 Poor geometry only")
    ax4.scatter(f7_idx, np.clip(f7_h, -400, 500), s=28, color="#dc2626", marker="x", linewidths=1.4, zorder=5,
                label="#7 Cannot check (0.000 m residuals)")
    ax4.axhline(center[2], color="#334155", linestyle=":", linewidth=1.0, label=f"Median OK height ({center[2]:.1f} m)")
    ax4.set_title("Ellipsoid Height: Why #7 & #8 Corrupt Trajectory Precision", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Epoch index")
    ax4.set_ylabel("Ellipsoid height (m)")
    ax4.set_ylim(-420, 520)
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.legend(loc="lower right", fontsize=8)

    plt.suptitle("Member 3 Raw Data Verification: Problems #6 (56), #7 (23), and #8 (38)", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostic figure to {out_png}")


def try_save_folium_map(gps_rows, all_rows, center, out_html: Path, max_radius_m: float = 1200.0):
    """Saves an interactive Gaode 2D campus map with GPS-only vs. All-Healthy toggle & #7/#8 flags."""
    try:
        import folium
    except ImportError:
        print("Optional package 'folium' not installed; skipped interactive HTML map.")
        return

    c_lat, c_lon = wgs84_to_gcj02(center[0], center[1])
    m = folium.Map(location=[c_lat, c_lon], zoom_start=17, max_zoom=18, tiles=None)

    folium.TileLayer(
        tiles="https://webrd02.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}",
        attr="Gaode (Amap)",
        name="Gaode 2D Campus Map",
        max_zoom=18,
    ).add_to(m)

    def add_track_layer(rows, layer_name, ok_color, show_default):
        fg = folium.FeatureGroup(name=layer_name, show=show_default)
        in_ok = in_f7 = in_f8 = outside = 0

        for r in rows:
            if not r["has_fix"] or r["lat_deg"] is None or r["lon_deg"] is None:
                continue
            ee, nn, _ = to_local_enu(r["lat_deg"], r["lon_deg"], r["alt_m"], center)
            if math.hypot(ee, nn) > max_radius_m:
                outside += 1
                continue

            la, lo = wgs84_to_gcj02(r["lat_deg"], r["lon_deg"])
            if r["flag_7_cannot_check"]:
                in_f7 += 1
                color, radius, opacity = "#dc2626", 4.0, 0.95
            elif r["flag_8_poor_geometry"]:
                in_f8 += 1
                color, radius, opacity = "#f59e0b", 3.5, 0.95
            else:
                in_ok += 1
                color, radius, opacity = ok_color, 2.0, 0.78

            tip = (
                f"{layer_name} | ep={r['epoch_idx']} | {r['label']} | "
                f"sats={r['n_sat']}/{r['n_unknowns']} | PDOP={r['pdop']:.2f} | alt={r['alt_m']:.1f}m"
            )
            folium.CircleMarker(
                location=[la, lo],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=opacity,
                tooltip=tip,
            ).add_to(fg)

        fg.add_to(m)
        print(
            f"[Map] {layer_name}: {in_ok + in_f7 + in_f8} in view "
            f"({in_ok} ok, {in_f7} #7 cannot_check, {in_f8} #8 poor_geom only), "
            f"{outside} outside {int(max_radius_m)}m view"
        )

    add_track_layer(gps_rows, "GPS-only (G)", ok_color="#2563eb", show_default=False)
    add_track_layer(all_rows, "All Healthy (G+C+R+J)", ok_color="#16a34a", show_default=True)

    legend_html = """
    <div style="position: fixed; bottom: 25px; left: 25px; z-index: 9999;
                background: white; padding: 10px 14px; border: 1px solid #bbb;
                border-radius: 6px; font-size: 12px; line-height: 1.6;
                box-shadow: 0 2px 6px rgba(0,0,0,0.2);">
      <b>Member 3: Satellites &amp; Geometry</b><br>
      <span style="color:#2563eb;">&#9679;</span> GPS-only (ok)<br>
      <span style="color:#16a34a;">&#9679;</span> All Healthy G+C+R+J (ok)<br>
      <span style="color:#f59e0b;">&#9679;</span> #8 Poor geometry only (PDOP &gt; 6)<br>
      <span style="color:#dc2626;">&#9679;</span> #7 Cannot check (n_sat = n_unk, 0 residual)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_html))
    print(f"Saved Gaode 2D interactive map to {out_html}")


def main():
    obs_path, nav_path = resolve_data_paths()
    ephems_kepler, ephems_glo = parse_rinex3_nav_all(nav_path)
    approx_pos, epochs = parse_rinex3_obs_all(obs_path)
    precomp = precompute_epoch_satellites(epochs, approx_pos, ephems_kepler, ephems_glo)

    out_dir = Path("outputs_geometry")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_g = solve_dataset(precomp, approx_pos, {"G"})
    rows_gc = solve_dataset(precomp, approx_pos, {"G", "C"})
    rows_gcr = solve_dataset(precomp, approx_pos, {"G", "C", "R"})
    rows_all = solve_dataset(precomp, approx_pos, {"G", "C", "R", "J"})

    save_rows_csv(rows_g, out_dir / "spp_gps_only.csv")
    save_rows_csv(rows_all, out_dir / "spp_all_healthy_gcrj.csv")
    print(f"Saved CSV exports to {out_dir}/")

    config_summary = [
        ("G only", sum(r["flag_6_no_fix"] for r in rows_g)),
        ("G + C", sum(r["flag_6_no_fix"] for r in rows_gc)),
        ("G + C + R", sum(r["flag_6_no_fix"] for r in rows_gcr)),
        ("All Healthy\n(G+C+R+J)", sum(r["flag_6_no_fix"] for r in rows_all)),
    ]

    center = compute_walk_center(rows_all)
    save_diagnostics_figure(config_summary, rows_all, center, out_dir / "member3_raw_diagnostics.png")
    try_save_folium_map(rows_g, rows_all, center, out_dir / "trajectory_map.html")


if __name__ == "__main__":
    main()