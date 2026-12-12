r"""POST-HOC realistic CBC injection pilot in frozen whitened backgrounds.

Uses IMRPhenomD / IMRPhenomD_NRTidalv2 polarizations, H1 antenna projection,
and representative published O3b/O4a H1 ASD curves to whiten each physical
waveform before adding it to the already-whitened quiet pieces. Frozen models
and validation thresholds are unchanged.

    python src\inject_realistic.py

SNR definition (a PROXY, not a matched-filter SNR): each unit-norm whitened
template is multiplied by snr * (standard deviation of that quiet piece), then
added to the piece. The same injection is reused at every SNR and every method.
Distance is not modelled: loudness is set by the SNR, only the SHAPE is physical.
SNR 0 means no injection, so its rows are the zero-signal false-alarm rate.

The waveform uses a representative period ASD rather than each source file's
raw PSD. This avoids multi-gigabyte raw downloads while keeping a measured,
frequency-dependent H1 noise curve. Results remain a post-hoc simulated-signal
response study, not an O4 glitch detection or real-GW sensitivity result.
"""
from __future__ import annotations

from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time
from scipy import signal
import requests
import ripplegw

import common as C
import train_dense as D
import final_eval as F
from train_dense import to_slices, combine, slice_errors

FS, BLOCK, N = 4096, 4096, 16384
LONG_SECONDS = 32
NLONG = FS * LONG_SECONDS
N_FILES_PER_PERIOD = 5
SNRS = [0, 4, 6, 8, 10, 12, 15, 20, 30]
BOOTSTRAPS = 1000
SEED = 20261208
METHODS = ["energy-max", "dense-max", "conv-max",
           "energy-top5", "dense-top5", "conv-top5"]
PERIODS = [("O3b matched", "o3b_matched"), ("O4a", "o4a")]
ASD_ROOT = C.PROJECT / "data" / "ligo" / "representative_asd"
RESULT_CSV = C.RUNS / "realistic_injection_results.csv"
PLOT_PATH = C.RUNS / "realistic_injection_curves.png"
MANIFEST = C.RUNS / "realistic_injection_manifest.csv"
RHO50_CSV = C.RUNS / "realistic_injection_rho50.csv"
PARAMS_CSV = C.RUNS / "realistic_injection_params.csv"   # one row per injection (audit trail)
PARAM_ROWS: list[dict] = []
rng = np.random.default_rng(SEED)
ASD_URLS = {
    "O3b matched": "https://dcc.ligo-wa.caltech.edu/public/0204/G2502630/001/h1O3b_200319_0315_0414_asd.txt",
    "O4a": "https://dcc.ligo-wa.caltech.edu/public/0204/G2502630/001/h1O4a_231222_1300_1400_asd.txt",
}


def strain_scores(W: np.ndarray, ck: dict, nets: dict) -> dict[str, np.ndarray]:
    out = {}
    S = to_slices((W - ck["dense"]["mu"]) / ck["dense"]["sd"])
    for k, v in combine((S ** 2).mean(2)).items():
        out[f"energy-{k}"] = v
    for name, net in nets.items():
        S = to_slices((W - ck[name]["mu"]) / ck[name]["sd"])
        for k, v in combine(slice_errors(net, S, F.DEV)).items():
            out[f"{name}-{k}"] = v
    return out

# Fixed bank declared before scoring. The BNS template includes a tidal model;
# the NSBH and BBH templates use the aligned-spin inspiral-merger-ringdown model.
BANK = {
    "BNS_1p2_2p0_NRTidal": "IMRPhenomD_NRTidalv2",
    "NSBH_5_10_by_1p2_2": "IMRPhenomD",
    "BBH_10_35_by_8_25": "IMRPhenomD",
}
MODELS = {name: ripplegw.waveform(model, f_ref=20.0) for name, model in BANK.items()}
FMIN = {"BNS_1p2_2p0_NRTidal": 40.0,
        "NSBH_5_10_by_1p2_2": 20.0,
        "BBH_10_35_by_8_25": 20.0}


def selected_files(split: str) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(C.DATASET / f"meta_{split}.csv")
    quiet = meta.loc[meta.kind.eq("quiet")].copy().reset_index(drop=True)
    starts = np.unique(np.floor(quiet.gps.to_numpy() / BLOCK).astype(np.int64) * BLOCK)
    indices = np.linspace(0, len(starts) - 1, N_FILES_PER_PERIOD).round().astype(int)
    chosen = starts[indices]
    selected = quiet.loc[(np.floor(quiet.gps / BLOCK) * BLOCK).isin(chosen)].copy()
    selected["source_file_start"] = (np.floor(selected.gps / BLOCK) * BLOCK).astype(np.int64)
    return selected.reset_index(drop=True), chosen


def load_representative_asd(period: str) -> tuple[np.ndarray, np.ndarray, dict]:
    url = ASD_URLS[period]
    ASD_ROOT.mkdir(parents=True, exist_ok=True)
    path = ASD_ROOT / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"downloading representative {period} H1 ASD: {path.name}", flush=True)
        response = requests.get(url, timeout=(30, 120))
        response.raise_for_status()
        if len(response.content) < 100_000:
            raise RuntimeError(f"ASD file download is unexpectedly small: {len(response.content)} bytes")
        path.write_bytes(response.content)
    table = np.loadtxt(path, comments="#")
    freq, asd = table[:, 0], table[:, 1]
    if len(freq) < 1000 or not np.isfinite(asd).all():
        raise ValueError(f"Invalid ASD table: {path}")
    return freq, np.maximum(asd, np.finfo(float).tiny), dict(period=period,
        asd_file=path.name, asd_url=url, asd_source="representative one-hour H1 ASD")


def antenna_h1(gps: float, ra: float, dec: float, psi: float) -> tuple[float, float]:
    """H1 plus/cross responses; geometry follows the published GWFAST H1 config."""
    lat, lon, xaxis = np.deg2rad([46.455, -119.408, 170.99924234706103])
    gmst = Time(gps, format="gps").sidereal_time("mean", "greenwich").to_value("rad")
    x = ra - lon - gmst
    a = (0.0625 * np.sin(2*xaxis) * (3-np.cos(2*lat)) * (3-np.cos(2*dec)) * np.cos(2*x)
         - 0.25 * np.cos(2*xaxis) * np.sin(lat) * (3-np.cos(2*dec)) * np.sin(2*x)
         + 0.25 * np.sin(2*xaxis) * np.sin(2*lat) * np.sin(2*dec) * np.cos(x)
         - 0.5 * np.cos(2*xaxis) * np.cos(lat) * np.sin(2*dec) * np.sin(x)
         + 0.75 * np.sin(2*xaxis) * (np.cos(lat) * np.cos(dec))**2)
    b = (np.cos(2*xaxis) * np.sin(lat) * np.sin(dec) * np.cos(2*x)
         + 0.25 * np.sin(2*xaxis) * (3-np.cos(2*lat)) * np.sin(dec) * np.sin(2*x)
         + np.cos(2*xaxis) * np.cos(lat) * np.cos(dec) * np.cos(x)
         + 0.5 * np.sin(2*xaxis) * np.sin(2*lat) * np.cos(dec) * np.sin(x))
    fp = a * np.cos(2*psi) + b * np.sin(2*psi)
    fc = b * np.cos(2*psi) - a * np.sin(2*psi)
    return float(fp), float(fc)


def source_params(family: str) -> dict:
    if family == "BNS_1p2_2p0_NRTidal":
        m1, m2 = rng.uniform(1.2, 2.0, size=2)
        lam1, lam2 = rng.uniform(100, 800, size=2)
        model_params = {"lambda_1": lam1, "lambda_2": lam2,
                        "s1_z": 0.0, "s2_z": 0.0}
    elif family == "NSBH_5_10_by_1p2_2":
        m1, m2 = rng.uniform(5.0, 10.0), rng.uniform(1.2, 2.0)
        model_params = {"s1_z": rng.uniform(-0.4, 0.4), "s2_z": 0.0}
    else:
        m1, m2 = rng.uniform(10.0, 35.0), rng.uniform(8.0, 25.0)
        if m2 > m1:
            m1, m2 = m2, m1
        model_params = {"s1_z": rng.uniform(-0.5, 0.5),
                        "s2_z": rng.uniform(-0.5, 0.5)}
    total = m1 + m2
    eta = m1 * m2 / total**2
    mc = (m1 * m2)**(3/5) / total**(1/5)
    model_params.update(M_c=mc, eta=eta, d_L=1.0,
                        phase_c=rng.uniform(0, 2*np.pi),
                        iota=np.arccos(rng.uniform(-1, 1)))
    return {"m1": float(m1), "m2": float(m2), **model_params}


def bandpass_white(z: np.ndarray) -> np.ndarray:
    # Same 10--1000 Hz saved-strain band as the dataset builder. GWpy's default
    # IIR bandpass is a zero-phase Chebyshev design with 2 dB/30 dB tolerances.
    sos = signal.iirdesign(wp=[10, 1000], ws=[10/1.5, 1000*1.5],
                           gpass=2, gstop=30, fs=FS, output="sos")
    return signal.sosfiltfilt(sos, z)


def waveform_piece(family: str, gps: float, freqs_asd: np.ndarray,
                   asd: np.ndarray, seed_rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    params = source_params(family)
    ra = seed_rng.uniform(0, 2*np.pi)
    dec = np.arcsin(seed_rng.uniform(-1, 1))
    psi = seed_rng.uniform(0, 2*np.pi)
    fp, fc = antenna_h1(gps, ra, dec, psi)

    f = np.fft.rfftfreq(NLONG, d=1/FS)
    fmin = FMIN[family]
    active = (f >= fmin) & (f <= 1000.0)
    model_params = {k: v for k, v in params.items()
                    if k not in ("m1", "m2")}
    pol = MODELS[family](jnp.asarray(f[active]), model_params)
    hp = np.asarray(pol["p"], dtype=np.complex128)
    hx = np.asarray(pol["c"], dtype=np.complex128)
    detector = np.zeros_like(f, dtype=np.complex128)
    detector[active] = fp * hp + fc * hx

    # Convert physical frequency-domain strain to the time domain, whiten with
    # the REPRESENTATIVE period ASD (not this piece's own PSD), and apply the
    # dataset's band.
    asd_long = np.interp(f, freqs_asd, asd)
    z_fd = detector / asd_long
    z_long = np.fft.irfft(z_fd, n=NLONG)
    z_long = bandpass_white(z_long)

    # Place merger at a random point in the 4 s piece, away from both edges.
    peak = int(np.argmax(np.abs(z_long)))
    tc = int(seed_rng.uniform(2.5, 3.5) * FS)
    anchor = 20 * FS
    z_long = np.roll(z_long, anchor - peak)
    left = anchor - tc
    template = z_long[left:left + N].copy()
    norm = float(np.linalg.norm(template))
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError(f"Invalid whitened waveform for {family}")
    template /= norm
    info = dict(family=family, model=BANK[family], m1_msun=params["m1"],
                m2_msun=params["m2"], fmin_hz=fmin, ra_rad=ra,
                dec_rad=dec, psi_rad=psi, iota_rad=params["iota"],
                Fplus=fp, Fcross=fc, coalescence_offset_s=tc/FS)
    return template.astype(np.float32), info


def score_period(label: str, split: str) -> tuple[list[dict], list[dict]]:
    meta, starts = selected_files(split)
    W, M = D.load_w(split)
    quiet = M.kind.eq("quiet").to_numpy()
    Wq, Mq = W[quiet], M.loc[quiet].reset_index(drop=True)
    selected = np.isin(np.floor(Mq.gps / BLOCK).astype(np.int64) * BLOCK, starts)
    Wq, Mq = Wq[selected], Mq.loc[selected].reset_index(drop=True)
    file_ids = (np.floor(Mq.gps / BLOCK).astype(np.int64) * BLOCK).to_numpy()
    print(f"\n{label}: {len(Wq)} quiet pieces across {len(starts)} selected source files")

    ff, asd, asd_manifest = load_representative_asd(label)
    manifest_rows = [dict(**asd_manifest, analysis_window_seconds=N/FS, n_background_files=len(starts),
                          background_files_gps=";".join(map(str, starts)))]

    local_rng = np.random.default_rng(SEED + (1 if label == "O4a" else 2))
    rows = []
    for family in BANK:
        # Independently sampled CBC parameters, sky position, phase, and merger
        # time for each quiet background piece. The exact same injection is
        # evaluated across every SNR and frozen scoring method.
        templates, infos = [], []
        for row in range(len(Wq)):
            tpl, info = waveform_piece(family, float(Mq.gps.iloc[row]), ff, asd, local_rng)
            templates.append(tpl)
            infos.append(info)
            PARAM_ROWS.append(dict(period=label, piece_index=row,
                                   piece_gps=float(Mq.gps.iloc[row]),
                                   source_file_start=int(file_ids[row]), **info))
        H = np.stack(templates).astype(np.float32)
        piece_sigma = np.std(Wq, axis=1).astype(np.float32)
        for snr in SNRS:
            injected = Wq + (np.float32(snr) * piece_sigma[:, None]) * H
            scores = strain_scores(injected, ck, nets)
            for method in METHODS:
                flags = scores[method] > thresholds[method]
                clusters = np.unique(file_ids)
                inverse = np.searchsorted(clusters, file_ids)
                n_cluster = len(clusters)
                n_by_file = np.bincount(inverse, minlength=n_cluster)
                f_by_file = np.bincount(inverse, weights=flags.astype(float), minlength=n_cluster)
                draws = local_rng.integers(0, n_cluster, size=(BOOTSTRAPS, n_cluster))
                boot = f_by_file[draws].sum(1) / n_by_file[draws].sum(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(period=label, waveform=family, approximant=BANK[family],
                                 snr=snr, method=method, n=len(Wq),
                                 n_source_files=n_cluster, flagged=float(flags.mean()),
                                 flagged_lo=float(lo), flagged_hi=float(hi),
                                 median_amplitude_scale=float(snr * np.median(piece_sigma))))
        print(f"  {family}: scored {len(Wq)} matched injections at each SNR", flush=True)
    return rows, manifest_rows


def rho50(group: pd.DataFrame) -> float:
    d = group.sort_values("snr")
    x = d.snr.to_numpy(dtype=float)
    y = np.maximum.accumulate(d.flagged.to_numpy(dtype=float))
    if y[0] >= 0.5:
        return 0.0
    i = int(np.searchsorted(y, 0.5))
    if i >= len(y):
        return float("nan")
    if y[i] == y[i - 1]:
        return float(x[i])
    return float(x[i - 1] + (0.5-y[i-1])*(x[i]-x[i-1])/(y[i]-y[i-1]))


def main() -> None:
    global ck, nets, thresholds
    ck, _, nets = F.load_frozen()
    Wv, _ = D.load_w("val")
    sv = strain_scores(Wv, ck, nets)
    thresholds = {m: float(np.percentile(sv[m], 99)) for m in METHODS}
    print("Frozen validation alarm levels:", {m: round(t, 4) for m, t in thresholds.items()})

    all_rows, all_manifest = [], []
    for label, split in PERIODS:
        rows, manifest = score_period(label, split)
        all_rows.extend(rows)
        all_manifest.extend(manifest)

    R = pd.DataFrame(all_rows)
    R.to_csv(RESULT_CSV, index=False)
    rho = (R.groupby(["period", "waveform", "method"])
           .apply(rho50, include_groups=False).rename("rho50").reset_index())
    rho.to_csv(RHO50_CSV, index=False)
    pd.DataFrame(all_manifest).to_csv(MANIFEST, index=False)
    pd.DataFrame(PARAM_ROWS).to_csv(PARAMS_CSV, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    colors = {"energy-max": "gray", "dense-max": "tab:blue", "conv-max": "tab:orange"}
    styles = {"O3b matched": "--", "O4a": "-"}
    for ax, family in zip(axes, BANK):
        for (method, period), d in R[(R.waveform == family) &
                                     R.method.isin(colors)].groupby(["method", "period"]):
            d = d.sort_values("snr")
            ax.plot(d.snr, 100*d.flagged, color=colors[method], ls=styles[period],
                    label=f"{method}, {period}")
            ax.fill_between(d.snr, 100*d.flagged_lo, 100*d.flagged_hi,
                            color=colors[method], alpha=0.08)
        ax.set_title(family.replace("_", " "))
            zero = d[d.snr.eq(0)]
            if len(zero):
                ax.scatter(zero.snr, 100*zero.flagged, marker="s", facecolors="none",
                           edgecolors=colors[method], zorder=5,
                           label="SNR-0 baseline" if method == "energy-max" and period == "O3b matched" else None)
            ax.set_xlabel("SNR proxy (unit-norm template x piece std)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("pieces flagged (%)")
    axes[0].legend(fontsize=7)
    fig.suptitle("POST-HOC simulated IMR waveform response (file-cluster intervals; SNR-0 baseline marked)")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=200)
    print(f"\nSaved {RESULT_CSV.relative_to(C.PROJECT)}")
    print(f"Saved {PLOT_PATH.relative_to(C.PROJECT)}")
    print(f"Saved {MANIFEST.relative_to(C.PROJECT)}")
    print(f"Saved {RHO50_CSV.relative_to(C.PROJECT)}")
    print(f"Saved {PARAMS_CSV.relative_to(C.PROJECT)}")
    print("Interpret as simulated waveform response only; no O4 glitch labels or real-event detection claims.")


if __name__ == "__main__":
    main()
