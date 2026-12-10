"""Toy illustration on synthetic data: why bin distance matters for action token uncertainty.

Inspired by Kweon et al., AUC-CoT: Action-Uncertainty-Conditioned Chain-of-Thought
Reasoning for Vision-Language-Action Models (arXiv:2612.03209).

One action token position is modeled as a categorical distribution over N_BINS
ordered bins (a toy choice). Two summaries of that distribution are compared.
  * Shannon entropy, which ignores the order of the bins.
  * Expected absolute bin distance between two independent draws, E|i - j|.
    This is a simple distance-aware spread chosen for this toy.
    It is NOT the metric from the paper.
No robot, no model and no real data are used. All numbers come from this script.

All numbers are computed with the Python standard library only, so results.json
is identical whether or not numpy/matplotlib are installed. The figure is drawn
with matplotlib when it is available, otherwise with a small built-in PNG writer.
"""
import json
import math
import os
import random
import struct
import zlib

try:  # optional: nicer figure if matplotlib (and numpy) are installed
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # noqa: BLE001 - any import problem means: use the fallback
    plt = None
    HAVE_MPL = False

N_BINS = 256          # toy number of action bins for one token position
PEAK_SIGMA = 3.0      # width (in bins) of each peak in the separation sweep
N_POP = 600           # random distributions per family in the population
FAR_SEP = 30.0        # toy cutoff (bins) used only to style markers in the plot
SEED = 0

BINS = [float(i) for i in range(N_BINS)]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


# ---------------------------------------------------------------------------
# Distributions and measures (pure Python)
# ---------------------------------------------------------------------------

def _normalize(p):
    s = math.fsum(p)
    return [x / s for x in p]


def peak(mu, sigma):
    """Discretized Gaussian bump over the bins, normalized to sum to one."""
    return _normalize([math.exp(-0.5 * ((b - mu) / sigma) ** 2) for b in BINS])


def bimodal(center, sep, sigma, w):
    """Two bumps of equal width, sep bins apart, with weights w and 1 - w."""
    a = peak(center - sep / 2.0, sigma)
    b = peak(center + sep / 2.0, sigma)
    return _normalize([w * x + (1.0 - w) * y for x, y in zip(a, b)])


def entropy(p):
    """Shannon entropy in nats. Bin order plays no role."""
    return -math.fsum(q * math.log(q) for q in p if q > 1e-300)


def pair_distance(p):
    """Expected |i - j| in bins for two independent draws i, j from p.

    For unit-spaced bins, E|i - j| = 2 * sum_k F(k) * (1 - F(k)), where F is
    the CDF. This equals sum_ij p_i p_j |i - j| but costs O(N) instead of O(N^2).
    """
    cdf = 0.0
    terms = []
    for q in p[:-1]:
        cdf += q
        terms.append(cdf * (1.0 - cdf))
    return 2.0 * math.fsum(terms)


def match_unimodal_sigma(target_h, lo=0.5, hi=80.0):
    """Bisection for the single-peak width whose entropy equals target_h."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if entropy(peak(128.0, mid)) < target_h:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    for rank, i in enumerate(order):
        r[i] = float(rank)
    return r


def _pearson(a, b):
    n = len(a)
    ma = math.fsum(a) / n
    mb = math.fsum(b) / n
    cov = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.fsum((x - ma) ** 2 for x in a)
    vb = math.fsum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb)


def spearman(x, y):
    """Spearman rank correlation (ties are negligible for continuous inputs)."""
    return float(_pearson(_ranks(x), _ranks(y)))


# ---------------------------------------------------------------------------
# Figure with matplotlib
# ---------------------------------------------------------------------------

def plot_matplotlib(d, path):
    """Black and white friendly, 900 x 540 px at dpi 120."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.5))
    l1, = ax1.plot(d["seps"], d["sweep_h"], "k-", lw=2, label="entropy (nats)")
    ax1b = ax1.twinx()
    l2, = ax1b.plot(d["seps"], d["sweep_d"], "k--", lw=2, label="E|i - j| (bins)")
    ax1.set_xlabel("separation between two peaks (bins)")
    ax1.set_ylabel("entropy (nats)")
    ax1b.set_ylabel("expected bin distance E|i - j|")
    ax1.set_title("A. Two peaks moving apart", fontsize=10)
    ax1.legend(handles=[l1, l2], loc="lower right", fontsize=8)

    near = [s < FAR_SEP for s in d["bi_sep"]]
    nh = [h for h, m in zip(d["bi_h"], near) if m]
    nd = [v for v, m in zip(d["bi_d"], near) if m]
    fh = [h for h, m in zip(d["bi_h"], near) if not m]
    fd = [v for v, m in zip(d["bi_d"], near) if not m]
    h_bi, d_uni, d_bi = d["h_bi"], d["d_uni"], d["d_bi"]

    ax2.scatter(d["uni_h"], d["uni_d"], s=10, facecolors="none", edgecolors="0.5",
                linewidths=0.6, label="one peak")
    ax2.scatter(nh, nd, s=12, marker="^", facecolors="none",
                edgecolors="0.2", linewidths=0.6, label="two peaks, sep < %d" % FAR_SEP)
    ax2.scatter(fh, fd, s=12, marker="x", c="k",
                linewidths=0.6, label="two peaks, sep >= %d" % FAR_SEP)
    ax2.plot([h_bi, h_bi], [d_uni, d_bi], "k:", lw=1.5)
    ax2.scatter([h_bi, h_bi], [d_uni, d_bi], s=60, marker="s",
                facecolors="white", edgecolors="k", linewidths=1.5, zorder=5)
    ax2.annotate("same entropy", (h_bi, 0.5 * (d_uni + d_bi)),
                 xytext=(6, 0), textcoords="offset points", fontsize=8)
    ax2.set_xlabel("entropy (nats)")
    ax2.set_ylabel("expected bin distance E|i - j|")
    ax2.set_title("B. Random population", fontsize=10)
    ax2.legend(loc="upper left", fontsize=7)

    fig.suptitle("Synthetic data toy: one action token, %d ordered bins" % N_BINS,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fallback figure: tiny grayscale rasterizer + PNG writer (standard library)
# ---------------------------------------------------------------------------

GLYPHS = {
    "A": ".#./#.#/###/#.#/#.#", "B": "##./#.#/##./#.#/##.", "C": ".##/#../#../#../.##",
    "D": "##./#.#/#.#/#.#/##.", "E": "###/#../##./#../###", "F": "###/#../##./#../#..",
    "G": ".##/#../#.#/#.#/.##", "H": "#.#/#.#/###/#.#/#.#", "I": "###/.#./.#./.#./###",
    "J": "..#/..#/..#/#.#/.#.", "K": "#.#/#.#/##./#.#/#.#", "L": "#../#../#../#../###",
    "M": "#.#/###/###/#.#/#.#", "N": "##./#.#/#.#/#.#/#.#", "O": ".#./#.#/#.#/#.#/.#.",
    "P": "##./#.#/##./#../#..", "Q": ".#./#.#/#.#/##./.##", "R": "##./#.#/##./#.#/#.#",
    "S": ".##/#../.#./..#/##.", "T": "###/.#./.#./.#./.#.", "U": "#.#/#.#/#.#/#.#/###",
    "V": "#.#/#.#/#.#/#.#/.#.", "W": "#.#/#.#/###/###/#.#", "X": "#.#/#.#/.#./#.#/#.#",
    "Y": "#.#/#.#/.#./.#./.#.", "Z": "###/..#/.#./#../###",
    "0": "###/#.#/#.#/#.#/###", "1": ".#./##./.#./.#./###", "2": "##./..#/.#./#../###",
    "3": "##./..#/.#./..#/##.", "4": "#.#/#.#/###/..#/..#", "5": "###/#../##./..#/##.",
    "6": ".##/#../###/#.#/###", "7": "###/..#/.#./.#./.#.", "8": "###/#.#/###/#.#/###",
    "9": "###/#.#/###/..#/##.",
    " ": ".../.../.../.../...", ".": ".../.../.../.../.#.", ",": ".../.../.../.#./#..",
    "-": ".../.../###/.../...", "|": ".#./.#./.#./.#./.#.", "(": "..#/.#./.#./.#./..#",
    ")": "#../.#./.#./.#./#..", "<": "..#/.#./#../.#./..#", ">": "#../.#./..#/.#./#..",
    "=": ".../###/.../###/...", ":": ".../.#./.../.#./...",
}
TEXT_SCALE = 2


def text_width(s, scale=TEXT_SCALE):
    return (len(s) * 4 - 1) * scale if s else 0


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))

    def put(self, x, y, v=0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def block(self, x, y, r=0, v=0):
        cx, cy = int(round(x)), int(round(y))
        for yy in range(cy - r, cy + r + 1):
            for xx in range(cx - r, cx + r + 1):
                self.put(xx, yy, v)

    def polyline(self, pts, v=0, r=0, dash=0):
        """Connected line; dash > 0 gives on/off runs of dash pixels."""
        count = 0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            n = max(1, int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)))))
            for i in range(n):
                if not dash or (count // dash) % 2 == 0:
                    t = i / n
                    self.block(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, v)
                count += 1
        if pts and (not dash or (count // dash) % 2 == 0):
            self.block(pts[-1][0], pts[-1][1], r, v)

    def line(self, x0, y0, x1, y1, v=0, r=0, dash=0):
        self.polyline([(x0, y0), (x1, y1)], v, r, dash)

    def rect(self, x0, y0, x1, y1, v=0, r=0):
        self.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], v, r)

    def fill_rect(self, x0, y0, x1, y1, v):
        for y in range(int(round(y0)), int(round(y1)) + 1):
            for x in range(int(round(x0)), int(round(x1)) + 1):
                self.put(x, y, v)

    def circle(self, cx, cy, rad, v=0):
        steps = max(16, int(4 * math.pi * rad))
        for k in range(steps):
            a = 2.0 * math.pi * k / steps
            self.put(cx + rad * math.cos(a), cy + rad * math.sin(a), v)

    def text(self, x, y, s, v=0, scale=TEXT_SCALE, vertical=False):
        """Draw text with its top-left at (x, y); vertical text reads bottom to top from (x, y)."""
        x, y = int(round(x)), int(round(y))
        for k, ch in enumerate(s.upper()):
            rows = GLYPHS.get(ch, GLYPHS[" "]).split("/")
            for gy, row in enumerate(rows):
                for gx, c in enumerate(row):
                    if c != "#":
                        continue
                    for sy in range(scale):
                        for sx in range(scale):
                            if vertical:
                                self.put(x + gy * scale + sy, y - (k * 4 + gx) * scale - sx, v)
                            else:
                                self.put(x + (k * 4 + gx) * scale + sx, y + gy * scale + sy, v)

    def save_png(self, path):
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                        for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Frame:
    """Maps data coordinates to pixel coordinates inside a plot box."""

    def __init__(self, left, top, right, bottom, xlim, ylim):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
        self.xlim, self.ylim = xlim, ylim

    def x(self, v):
        return self.left + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.right - self.left)

    def y(self, v):
        return self.bottom - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.bottom - self.top)


def _pad(lo, hi, frac=0.06):
    span = (hi - lo) or 1.0
    return lo - frac * span, hi + frac * span


def nice_ticks(lo, hi, target=5):
    """Round tick values (1, 2, 2.5, 5 x 10^k steps) with matching labels."""
    span = hi - lo
    mag = 10.0 ** math.floor(math.log10(span / target))
    step = 10.0 * mag
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if span / (m * mag) <= target + 1:
            step = m * mag
            break
    dec = 0
    while dec < 4 and abs(step * 10 ** dec - round(step * 10 ** dec)) > 1e-6:
        dec += 1
    out = []
    k = int(math.ceil(lo / step - 1e-9))
    while k * step <= hi + 1e-9 * span:
        v = k * step
        out.append((v, "0" if k == 0 else "%.*f" % (dec, v)))
        k += 1
    return out


def draw_axes(cv, fr, xlabel, ylabel):
    cv.rect(fr.left, fr.top, fr.right, fr.bottom)
    for v, s in nice_ticks(*fr.xlim):
        px = fr.x(v)
        cv.line(px, fr.bottom, px, fr.bottom + 5)
        cv.text(px - text_width(s) / 2.0, fr.bottom + 10, s)
    for v, s in nice_ticks(*fr.ylim):
        py = fr.y(v)
        cv.line(fr.left - 5, py, fr.left, py)
        cv.text(fr.left - 9 - text_width(s), py - 5, s)
    cv.text((fr.left + fr.right - text_width(xlabel)) / 2.0, fr.bottom + 33, xlabel)
    cv.text(fr.left - 64, (fr.top + fr.bottom + text_width(ylabel)) / 2.0, ylabel, vertical=True)


def draw_right_axis(cv, fr, ylabel):
    for v, s in nice_ticks(*fr.ylim):
        py = fr.y(v)
        cv.line(fr.right, py, fr.right + 5, py)
        cv.text(fr.right + 9, py - 5, s)
    cv.text(fr.right + 42, (fr.top + fr.bottom + text_width(ylabel)) / 2.0, ylabel, vertical=True)


def _triangle(cv, x, y, v):
    cv.polyline([(x, y - 4), (x - 4, y + 3), (x + 4, y + 3), (x, y - 4)], v)


def _cross(cv, x, y, v):
    cv.line(x - 3, y - 3, x + 3, y + 3, v)
    cv.line(x - 3, y + 3, x + 3, y - 3, v)


def _square(cv, x, y):
    cv.fill_rect(x - 5, y - 5, x + 5, y + 5, 255)
    cv.rect(x - 5, y - 5, x + 5, y + 5, 0, r=1)


def plot_fallback(d, path):
    """Grayscale 900 x 600 PNG drawn without matplotlib."""
    W, H = 900, 600
    top, bottom = 70, 440
    cv = Canvas(W, H)
    title = "SYNTHETIC DATA TOY: ONE ACTION TOKEN, %d ORDERED BINS" % N_BINS
    cv.text((W - text_width(title)) / 2.0, 12, title)

    # Panel A: separation sweep, entropy (left axis) and E|i-j| (right axis).
    xl = (0.0, float(d["seps"][-1]))
    fa = Frame(90, top, 380, bottom, xl, _pad(min(d["sweep_h"]), max(d["sweep_h"])))
    fr = Frame(90, top, 380, bottom, xl, _pad(min(d["sweep_d"]), max(d["sweep_d"])))
    cv.text(fa.left, 46, "A. TWO PEAKS MOVING APART")
    draw_axes(cv, fa, "SEPARATION BETWEEN PEAKS (BINS)", "ENTROPY (NATS)")
    draw_right_axis(cv, fr, "E|I-J| (BINS)")
    cv.polyline([(fa.x(s), fa.y(h)) for s, h in zip(d["seps"], d["sweep_h"])], r=1)
    cv.polyline([(fr.x(s), fr.y(v)) for s, v in zip(d["seps"], d["sweep_d"])], r=1, dash=8)
    ly = 505
    cv.line(fa.left, ly + 5, fa.left + 30, ly + 5, r=1)
    cv.text(fa.left + 40, ly, "ENTROPY, LEFT AXIS")
    cv.line(fa.left, ly + 25, fa.left + 30, ly + 25, r=1, dash=8)
    cv.text(fa.left + 40, ly + 20, "E|I-J|, RIGHT AXIS")

    # Panel B: random population.
    all_h = d["uni_h"] + d["bi_h"]
    all_d = d["uni_d"] + d["bi_d"]
    fb = Frame(560, top, 870, bottom, _pad(min(all_h), max(all_h)), _pad(min(all_d), max(all_d)))
    cv.text(fb.left, 46, "B. RANDOM POPULATION")
    draw_axes(cv, fb, "ENTROPY (NATS)", "E|I-J| (BINS)")
    for h, v in zip(d["uni_h"], d["uni_d"]):
        cv.circle(fb.x(h), fb.y(v), 3, 140)
    for h, v, s in zip(d["bi_h"], d["bi_d"], d["bi_sep"]):
        if s < FAR_SEP:
            _triangle(cv, fb.x(h), fb.y(v), 60)
    for h, v, s in zip(d["bi_h"], d["bi_d"], d["bi_sep"]):
        if s >= FAR_SEP:
            _cross(cv, fb.x(h), fb.y(v), 0)
    px = fb.x(d["h_bi"])
    y_uni, y_bi = fb.y(d["d_uni"]), fb.y(d["d_bi"])
    cv.line(px, y_uni, px, y_bi, 0, r=0, dash=3)
    _square(cv, px, y_uni)
    _square(cv, px, y_bi)
    cv.text(px + 10, 0.5 * (y_uni + y_bi) - 5, "SAME ENTROPY")

    x0 = fb.left
    cv.circle(x0 + 15, ly + 5, 3, 140)
    cv.text(x0 + 40, ly, "ONE PEAK")
    _triangle(cv, x0 + 15, ly + 25, 60)
    cv.text(x0 + 40, ly + 20, "TWO PEAKS, SEP < %d" % FAR_SEP)
    _cross(cv, x0 + 15, ly + 45, 0)
    cv.text(x0 + 40, ly + 40, "TWO PEAKS, SEP >= %d" % FAR_SEP)
    _square(cv, x0 + 15, ly + 65)
    cv.text(x0 + 40, ly + 60, "SAME-ENTROPY PAIR")

    cv.save_png(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)

    # 1) Separation sweep: two equal narrow peaks move apart around bin 128.
    seps = list(range(0, 162, 2))
    sweep = [bimodal(128.0, float(s), PEAK_SIGMA, 0.5) for s in seps]
    sweep_h = [entropy(p) for p in sweep]
    sweep_d = [pair_distance(p) for p in sweep]
    i12 = seps.index(12)
    i160 = seps.index(160)

    # 2) Equal-entropy pair: far two-peak distribution vs one wider peak.
    p_bi = bimodal(128.0, 100.0, PEAK_SIGMA, 0.5)
    h_bi = entropy(p_bi)
    sig_u = match_unimodal_sigma(h_bi)
    p_uni = peak(128.0, sig_u)
    d_bi, d_uni = pair_distance(p_bi), pair_distance(p_uni)

    # 3) Random population of single-peak and two-peak distributions.
    uni_h, uni_d = [], []
    for _ in range(N_POP):
        mu = rng.uniform(60.0, 196.0)
        sig = rng.uniform(1.0, 30.0)
        p = peak(mu, sig)
        uni_h.append(entropy(p))
        uni_d.append(pair_distance(p))
    bi_h, bi_d, bi_sep = [], [], []
    for _ in range(N_POP):
        sep = rng.uniform(6.0, 140.0)
        sig = rng.uniform(1.0, 4.0)
        w = rng.uniform(0.25, 0.75)
        center = rng.uniform(sep / 2.0 + 15.0, 240.0 - sep / 2.0)
        p = bimodal(center, sep, sig, w)
        bi_h.append(entropy(p))
        bi_d.append(pair_distance(p))
        bi_sep.append(sep)
    rho_uni = spearman(uni_h, uni_d)
    rho_bi = spearman(bi_h, bi_d)

    results = {
        "n_bins": N_BINS,
        "entropy_sep12": round(sweep_h[i12], 4),
        "entropy_sep160": round(sweep_h[i160], 4),
        "pairdist_sep12": round(sweep_d[i12], 3),
        "pairdist_sep160": round(sweep_d[i160], 3),
        "matched_entropy": round(h_bi, 4),
        "pairdist_uni_matched": round(d_uni, 3),
        "pairdist_bi_matched": round(d_bi, 3),
        "spearman_unimodal": round(rho_uni, 4),
        "spearman_bimodal": round(rho_bi, 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    data = {
        "seps": seps, "sweep_h": sweep_h, "sweep_d": sweep_d,
        "uni_h": uni_h, "uni_d": uni_d,
        "bi_h": bi_h, "bi_d": bi_d, "bi_sep": bi_sep,
        "h_bi": h_bi, "d_uni": d_uni, "d_bi": d_bi,
    }
    fig_path = os.path.join(OUT_DIR, "figure.png")
    if HAVE_MPL:
        plot_matplotlib(data, fig_path)
        backend = "matplotlib"
    else:
        plot_fallback(data, fig_path)
        backend = "built-in PNG writer (matplotlib not installed)"

    print("Toy illustration on synthetic data (%d bins, seed %d)" % (N_BINS, SEED))
    print("Sweep, peak width %.1f bins:" % PEAK_SIGMA)
    print("  sep 12:  entropy %.3f nats, E|i-j| %.2f bins" % (sweep_h[i12], sweep_d[i12]))
    print("  sep 160: entropy %.3f nats, E|i-j| %.2f bins" % (sweep_h[i160], sweep_d[i160]))
    print("Equal entropy %.3f nats: one peak (width %.2f) E|i-j| %.2f, two peaks E|i-j| %.2f"
          % (h_bi, sig_u, d_uni, d_bi))
    print("Spearman(entropy, E|i-j|): one peak %.3f, two peaks %.3f" % (rho_uni, rho_bi))
    print("Figure drawn with: %s" % backend)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
