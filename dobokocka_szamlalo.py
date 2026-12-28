import csv
from pathlib import Path
from collections import Counter
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np



# DOBÓKOCKA-FELISMERŐ ALGORITMUS
# --- Beállítások (a kísérletekkel a tesztképeken hangolva) ---
WORK_SIDE = 1400        # a kép hosszabbik oldala feldolgozáskor (px)
NORM = 160              # a kockák erre az oldalhosszra normálva kerülnek a pöttykeresésbe (px)
BG_AB_DIFF = 15         # ekkora színeltérés (Lab a,b) a háttértől: színes kocka
BG_DARKER = 60          # ekkora sötétedés a háttérhez képest: fekete/sötét kocka (az árnyék ennél világosabb)
BG_BRIGHTER = 80        # ennyivel világosabb a háttérnél: világos kocka sötét alapon
PIP_REL = 0.52          # a pötty-kontraszt küszöbe a kocka legerősebb kontrasztjához képest
PIP_SIZE = (0.010, 0.075)   # pötty területe a kocka-oldal négyzetéhez képest
PIP_ASPECT = (0.7, 1.43)    # a pötty befoglaló téglalapjának oldalaránya (a kerek pöttyöt keressük)
PIP_SAME_SIZE = (0.6, 1.7)  # egy kocka pöttyei hasonló méretűek
PIP_SE = (33, 51)         # a top-hat / black-hat szerkezeti elemének átmérői (px, NORM-os mintán)
PIP_SYM_TOL = 0.6         # a szimmetria-ellenőrzés tűrése (pöttyátmérő többszöröse)
PIP_SYM_EVIDENCE = 0.3    # a hiányzó pöttyhöz legalább ennyi (a küszöb törtrésze) képi nyom kell
PIP_SYM_EDGE = 9          # a hiányzó pötty ne essen a kocka szélének ennyi pixeles sávjába
DICE_SIZE_RANGE = (0.5, 1.9)  # a kocka oldala a kép kockáinak mediánjához képest
PIP_GROUP_LINK = 2.6      # >6 pötty esetén: ennyi pöttyátmérőn belüli pöttyök tartoznak egy kockához
PIP_NMS = 1.1             # két pötty középpontja legalább ennyi (nagyobb) pöttyátmérőre legyen




def foreground_mask(lab):
    H, W = lab.shape[:2]
    small = cv2.resize(lab, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 41), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    l = lab.astype(np.float32)
    d_l = l[:, :, 0] - bg[:, :, 0]
    d_ab = np.hypot(l[:, :, 1] - bg[:, :, 1], l[:, :, 2] - bg[:, :, 2])
    fg = ((d_ab > BG_AB_DIFF) | (d_l < -BG_DARKER) | (d_l > BG_BRIGHTER)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return fg


def find_bodies(fg):
    H, W = fg.shape
    img_area = float(H * W)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros_like(fg)
    extra = np.zeros_like(fg)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a > img_area * 0.03 and max(w, h) > 0.25 * W:
            # nagy összefüggő folt (doboz fala): csak a kockányi vastag részek maradnak meg
            comp = (labels == i).astype(np.uint8) * 255
            k = int(W * 0.045) | 1
            op = cv2.morphologyEx(comp, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            extra |= op
        else:
            keep[labels == i] = 255
    keep |= extra
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bodies = []
    for c in cs:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if a < img_area * 0.0004 or a > img_area * 0.12 or min(w, h) < 12:
            continue
        if not 0.3 < w / float(h) < 3.3:
            continue
        bodies.append((c, a, (x, y, w, h)))
    return bodies


def blobs(mask, amin, amax):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        a = cv2.contourArea(c)
        if not amin < a < amax:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not PIP_ASPECT[0] < w / float(h) < PIP_ASPECT[1] or a / float(w * h) < 0.6:
            continue
        per = cv2.arcLength(c, True)
        if per == 0 or 4 * np.pi * a / (per * per) < 0.55:
            continue
        out.append((x + w / 2.0, y + h / 2.0, a))
    return out


def pips_in_patch(patch_bgr, patch_mask, use_ab=False):
    """Pöttyök keresése egy egységes méretre normált kocka-képrészleten."""
    lab = cv2.cvtColor(cv2.GaussianBlur(patch_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB)
    inner = cv2.erode(patch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    if np.count_nonzero(inner) < 400:
        return []
    body = inner
    L = np.ascontiguousarray(lab[:, :, 0])
    C = np.hypot(lab[:, :, 1].astype(np.float32) - 128, lab[:, :, 2].astype(np.float32) - 128)
    C = np.ascontiguousarray(np.clip(C, 0, 255).astype(np.uint8))
    A_ = np.ascontiguousarray(lab[:, :, 1])
    B_ = np.ascontiguousarray(lab[:, :, 2])
    amin, amax = PIP_SIZE[0] * NORM * NORM, PIP_SIZE[1] * NORM * NORM
    found = []
    feats = []
    # két méretű szerkezeti elem: a kis pöttyök és a nagyobb, gyűrűs / fényes pöttyök is előjönnek
    for k in PIP_SE:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        chans = [(L, 10), (C, 8)]
        if use_ab:  # tartalék: színes (pl. piros alapon sárga) pöttyök a-b csatornán
            chans += [(A_, 8), (B_, 8)]
        for chan, floor in chans:
            for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
                f = cv2.morphologyEx(chan, op, se)
                vals = f[inner > 0]
                if vals.size == 0:
                    continue
                thr = max(floor, PIP_REL * np.percentile(vals, 99.5))
                feats.append((f, thr))
                m = ((f > thr) & (body > 0)).astype(np.uint8) * 255
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                found += [b for b in blobs(m, amin, amax) if inner[int(b[1]), int(b[0])] > 0]
    # a nagyobb pötty "kiszorítja" a szomszédságában lévő kisebb foltokat (csillanás, oldallap széle)
    uniq = []
    for p in sorted(found, key=lambda q: -q[2]):
        d = 2 * np.sqrt(p[2] / np.pi)
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > PIP_NMS * max(d, 2 * np.sqrt(q[2] / np.pi)) for q in uniq):
            uniq.append(p)
    if len(uniq) >= 2:
        med = np.median([p[2] for p in uniq])
        uniq = [p for p in uniq if PIP_SAME_SIZE[0] * med <= p[2] <= PIP_SAME_SIZE[1] * med]
    if 2 <= len(uniq) <= 5:
        uniq = rescue_pip(uniq, feats, patch_mask)
    return uniq


def is_symmetric(pts, c, tol):
    for p in pts:
        q = (2 * c[0] - p[0], 2 * c[1] - p[1])
        if min(np.hypot(q[0] - r[0], q[1] - r[1]) for r in pts) > tol:
            return False
    return True


def rescue_pip(uniq, feats, patch_mask):
    """Minden szabványos pöttymintázat középpontosan szimmetrikus. Ha a talált pöttyökhöz pontosan egy
    pötty hozzáadásával szimmetrikus minta lesz, és ott a képen gyenge pötty-nyom is van, a pötty hozzáadódik."""
    pts = [(p[0], p[1]) for p in uniq]
    d = float(np.median([2 * np.sqrt(p[2] / np.pi) for p in uniq]))
    tol = PIP_SYM_TOL * d
    cm = np.array(pts).mean(axis=0)
    if is_symmetric(pts, cm, tol):
        return uniq
    edge = cv2.erode(patch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PIP_SYM_EDGE, PIP_SYM_EDGE)))
    cands = []
    n = len(pts)
    centres = [((pts[i][0] + pts[j][0]) / 2.0, (pts[i][1] + pts[j][1]) / 2.0) for i in range(n) for j in range(i + 1, n)] + list(pts)
    for c in centres:
        for p in pts:
            m = (2 * c[0] - p[0], 2 * c[1] - p[1])
            if min(np.hypot(m[0] - r[0], m[1] - r[1]) for r in pts) < 1.3 * d:
                continue
            if not (0 <= int(m[0]) < edge.shape[1] and 0 <= int(m[1]) < edge.shape[0]) or edge[int(m[1]), int(m[0])] == 0:
                continue
            if not is_symmetric(pts + [m], c, tol):
                continue
            # képi bizonyíték: a hiányzó helyen legyen gyenge pötty-nyom
            r = max(2, int(d / 3))
            y0, y1, x0, x1 = max(0, int(m[1]) - r), int(m[1]) + r + 1, max(0, int(m[0]) - r), int(m[0]) + r + 1
            ev = max((float(f[y0:y1, x0:x1].max()) / thr for f, thr in feats), default=0)
            if ev >= PIP_SYM_EVIDENCE:
                cands.append((ev, m))
    if not cands:
        if len(pts) >= 3:
            ok = []
            for i in range(len(pts)):
                rest = pts[:i] + pts[i + 1:]
                if is_symmetric(rest, np.array(rest).mean(axis=0), tol):
                    ok.append(i)
            if len(ok) == 1:
                return [p for k, p in enumerate(uniq) if k != ok[0]]
        return uniq
    ev, m = max(cands)
    return uniq + [(m[0], m[1], float(np.median([p[2] for p in uniq])))]


def split_body(mask, ref_area, k_guess):
    """Összeérő kockák szétválasztása: erózióval kapott magok + vízgyűjtő, ennek hiányában k-means."""
    h, w = mask.shape
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    r = max(2, int(0.2 * np.sqrt(ref_area)))
    core = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    good = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.01 * ref_area]
    if len(good) >= 2:
        markers = np.zeros((h, w), np.int32)
        for j, i in enumerate(good, start=1):
            markers[lab == i] = j
        markers[mask == 0] = len(good) + 1
        dtn = (255 - np.clip(dt / max(dt.max(), 1) * 255, 0, 255)).astype(np.uint8)
        cv2.watershed(cv2.cvtColor(dtn, cv2.COLOR_GRAY2BGR), markers)
        return [((markers == j) & (mask > 0)).astype(np.uint8) * 255 for j in range(1, len(good) + 1)]
    if k_guess >= 2:
        ys, xs = np.nonzero(mask)
        data = np.float32(np.c_[xs, ys])
        _, lbl, _ = cv2.kmeans(data[::5], k_guess, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
        cen = np.array([data[::5][lbl.ravel() == j].mean(0) for j in range(k_guess)])
        idx = np.argmin(((data[:, None, :] - cen[None]) ** 2).sum(2), axis=1)
        out = []
        for j in range(k_guess):
            mm = np.zeros((h, w), np.uint8)
            mm[ys[idx == j], xs[idx == j]] = 255
            out.append(mm)
        return out
    return [mask]


def count_in_mask(img, mask, ox, oy):
    """Egyetlen kocka (maszkja) pöttyeinek száma."""
    H, W = img.shape[:2]
    ys, xs = np.nonzero(mask)
    if xs.size < 50:
        return None
    x, y, w, h = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    side = np.sqrt(float(xs.size))
    f = NORM / side
    m = int(0.12 * side)
    x0, y0, x1, y1 = max(0, ox + x - m), max(0, oy + y - m), min(W, ox + x + w + m), min(H, oy + y + h + m)
    patch = cv2.resize(img[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    full = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sub = mask[max(0, y0 - oy):y1 - oy, max(0, x0 - ox):x1 - ox]
    full[:sub.shape[0], :sub.shape[1]] = sub
    pm = cv2.resize(full, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_NEAREST)
    pips = pips_in_patch(patch, pm)
    if not pips:
        pips = pips_in_patch(patch, pm, True)
    if not pips:
        return []
    if len(pips) <= 6:
        return [(ox + x, oy + y, w, h, len(pips))]
    # több mint 6 pötty: két (vagy több) összeérő kocka került egy részbe -> pöttyök szerinti csoportosítás
    d = float(np.median([2 * np.sqrt(q[2] / np.pi) for q in pips]))
    n = len(pips)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(pips[i][0] - pips[j][0], pips[i][1] - pips[j][1]) <= PIP_GROUP_LINK * d:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(pips[i])
    out = []
    for g in groups.values():
        if 1 <= len(g) <= 6:
            gx = [q[0] for q in g]
            gy = [q[1] for q in g]
            out.append((int(x0 + (min(gx) - 1.5 * d) / f), int(y0 + (min(gy) - 1.5 * d) / f),
                        int((max(gx) - min(gx) + 3 * d) / f), int((max(gy) - min(gy) + 3 * d) / f), len(g)))
    return out


def find_dice_and_pips(image):
    """Visszaadja a talált kockákat: (x, y, szélesség, magasság, pöttyök száma) az eredeti kép koordinátáiban."""
    scale = min(1.0, WORK_SIDE / float(max(image.shape[:2])))
    img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    H, W = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    bodies = find_bodies(foreground_mask(lab))
    dice = []
    body_mask = np.zeros((H, W), np.uint8)
    for b in bodies:
        cv2.drawContours(body_mask, [b[0]], -1, 255, -1)

    def shape_info(c, a):
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        return aspect, a / max(1.0, cv2.contourArea(cv2.convexHull(c)))
    infos = [shape_info(b[0], b[1]) for b in bodies]
    singles = [b[1] for b, (asp, sol) in zip(bodies, infos) if asp < 1.35 and sol > 0.9]
    ref_area = float(np.median(singles)) if singles else float(np.median([b[1] for b in bodies] or [1.0]))
    for (c, a, (x, y, w, h)), (asp, sol) in zip(bodies, infos):
        m0 = int(0.05 * max(w, h)) + 2
        ox, oy = max(0, x - m0), max(0, y - m0)
        mask = np.zeros((min(H, y + h + m0) - oy, min(W, x + w + m0) - ox), np.uint8)
        cv2.drawContours(mask, [c - [ox, oy]], -1, 255, -1)
        merged = asp > 1.5 or sol < 0.86 or a > 2.8 * ref_area
        parts = split_body(mask, ref_area, max(2, int(round(a / ref_area)))) if merged else [mask]
        for part in parts:
            for r in count_in_mask(img, part, ox, oy):
                if 1 <= r[4] <= 6:
                    dice.append(r)
    if len(dice) >= 3:
        # a képen a kockák hasonló méretűek: a feltűnően kicsi / nagy foltok nem kockák (keret, csillanás, összeolvadt testek)
        side = np.median([max(d[2], d[3]) for d in dice])
        dice = [d for d in dice if DICE_SIZE_RANGE[0] * side <= max(d[2], d[3]) <= DICE_SIZE_RANGE[1] * side]
    dice += white_dice(lab, body_mask, W, H)
    inv = 1.0 / scale
    dice = [(int(x * inv), int(y * inv), int(w * inv), int(h * inv), n) for x, y, w, h, n in dice]
    dice.sort(key=lambda d: (d[1], d[0]))
    return dice


def white_dice(lab, body_mask, W, H):
    """Fehér / krémszínű kockák: a háttértől alig különböznek, ezért a sötét pöttyeikből ismerjük fel őket."""
    L = np.ascontiguousarray(lab[:, :, 0])
    k = max(9, int(W * 0.0175)) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, se)
    m = (bh > 55).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    near_body = cv2.dilate(body_mask, np.ones((9, 9), np.uint8))
    amin, amax = (W * 0.0055) ** 2 * 0.785, (W * 0.022) ** 2 * 0.785
    pips = []
    for (cx, cy, a) in blobs(m, amin, amax):
        if near_body[int(cy), int(cx)]:
            continue
        d = 2 * np.sqrt(a / np.pi)
        r0, r1 = int(2.0 * d), int(3.2 * d)
        y0, y1, x0, x1 = max(0, int(cy) - r1), min(H, int(cy) + r1), max(0, int(cx) - r1), min(W, int(cx) + r1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - cx, yy - cy)
        ring = L[y0:y1, x0:x1][(rr > r0) & (rr < r1)]
        if ring.size == 0:
            continue
        pips.append((cx, cy, a, d, float(np.percentile(ring, 70))))
    pips = [p for p in pips if p[4] > 150]
    dice = []
    # csoportosítás távolság szerint
    n = len(pips)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            dd = np.hypot(pips[i][0] - pips[j][0], pips[i][1] - pips[j][1])
            if dd <= 3.6 * max(pips[i][3], pips[j][3]):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(pips[i])
    for g in groups.values():
        if 1 <= len(g) <= 6:
            xs = [q[0] for q in g]; ys = [q[1] for q in g]; d = np.mean([q[3] for q in g])
            dice.append((int(min(xs) - 1.5 * d), int(min(ys) - 1.5 * d), int(max(xs) - min(xs) + 3 * d), int(max(ys) - min(ys) + 3 * d), len(g)))
    return dice



# SEGÉDFÜGGVÉNYEK
def read_image(path):
    """Ékezetes Windows-útvonalat is kezelő képbeolvasás."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def parse_values(value):
    """Például: '1;2;5;3' -> [1, 2, 5, 3]. Üres mező esetén None."""
    if value is None or str(value).strip() == "":
        return None
    try:
        values = [int(part.strip()) for part in str(value).replace(",", ";").split(";") if part.strip()]
        if any(number < 1 or number > 6 for number in values):
            return None
        return values
    except ValueError:
        return None


def load_previous_truth(csv_path):
    """A korábban Excelben megadott valós értékeket megőrzi újrafuttatáskor."""
    previous = {}
    if not csv_path.exists():
        return previous
    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file, delimiter=";"):
                previous[row.get("fajlnev", "")] = {
                    "valos_kockak_szama": row.get("valos_kockak_szama", ""),
                    "valos_pottyertekek": row.get("valos_pottyertekek", ""),
                }
    except (OSError, csv.Error):
        pass
    return previous


# KIS MÉRETŰ GRAFIKUS FELÜLET – MAPPAVÁLASZTÁS ÉS ÁLLAPOTJELZÉS
class DiceStatisticsApp:
    def __init__(self, root):
        self.root = root
        root.title("Dobókockák felismerésének tesztelése")
        root.geometry("470x190")
        root.resizable(False, False)

        tk.Label(
            root, text="Dobókocka-felismerés tesztelése",
            font=("Arial", 14, "bold")
        ).pack(pady=(18, 8))

        tk.Button(
            root, text="Mappa feldolgozása és CSV készítése",
            command=self.process_folder, width=39, height=2
        ).pack(pady=8)

        self.status = tk.Label(
            root, text="Válassz egy képeket tartalmazó mappát.",
            font=("Arial", 9), wraplength=430
        )
        self.status.pack(pady=8)

    def process_folder(self):
        folder = filedialog.askdirectory(title="Tesztképeket tartalmazó mappa kiválasztása")
        if not folder:
            return

        folder_path = Path(folder)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_paths = sorted(
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        if not image_paths:
            messagebox.showwarning("Nincs kép", "A kiválasztott mappában nem található támogatott képfájl.")
            return

        csv_path = folder_path / "statisztika.csv"
        previous_truth = load_previous_truth(csv_path)
        rows = []
        unreadable = 0

        for index, image_path in enumerate(image_paths, start=1):
            self.status.config(text=f"Feldolgozás: {index}/{len(image_paths)} – {image_path.name}")
            self.root.update_idletasks()

            image = read_image(image_path)
            old = previous_truth.get(image_path.name, {})
            if image is None:
                unreadable += 1
                rows.append({
                    "fajlnev": image_path.name,
                    "beolvasas": "Nem olvasható",
                    "felismert_kockak_szama": "",
                    "felismert_pottyertekek": "",
                    "valos_kockak_szama": old.get("valos_kockak_szama", ""),
                    "valos_pottyertekek": old.get("valos_pottyertekek", ""),
                    "kockaszam_helyes": "Nem értékelhető",
                    "helyesen_felismert_pottyertekek_db": "",
                    "pottyfelismeres_helyes": "Nem értékelhető",
                    "teljes_eredmeny": "Nem értékelhető",
                })
                continue

            dice = find_dice_and_pips(image)
            detected_values = [int(d[4]) for d in dice]
            rows.append({
                "fajlnev": image_path.name,
                "beolvasas": "Sikeres",
                "felismert_kockak_szama": len(dice),
                "felismert_pottyertekek": ";".join(map(str, detected_values)),
                "valos_kockak_szama": old.get("valos_kockak_szama", ""),
                "valos_pottyertekek": old.get("valos_pottyertekek", ""),
                "kockaszam_helyes": "",
                "helyesen_felismert_pottyertekek_db": "",
                "pottyfelismeres_helyes": "",
                "teljes_eredmeny": "",
            })

        # Kiértékelés a CSV-ben korábban vagy utólag megadott referenciaadatok alapján.
        for row in rows:
            if row["beolvasas"] != "Sikeres":
                continue

            actual_count = row["valos_kockak_szama"].strip()
            if actual_count:
                try:
                    row["kockaszam_helyes"] = (
                        "Igen" if int(actual_count) == int(row["felismert_kockak_szama"]) else "Nem"
                    )
                except ValueError:
                    row["kockaszam_helyes"] = "Hibás referenciaadat"

            expected_values = parse_values(row["valos_pottyertekek"])
            if row["valos_pottyertekek"].strip():
                if expected_values is None:
                    row["pottyfelismeres_helyes"] = "Hibás referenciaadat"
                else:
                    predicted = parse_values(row["felismert_pottyertekek"]) or []
                    matched = sum((Counter(expected_values) & Counter(predicted)).values())
                    row["helyesen_felismert_pottyertekek_db"] = matched
                    row["pottyfelismeres_helyes"] = (
                        "Igen" if Counter(expected_values) == Counter(predicted) else "Nem"
                    )

            if row["kockaszam_helyes"] in ("Igen", "Nem") and row["pottyfelismeres_helyes"] in ("Igen", "Nem"):
                row["teljes_eredmeny"] = (
                    "Helyes" if row["kockaszam_helyes"] == "Igen" and row["pottyfelismeres_helyes"] == "Igen" else "Hibás"
                )
            else:
                row["teljes_eredmeny"] = "Nincs teljes referencia"

        fieldnames = [
            "fajlnev", "beolvasas", "felismert_kockak_szama", "felismert_pottyertekek",
            "valos_kockak_szama", "valos_pottyertekek", "kockaszam_helyes",
            "helyesen_felismert_pottyertekek_db", "pottyfelismeres_helyes", "teljes_eredmeny"
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)

        successful = sum(row["beolvasas"] == "Sikeres" for row in rows)
        reviewed = [row for row in rows if row["teljes_eredmeny"] in ("Helyes", "Hibás")]
        correct = sum(row["teljes_eredmeny"] == "Helyes" for row in reviewed)
        incorrect = len(reviewed) - correct
        count_checked = [r for r in rows if r["kockaszam_helyes"] in ("Igen", "Nem")]
        pip_checked = [r for r in rows if r["pottyfelismeres_helyes"] in ("Igen", "Nem")]

        summary = (
            f"Feldolgozott képek: {len(rows)}\n"
            f"Sikeresen beolvasott: {successful} | Nem olvasható: {unreadable}\n"
            f"Felismert kockák összesen: {sum(int(r['felismert_kockak_szama'] or 0) for r in rows)}\n\n"
            f"Kiértékelhető teljes eredmények: {len(reviewed)}\n"
            f"Helyes: {correct} | Hibás: {incorrect}\n"
            f"Kockaszám ellenőrzése: {len(count_checked)} kép\n"
            f"Pöttyérték ellenőrzése: {len(pip_checked)} kép\n\n"
            f"CSV: {csv_path}"
        )
        self.status.config(text=f"Kész: {len(rows)} kép feldolgozva. A statisztika.csv a kiválasztott mappába került.")
        messagebox.showinfo("Feldolgozás befejezve", summary)


if __name__ == "__main__":
    root = tk.Tk()
    app = DiceStatisticsApp(root)
    root.mainloop()