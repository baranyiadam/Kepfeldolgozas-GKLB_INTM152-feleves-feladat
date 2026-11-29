import csv
from pathlib import Path
from collections import Counter
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# DOBÓKOCKA-FELISMERŐ ALGORITMUS
# A felismerési algoritmus a korábbi változatból származik.
# -----------------------------------------------------------------------------
def find_dice_and_pips(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    colored_mask = cv2.inRange(saturation, 45, 255)
    bright_mask = cv2.inRange(blurred, 175, 255)
    low_sat_mask = cv2.inRange(saturation, 0, 75)
    white_mask = cv2.bitwise_and(bright_mask, low_sat_mask)
    mask = cv2.bitwise_or(colored_mask, white_mask)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dice = []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.0015 or area > image_area * 0.18:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 15 or h == 0:
            continue
        ratio = w / float(h)
        if not 0.60 <= ratio <= 1.55:
            continue

        inset_x, inset_y = max(2, int(w * 0.14)), max(2, int(h * 0.14))
        x1, y1, x2, y2 = x + inset_x, y + inset_y, x + w - inset_x, y + h - inset_y
        if x2 <= x1 or y2 <= y1:
            continue
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        roi_blur = cv2.GaussianBlur(roi, (3, 3), 0)
        dark = cv2.adaptiveThreshold(
            roi_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 7
        )
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pip_contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pips = 0
        roi_area = roi.shape[0] * roi.shape[1]
        for pip in pip_contours:
            pip_area = cv2.contourArea(pip)
            px, py, pw, ph = cv2.boundingRect(pip)
            if not (roi_area * 0.0015 < pip_area < roi_area * 0.10):
                continue
            if min(pw, ph) == 0 or not 0.45 <= pw / float(ph) <= 2.2:
                continue
            if px <= 1 or py <= 1 or px + pw >= roi.shape[1] - 1 or py + ph >= roi.shape[0] - 1:
                continue
            pips += 1

        if 1 <= pips <= 6:
            dice.append((x, y, w, h, pips))

    dice.sort(key=lambda d: (d[1], d[0]))
    return dice


# -----------------------------------------------------------------------------
# SEGÉDFÜGGVÉNYEK
# -----------------------------------------------------------------------------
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


def create_charts(rows, output_dir):
    """Grafikonok készítése a kézzel megadott referenciaértékek alapján."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    checked_count = [r for r in rows if r["kockaszam_helyes"] in ("Igen", "Nem")]
    checked_pips = [r for r in rows if r["pottyfelismeres_helyes"] in ("Igen", "Nem")]
    checked_overall = [r for r in rows if r["teljes_eredmeny"] in ("Helyes", "Hibás")]

    # 1. Képenkénti felismert kockaszám
    names = [r["fajlnev"] for r in rows if r["beolvasas"] == "Sikeres"]
    detected = [int(r["felismert_kockak_szama"]) for r in rows if r["beolvasas"] == "Sikeres"]
    if names:
        width = max(9, min(18, len(names) * 0.45))
        plt.figure(figsize=(width, 5))
        plt.bar(names, detected)
        plt.title("Felismert dobókockák száma képenként")
        plt.xlabel("Képfájl")
        plt.ylabel("Felismert kockák száma")
        plt.xticks(rotation=70, ha="right", fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / "01_kockak_szama_kepenkent.png", dpi=150)
        plt.close()

    # 2. Helyes / hibás eredmények
    if checked_overall:
        correct = sum(r["teljes_eredmeny"] == "Helyes" for r in checked_overall)
        incorrect = sum(r["teljes_eredmeny"] == "Hibás" for r in checked_overall)
        plt.figure(figsize=(6, 5))
        plt.bar(["Helyes", "Hibás"], [correct, incorrect])
        plt.title("Teljes felismerési eredmények")
        plt.ylabel("Képek száma")
        plt.tight_layout()
        plt.savefig(output_dir / "02_helyes_hibas_eredmenyek.png", dpi=150)
        plt.close()

    # 3. Kockaszám- és pöttyérték-felismerés pontossága
    if checked_count or checked_pips:
        labels, percentages = [], []
        if checked_count:
            labels.append("Kockaszám")
            percentages.append(100 * sum(r["kockaszam_helyes"] == "Igen" for r in checked_count) / len(checked_count))
        if checked_pips:
            labels.append("Pöttyérték")
            percentages.append(100 * sum(r["pottyfelismeres_helyes"] == "Igen" for r in checked_pips) / len(checked_pips))
        plt.figure(figsize=(7, 5))
        plt.bar(labels, percentages)
        plt.ylim(0, 100)
        plt.title("Felismerési pontosság")
        plt.ylabel("Helyes eredmények aránya (%)")
        for i, value in enumerate(percentages):
            plt.text(i, value + 2, f"{value:.1f}%", ha="center")
        plt.tight_layout()
        plt.savefig(output_dir / "03_felismeresi_pontossag.png", dpi=150)
        plt.close()

    return True


# -----------------------------------------------------------------------------
# KIS MÉRETŰ GRAFIKUS FELÜLET – MAPPAVÁLASZTÁS ÉS ÁLLAPOTJELZÉS
# -----------------------------------------------------------------------------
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

        output_dir = folder_path / "teszt_eredmenyek"
        output_dir.mkdir(exist_ok=True)
        csv_path = output_dir / "statisztika.csv"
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

        chart_created = create_charts(rows, output_dir)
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
            f"CSV: {csv_path}\n"
            f"Grafikonok mappája: {output_dir}"
        )
        self.status.config(text=f"Kész: {len(rows)} kép feldolgozva. A CSV és az eredmények a teszt_eredmenyek mappában vannak.")
        if not chart_created:
            summary += "\n\nA grafikonokhoz telepítsd: pip install matplotlib"
        messagebox.showinfo("Feldolgozás befejezve", summary)


if __name__ == "__main__":
    root = tk.Tk()
    app = DiceStatisticsApp(root)
    root.mainloop()
