"""Pintu masuk versi software (yang dibuka lewat ikon COMUNICO).

Versi software jalan tanpa jendela hitam, jadi print() tidak terlihat siapa pun.
Karena itu berkas ini:
  - menampilkan layar pembuka selama library dan model dimuat,
  - menyimpan semua keluaran ke log/program_terakhir.txt,
  - menampilkan kotak pesan kalau program gagal dibuka.

Semua pilihan percakapan.py tetap berlaku, misalnya --kamera 1.

    python mulai.py --periksa     uji kelengkapan tanpa kamera, hasilnya di log
"""

from __future__ import annotations

import gc
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
# Saat belum dikemas, berkas ini ada di kemas/ dan programnya di folder induk.
if not (FOLDER / "percakapan.py").exists():
    FOLDER = FOLDER.parent
if str(FOLDER) not in sys.path:
    sys.path.insert(0, str(FOLDER))

LATAR, TEKS, REDUP, BATA, GARIS = "#EFE4CF", "#4A4A2C", "#7A6A52", "#A9542B", "#E1D3BA"


def arahkan_keluaran() -> Path:
    """Alihkan print() dan pesan error ke berkas. Balik lokasi berkasnya."""
    for folder in (FOLDER / "log", Path(tempfile.gettempdir())):
        try:
            folder.mkdir(exist_ok=True)
            berkas = folder / "program_terakhir.txt"
            aliran = open(berkas, "w", encoding="utf-8", buffering=1, errors="replace")
        except OSError:
            continue
        sys.stdout = sys.stderr = aliran
        return berkas
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    return Path(os.devnull)


def muat_berat() -> None:
    """Muat semua yang lambat, supaya jendela utama sesudahnya langsung muncul."""
    import joblib

    import gesture_voice as gv
    joblib.load(FOLDER / gv.PATH_MODEL)
    import mediapipe  # noqa: F401
    import percakapan  # noqa: F401


def layar_pembuka() -> str | None:
    """Tampilkan layar pembuka sambil memuat. Balik teks galat, atau None."""
    import tkinter as tk
    from tkinter import ttk

    galat: list[str] = []

    def kerja():
        try:
            muat_berat()
        except BaseException:  # noqa: BLE001 - ditampilkan ke pengguna
            galat.append(traceback.format_exc())

    akar = tk.Tk()
    akar.withdraw()
    akar.title("COMUNICO")
    akar.overrideredirect(True)
    akar.configure(bg=GARIS)
    isi = tk.Frame(akar, bg=LATAR, padx=56, pady=36)
    isi.pack(padx=1, pady=1)
    try:
        logo = tk.PhotoImage(master=akar, file=str(FOLDER / "aset" / "logo_kepala.png"))
        tk.Label(isi, image=logo, bg=LATAR).pack()
    except tk.TclError:
        logo = None
    tk.Label(isi, text="COMUNICO", bg=LATAR, fg=TEKS, font=("Segoe UI", 20, "bold")).pack(pady=(12, 0))
    tk.Label(isi, text="Menyiapkan program, mohon tunggu...", bg=LATAR, fg=REDUP,
             font=("Segoe UI", 10)).pack(pady=(2, 16))
    gaya = ttk.Style(akar)
    gaya.theme_use("clam")
    gaya.configure("C.Horizontal.TProgressbar", background=BATA, troughcolor=GARIS,
                   bordercolor=GARIS, lightcolor=BATA, darkcolor=BATA)
    batang = ttk.Progressbar(isi, mode="indeterminate", length=260,
                             style="C.Horizontal.TProgressbar")
    batang.pack()
    akar.update_idletasks()
    x = (akar.winfo_screenwidth() - akar.winfo_reqwidth()) // 2
    y = (akar.winfo_screenheight() - akar.winfo_reqheight()) // 2
    akar.geometry(f"+{x}+{y}")
    akar.deiconify()
    batang.start(14)

    pemuat = threading.Thread(target=kerja, daemon=True)
    pemuat.start()

    def periksa():
        if pemuat.is_alive():
            akar.after(80, periksa)
        else:
            batang.stop()
            akar.quit()

    akar.after(80, periksa)
    akar.mainloop()
    akar.destroy()
    return galat[0] if galat else None


def pesan_galat(judul: str, teks: str) -> None:
    import tkinter as tk
    from tkinter import messagebox

    akar = tk.Tk()
    akar.withdraw()
    akar.attributes("-topmost", True)
    messagebox.showerror(judul, teks, parent=akar)
    akar.destroy()


def jelaskan(galat: str, berkas: Path) -> str:
    """Ubah pesan teknis jadi langkah yang bisa dikerjakan pengguna."""
    if "kamera" in galat and "tidak bisa dibuka" in galat:
        inti = ("Kamera tidak bisa dibuka.\n\n"
                "1. Tutup aplikasi lain yang memakai kamera (Zoom, Teams, browser).\n"
                "2. Buka Pengaturan Windows > Privasi & keamanan > Kamera, lalu "
                "izinkan aplikasi desktop memakai kamera.\n"
                "3. Buka COMUNICO lagi.")
    elif "Application Control" in galat or "DLL load failed" in galat:
        inti = ("Windows memblokir salah satu komponen program.\n\n"
                "Coba buka COMUNICO sekali lagi. Kalau terus berulang, penyebabnya "
                "biasanya Smart App Control di Windows Security > App & browser control.")
    else:
        baris = [b for b in galat.strip().splitlines() if b.strip()]
        inti = "Program tidak bisa dibuka.\n\n" + (baris[-1] if baris else "Sebab tidak diketahui.")
    return f"{inti}\n\nRincian: {berkas}"


def periksa_kelengkapan() -> int:
    """Jalankan tiap bagian sekali tanpa kamera dan tanpa jendela."""
    import cv2
    import joblib
    import mediapipe as mp
    import numpy as np

    import gesture_voice as gv
    import percakapan  # noqa: F401
    from fitur import ambil_fitur, sesuaikan_untuk  # noqa: F401
    from siapkan_model_suara import sudah_ada
    from suara_ke_teks import PengenalSuara

    model = joblib.load(FOLDER / gv.PATH_MODEL)
    model.predict(np.zeros((1, model.n_features_in_)))
    print(f"model huruf     : baik ({len(model.classes_)} huruf)")

    # imdecode, bukan imread: imread gagal kalau lokasinya memuat huruf beraksen.
    foto = cv2.imdecode(np.fromfile(FOLDER / "contoh" / "letter_A.jpg", np.uint8), 1)
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2) as tangan:
        hasil = tangan.process(cv2.cvtColor(foto, cv2.COLOR_BGR2RGB))
    if not hasil.multi_hand_landmarks:
        raise RuntimeError("deteksi tangan tidak menemukan tangan di foto contoh")
    print("deteksi tangan  : baik")

    if not sudah_ada("id-base"):
        raise RuntimeError("model suara id-base tidak ikut dalam kemasan")
    PengenalSuara().kenali(np.zeros(16000, np.float32))
    print("suara ke teks   : baik")

    import sounddevice as sd
    from gtts import gTTS  # noqa: F401
    masukan = [p["name"] for p in sd.query_devices() if p["max_input_channels"] > 0]
    print(f"mikrofon        : {len(masukan)} ditemukan")

    import tkinter as tk
    akar = tk.Tk()
    akar.withdraw()
    tk.PhotoImage(master=akar, file=str(FOLDER / "aset" / "ikon.png"))
    akar.destroy()
    print("tampilan        : baik")
    print("SEMUA BAIK")
    return 0


def utama() -> int:
    berkas = arahkan_keluaran()
    if "--periksa" in sys.argv:
        try:
            return periksa_kelengkapan()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return 1

    if not str(FOLDER).isascii():
        # MediaPipe gagal membuka modelnya sendiri dari lokasi seperti ini.
        pesan_galat("COMUNICO", "COMUNICO tidak bisa dijalankan dari folder ini karena "
                                "lokasinya memuat huruf beraksen atau non-Latin:\n\n"
                                f"{FOLDER.parent}\n\nPindahkan folder COMUNICO ke C:/COMUNICO, "
                                'atau pasang lewat "Pasang COMUNICO.bat".')
        return 1

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "IOH-AIRAN.COMUNICO.Percakapan")
        except Exception:  # noqa: BLE001 - hanya ikon di taskbar
            pass

    galat = layar_pembuka()
    # Sisa objek Tk layar pembuka harus dibuang di thread ini. Kalau dibuang
    # belakangan oleh thread kamera, Tcl menghentikan seluruh program.
    gc.collect()

    if galat is None:
        try:
            import percakapan
            if percakapan.utama() == 0:
                return 0
            sys.stdout.flush()
            galat = berkas.read_text(encoding="utf-8", errors="replace")
        except SystemExit as e:             # argparse: pilihan salah, atau -h
            if not e.code:
                return 0
            galat = berkas.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            galat = traceback.format_exc()

    if "Traceback" in galat:
        print(galat)
    pesan_galat("COMUNICO", jelaskan(galat, berkas))
    return 1


if __name__ == "__main__":
    sys.exit(utama())
