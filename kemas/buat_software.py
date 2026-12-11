"""Mengemas percakapan.py jadi software yang bisa dibagikan ke laptop lain.

    .\\.venv\\Scripts\\python.exe kemas\\buat_software.py

Hasilnya dist/COMUNICO-Windows.zip. Penerima tidak perlu memasang Python.

KENAPA BUKAN PYINSTALLER
------------------------
PyInstaller menghasilkan .exe baru tanpa tanda tangan digital, yang ditolak
Smart App Control di Windows 11 dan sering dicurigai antivirus. Di sini yang
dijalankan adalah pythonw.exe asli, bertanda tangan Python Software Foundation.

YANG SENGAJA TIDAK IKUT
-----------------------
log/ (riwayat percakapan) dan data/ (rekaman tangan) adalah data pribadi.
Berkas program disebut satu per satu di bawah, jadi berkas baru tidak ikut
terbawa tanpa sengaja.
"""

from __future__ import annotations

import compileall
import py_compile
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

KEMAS = Path(__file__).resolve().parent
FOLDER = KEMAS.parent
DIST = FOLDER / "dist"
HASIL = DIST / "COMUNICO"
ZIP = DIST / "COMUNICO-Windows.zip"

PROGRAM = [
    "percakapan.py", "gesture_voice.py", "tampilan.py", "fitur.py", "kamus.py",
    "cabang.py", "catatan.py", "pengukur.py", "esp32.py", "suara_ke_teks.py",
    "siapkan_model_suara.py", "kamus_kata.txt", "ambang_huruf.json",
    "ambang_rf_bisindo_v7.json", "rf_bisindo_v7.pkl", "LICENSE",
    "aset/ikon.ico", "aset/ikon.png", "aset/logo_kepala.png", "contoh/letter_A.jpg",
]
# Hasil kalibrasi, hanya ada kalau optimasi_deteksi.py pernah dijalankan.
PROGRAM_KALAU_ADA = ["deteksi.json", "ambang_kalibrasi_rf_bisindo_v7.json"]

# Terpasang di .venv tapi tidak pernah dimuat percakapan.py. jaxlib saja 216 MB.
PAKET_DIBUANG = ["jax", "jaxlib", "opt_einsum", "ml_dtypes", "onnxruntime", "flatbuffers",
                 "pandas", "pytz", "tzdata", "pip", "uv"]

PUSTAKA_DIBUANG = ["site-packages", "test", "idlelib", "ensurepip", "lib2to3",
                   "turtledemo", "__pycache__"]

# mediapipe dan ctranslate2 butuh runtime Visual C++, yang belum tentu ada di
# laptop baru. Semuanya diambil dari satu sumber supaya versinya seragam.
RUNTIME_VC = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
              "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll",
              "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]


def salin_python() -> None:
    asal, tujuan = Path(sys.base_prefix), HASIL / "python"
    tujuan.mkdir(parents=True)
    for nama in ("python.exe", "pythonw.exe", "python3.dll", "python312.dll", "LICENSE.txt"):
        shutil.copy2(asal / nama, tujuan)
    shutil.copytree(asal / "DLLs", tujuan / "DLLs",
                    ignore=shutil.ignore_patterns("_test*", "__pycache__"))
    shutil.copytree(asal / "tcl", tujuan / "tcl",
                    ignore=shutil.ignore_patterns("*.lib", "demos", "tix*"))
    shutil.copytree(asal / "Lib", tujuan / "Lib",
                    ignore=shutil.ignore_patterns(*PUSTAKA_DIBUANG))
    for nama in RUNTIME_VC:
        shutil.copy2(Path(r"C:\Windows\System32") / nama, tujuan)
    # Berkas ini membuat Python hanya melihat isi kemasan, tidak tercampur
    # dengan Python atau PYTHONPATH lain di laptop penerima.
    (tujuan / "python312._pth").write_text(
        "Lib\nDLLs\nLib\\site-packages\n..\\app\n", encoding="ascii")


def salin_paket() -> None:
    asal = Path(sys.prefix) / "Lib" / "site-packages"

    def abaikan(folder: str, isi: list[str]) -> set[str]:
        buang = {n for n in isi if n == "__pycache__" or n.endswith((".lib", ".pyi"))}
        if Path(folder) == asal:
            for n in isi:
                paket = n.split("-")[0].lower() if n.endswith(".dist-info") else n.lower()
                if paket in PAKET_DIBUANG or paket.removesuffix(".libs") in PAKET_DIBUANG:
                    buang.add(n)
        elif Path(folder).name in ("sklearn", "scipy", "numpy", "matplotlib", "joblib"):
            buang.add("tests") if "tests" in isi else None
        return buang

    shutil.copytree(asal, HASIL / "python" / "Lib" / "site-packages", ignore=abaikan)


def salin_program() -> None:
    app = HASIL / "app"
    for nama in PROGRAM + [n for n in PROGRAM_KALAU_ADA if (FOLDER / n).exists()]:
        (app / nama).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FOLDER / nama, app / nama)
    shutil.copy2(KEMAS / "mulai.py", app)
    shutil.copytree(FOLDER / "model_suara" / "id-base", app / "model_suara" / "id-base")
    for nama in ("Pasang COMUNICO.bat", "Jalankan COMUNICO.bat", "BACA DULU.txt"):
        teks = (KEMAS / nama).read_text(encoding="utf-8")
        (HASIL / nama).write_text(teks, encoding="utf-8", newline="\r\n")


def bungkus() -> None:
    sementara = ZIP.with_suffix(".sedang-dibuat")
    with zipfile.ZipFile(sementara, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for berkas in sorted(HASIL.rglob("*")):
            if berkas.is_file():
                z.write(berkas, berkas.relative_to(DIST))
    sementara.replace(ZIP)


def utama() -> int:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        print("GAGAL: jalankan dengan Python 3.12 dari .venv di Windows.")
        return 1
    if not (FOLDER / "model_suara" / "id-base" / "model.bin").exists():
        print("GAGAL: model suara belum ada. Jalankan dulu: python siapkan_model_suara.py")
        return 1

    if HASIL.exists():
        shutil.rmtree(HASIL)
    print("1/4 menyalin Python dan library ...", flush=True)
    salin_python()
    salin_paket()
    print("2/4 menyalin program dan model ...", flush=True)
    salin_program()
    print("3/4 mengompilasi dan menguji ...", flush=True)
    # unchecked-hash: ZIP membulatkan jam berkas, yang membuat .pyc biasa dianggap basi.
    compileall.compile_dir(HASIL, quiet=2, workers=0,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    uji = subprocess.run([HASIL / "python" / "python.exe", HASIL / "app" / "mulai.py",
                          "--periksa"])
    laporan = HASIL / "app" / "log" / "program_terakhir.txt"
    print(laporan.read_text(encoding="utf-8"))
    if uji.returncode != 0:
        print("GAGAL: kemasan tidak lolos uji, ZIP tidak dibuat.")
        return 1
    shutil.rmtree(laporan.parent)           # jangan ikut terbawa ke penerima

    print("4/4 membuat ZIP (beberapa menit) ...", flush=True)
    bungkus()
    print(f"Selesai: {ZIP} ({ZIP.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(utama())
