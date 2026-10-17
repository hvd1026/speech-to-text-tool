import os
import shutil
import subprocess
import sys
from pathlib import Path


def build():
    root_dir = Path(__file__).resolve().parent
    print(f"[*] Building Gipformer STT Single EXE (Sun-Valley theme, Logo, VAD only) from: {root_dir}")

    models_dir = root_dir / "models"
    vad_file = models_dir / "vad" / "silero_vad.onnx"
    logo_ico = root_dir / "logo.ico"
    logo_png = root_dir / "logo.png"

    assert vad_file.exists(), f"silero_vad.onnx missing at {vad_file}!"
    assert logo_ico.exists(), f"logo.ico missing at {logo_ico}!"
    assert logo_png.exists(), f"logo.png missing at {logo_png}!"

    # Clean previous build artifacts
    for d in ["build", "dist"]:
        p = root_dir / d
        if p.exists():
            print(f"[*] Cleaning old {d}/ folder...")
            shutil.rmtree(p, ignore_errors=True)

    spec_file = root_dir / "gipformer_stt.spec"
    if spec_file.exists():
        spec_file.unlink()

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "gipformer_stt",
        "--onefile",
        "--noconsole",
        "--clean",
        "--noconfirm",
        "--icon", str(logo_ico),
        # Package packages and binaries
        "--collect-all", "sherpa_onnx",
        "--collect-all", "sherpa_onnx_core",
        "--collect-all", "soundfile",
        "--collect-all", "av",
        "--collect-all", "sv_ttk",
        "--collect-all", "TKinterModernThemes",
        "--collect-all", "PIL",
        # Bundle Silero VAD and Logo files inside executable
        "--add-data", f"{vad_file};models/vad",
        "--add-data", f"{logo_ico};.",
        "--add-data", f"{logo_png};.",
        "main.py",
    ]

    print("[*] Running PyInstaller command:")
    print(" ".join(cmd[:10]) + " ...")

    result = subprocess.run(cmd, cwd=str(root_dir))
    if result.returncode != 0:
        print("[!] Build failed with exit code:", result.returncode)
        sys.exit(result.returncode)

    exe_path = root_dir / "dist" / "gipformer_stt.exe"
    if not exe_path.exists():
        print("[!] Executable not found at expected path:", exe_path)
        sys.exit(1)

    # Create empty models and output directories in dist/
    (root_dir / "dist" / "models").mkdir(parents=True, exist_ok=True)
    (root_dir / "dist" / "output").mkdir(parents=True, exist_ok=True)

    # Copy logo files to dist/
    shutil.copy2(logo_png, root_dir / "dist" / "logo.png")
    shutil.copy2(logo_ico, root_dir / "dist" / "logo.ico")

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print("\n" + "=" * 60)
    print("   BUILD COMPLETE!")
    print(f"   Single Executable (Sun-Valley): {exe_path}")
    print(f"   Executable Size               : {size_mb:.2f} MB")
    print(f"   Target models directory       : {root_dir / 'dist' / 'models'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    build()
