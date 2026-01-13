#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Nuitka Build Script for Voice Controller

This script builds main.py into a standalone EXE using Nuitka,
then copies all necessary files to the distribution folder.
"""

import subprocess
import shutil
import os
import sys

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(PROJECT_DIR, "main.dist")

# Files and folders to copy after build
FILES_TO_COPY = [
    "config.yaml",
    "yolov8n-pose.pt",
    "speaker_model_dl.keras",
]

FOLDERS_TO_COPY = [
    "my_voice_samples",
    "others_voice_samples",
    "services",
]


def run_nuitka_build():
    """Run Nuitka build command"""
    print("=" * 60)
    print("Starting Nuitka Build...")
    print("=" * 60)

    # Base command
    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--onefile-tempdir-spec=%TEMP%/voice_controller",

        # Windows settings
        "--windows-console-mode=attach",
        "--windows-icon-from-ico=app_icon.ico",

        # Plugins
        "--enable-plugin=tk-inter",

        # Include packages that may not be auto-detected
        "--include-package=customtkinter",
        "--include-package=PIL",
        "--include-package=cv2",
        "--include-package=numpy",
        "--include-package=yaml",
        "--include-package=sklearn",
        "--include-package=librosa",
        "--include-package=soundfile",
        "--include-package=speech_recognition",
        "--include-package=ultralytics",
        "--include-package=services",
        "--include-package=services.speaker_recognition",

        # Include data files for customtkinter
        "--include-data-dir={}=customtkinter".format(
            os.path.join(os.path.dirname(__import__('customtkinter').__file__))
        ),

        # Exclude unnecessary packages to reduce size
        "--nofollow-import-to=pytest",
        "--nofollow-import-to=setuptools",
        "--nofollow-import-to=pip",
        "--nofollow-import-to=wheel",
        "--nofollow-import-to=matplotlib",
        "--nofollow-import-to=IPython",
        "--nofollow-import-to=jupyter",
        "--nofollow-import-to=notebook",

        # Follow imports
        "--follow-imports",

        # Output
        "--output-dir=.",

        # Main file
        "main.py"
    ]

    print("Build command:")
    print(" ".join(cmd[:10]) + " ...")
    print()

    # Run build
    result = subprocess.run(cmd, cwd=PROJECT_DIR)

    if result.returncode != 0:
        print("\nBuild failed with error code:", result.returncode)
        return False

    print("\nNuitka build completed successfully!")
    return True


def copy_required_files():
    """Copy required files to distribution folder"""
    print("\n" + "=" * 60)
    print("Copying required files to main.dist...")
    print("=" * 60)

    if not os.path.exists(DIST_DIR):
        print(f"Error: {DIST_DIR} does not exist!")
        return False

    # Copy individual files
    for filename in FILES_TO_COPY:
        src = os.path.join(PROJECT_DIR, filename)
        dst = os.path.join(DIST_DIR, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  Copied: {filename}")
        else:
            print(f"  Warning: {filename} not found, skipping...")

    # Copy folders
    for folder in FOLDERS_TO_COPY:
        src = os.path.join(PROJECT_DIR, folder)
        dst = os.path.join(DIST_DIR, folder)
        if os.path.exists(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  Copied folder: {folder}/")
        else:
            print(f"  Warning: {folder}/ not found, skipping...")

    print("\nFile copying completed!")
    return True


def show_result():
    """Show build result and next steps"""
    print("\n" + "=" * 60)
    print("BUILD COMPLETED!")
    print("=" * 60)

    exe_path = os.path.join(DIST_DIR, "main.exe")

    if os.path.exists(exe_path):
        size_mb = os.path.getsize(exe_path) / (1024 * 1024)
        print(f"\nExecutable created: {exe_path}")
        print(f"Size: {size_mb:.1f} MB")

        print("\n" + "-" * 60)
        print("NEXT STEPS:")
        print("-" * 60)
        print(f"1. Navigate to: {DIST_DIR}")
        print(f"2. Run: main.exe")
        print("3. If it works, you can distribute the entire 'main.dist' folder")
        print("\nTo test now, run:")
        print(f'   cd "{DIST_DIR}" && main.exe')
    else:
        print("\nWarning: main.exe was not found in the expected location.")
        print("Please check the build output for errors.")


def main():
    """Main build process"""
    print("""
    ╔═══════════════════════════════════════════╗
    ║   Voice Controller - EXE Builder          ║
    ║   Using Nuitka                            ║
    ╚═══════════════════════════════════════════╝
    """)

    # Check if Nuitka is installed
    try:
        import nuitka
        print(f"Nuitka version: {nuitka.__version__}")
    except ImportError:
        print("Nuitka is not installed. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "nuitka"])

    # Run build
    if not run_nuitka_build():
        print("\nBuild failed. Please check the errors above.")
        sys.exit(1)

    # Copy files
    if not copy_required_files():
        print("\nFile copying failed.")
        sys.exit(1)

    # Show result
    show_result()


if __name__ == "__main__":
    main()
