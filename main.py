#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Voice Controller - Main Entry Point

ジェスチャー制御 + 話者認識 音声コマンドシステム

使用方法:
    python main.py          # GUIモードで起動
    python main.py --cli    # CLIモード（従来のcamera.py）で起動
    python main.py --help   # ヘルプを表示

必要なパッケージ:
    pip install customtkinter pillow opencv-python ultralytics
    pip install speechrecognition pyaudio pyyaml
    pip install tensorflow scikit-learn librosa soundfile
"""

import sys
import os
import argparse

# プロジェクトのルートディレクトリをパスに追加
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def check_dependencies():
    """依存パッケージをチェック"""
    missing = []

    # 必須パッケージ
    required = [
        ('customtkinter', 'customtkinter'),
        ('PIL', 'pillow'),
        ('cv2', 'opencv-python'),
        ('yaml', 'pyyaml'),
        ('numpy', 'numpy'),
    ]

    # オプションパッケージ
    optional = [
        ('ultralytics', 'ultralytics'),
        ('speech_recognition', 'speechrecognition'),
        ('tensorflow', 'tensorflow'),
        ('sklearn', 'scikit-learn'),
        ('librosa', 'librosa'),
    ]

    print("依存パッケージをチェック中...")

    for module, package in required:
        try:
            __import__(module)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [NG] {package} - 必須")
            missing.append(package)

    for module, package in optional:
        try:
            __import__(module)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [--] {package} - オプション")

    if missing:
        print("\n以下のパッケージをインストールしてください:")
        print(f"  pip install {' '.join(missing)}")
        return False

    print("\n依存関係のチェックが完了しました。")
    return True


def run_gui():
    """GUIモードで起動"""
    print("=" * 50)
    print("Voice Controller - GUI Mode")
    print("=" * 50)

    try:
        from gui_app import VoiceControllerApp
        app = VoiceControllerApp()
        app.mainloop()
    except ImportError as e:
        print(f"GUIの起動に失敗しました: {e}")
        print("\n以下のコマンドで依存パッケージをインストールしてください:")
        print("  pip install customtkinter pillow")
        sys.exit(1)
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def run_cli():
    """CLIモード（従来のcamera.py）で起動"""
    print("=" * 50)
    print("Voice Controller - CLI Mode")
    print("=" * 50)

    try:
        from camera import main
        main()
    except ImportError as e:
        print(f"CLIモードの起動に失敗しました: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def run_settings_only():
    """設定画面のみを起動"""
    print("=" * 50)
    print("Voice Controller - Settings")
    print("=" * 50)

    try:
        from gui_settings import SettingsWindow
        app = SettingsWindow()
        app.mainloop()
    except ImportError as e:
        print(f"設定画面の起動に失敗しました: {e}")
        sys.exit(1)


def main():
    """メインエントリーポイント"""
    parser = argparse.ArgumentParser(
        description="Voice Controller - ジェスチャー制御 + 話者認識 音声コマンドシステム",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python main.py              GUIモードで起動（デフォルト）
  python main.py --cli        CLIモード（OpenCVウィンドウ）で起動
  python main.py --settings   設定画面のみを起動
  python main.py --check      依存パッケージをチェック

詳細情報:
  GitHub: https://github.com/your-repo/voice-controller
        """
    )

    parser.add_argument(
        '--cli', action='store_true',
        help='CLIモード（従来のcamera.py）で起動'
    )
    parser.add_argument(
        '--settings', action='store_true',
        help='設定画面のみを起動'
    )
    parser.add_argument(
        '--check', action='store_true',
        help='依存パッケージをチェック'
    )
    parser.add_argument(
        '--version', action='version',
        version='Voice Controller v1.0.0'
    )

    args = parser.parse_args()

    # ロゴを表示
    print("""
    ╔═══════════════════════════════════════════════╗
    ║                                               ║
    ║   ██╗   ██╗ ██████╗ ██╗ ██████╗███████╗      ║
    ║   ██║   ██║██╔═══██╗██║██╔════╝██╔════╝      ║
    ║   ██║   ██║██║   ██║██║██║     █████╗        ║
    ║   ╚██╗ ██╔╝██║   ██║██║██║     ██╔══╝        ║
    ║    ╚████╔╝ ╚██████╔╝██║╚██████╗███████╗      ║
    ║     ╚═══╝   ╚═════╝ ╚═╝ ╚═════╝╚══════╝      ║
    ║                                               ║
    ║   C O N T R O L L E R                        ║
    ║                                               ║
    ╚═══════════════════════════════════════════════╝
    """)

    # 依存関係チェックモード
    if args.check:
        check_dependencies()
        return

    # 設定画面のみモード
    if args.settings:
        run_settings_only()
        return

    # CLIモード
    if args.cli:
        run_cli()
        return

    # デフォルト: GUIモード
    run_gui()


if __name__ == "__main__":
    main()
