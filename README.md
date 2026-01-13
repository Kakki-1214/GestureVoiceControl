# GestureVoiceControl

Windows向けのジェスチャー＆音声制御アプリケーションです。カメラでの手の動き検出と音声認識を組み合わせ、ハンズフリーでPCを操作できます。

## 機能

- **ジェスチャー検知**: YOLOv8によるリアルタイムポーズ推定で手を挙げるジェスチャーを検出
- **話者認識**: ディープラーニング(LSTM/CNN)またはSVMモデルによる話者認証
- **音声コマンド**: Google Speech APIを使用した日本語音声認識
- **ウィンドウ制御**: 音声コマンドでアプリケーションウィンドウを自動配置
- **モダンGUI**: CustomTkinterによるダークモード対応のインターフェース

## システム要件

- Windows 10/11
- Python 3.10以上
- Webカメラ
- マイク

## インストール

### インストーラーを使用（推奨）

[Releases](https://github.com/Kakki-1214/GestureVoiceControl/releases)ページから最新のインストーラー(`GestureVoiceControl_Setup.exe`)をダウンロードして実行してください。

### ソースからインストール

```bash
# リポジトリをクローン
git clone https://github.com/Kakki-1214/GestureVoiceControl.git
cd GestureVoiceControl

# 依存関係をインストール
pip install -r requirements.txt

# アプリケーションを起動
python gui_app.py
```

## 使い方

1. アプリケーションを起動するとカメラプレビューが表示されます
2. **手を挙げる**ジェスチャーで音声認識が起動します（Activeモード）
3. Active状態で音声コマンドを発話すると、設定されたレイアウトが適用されます
4. 手を下げると一定時間後にStandbyモードに戻ります

### 設定

右側の設定パネルから以下の項目を調整できます：

| 設定項目 | 説明 |
|---------|------|
| ジェスチャー検知 | ジェスチャーによる起動のON/OFF |
| 話者認識モデル | DL(LSTM/CNN)またはSVMを選択 |
| 認識感度 | 話者認証の確信度閾値（10-100%） |
| 認証キャッシュ | 一度認証後の有効時間（秒） |
| ウェイク持続 | Active状態の持続時間（秒） |

### 設定ファイル

`config.yaml`でレイアウトや詳細設定をカスタマイズできます。

## プロジェクト構成

```
GestureVoiceControl/
├── gui_app.py          # メインGUIアプリケーション
├── gui_settings.py     # 設定画面
├── camera.py           # カメラ処理
├── window_controller.py # ウィンドウ制御
├── config.yaml         # 設定ファイル
├── requirements.txt    # 依存関係
├── services/           # サービスモジュール
│   └── speaker_recognition.py  # 話者認識
└── build_exe.py        # ビルドスクリプト
```

## ライセンス

このプロジェクトは[MIT License](LICENSE)の下で公開されています。

## 作者

Kakki-1214
