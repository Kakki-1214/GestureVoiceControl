import sys
import os
import joblib
import numpy as np
import torch

# =========================================================
# 【最重要エリア】 ライブラリの読み込み順序を厳守してください
# =========================================================

# 1. まず torchaudio をインポート
import torchaudio

# 2. speechbrain をインポートする「前」に、不具合修正パッチを当てる
#    (これをしないと list_audio_backends エラーが出ます)
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

# 3. Windowsでの読み込みエラー(TorchCodec)を防ぐため soundfile を準備
try:
    import soundfile as sf
except ImportError:
    print("エラー: soundfile がインストールされていません。")
    print("pip install soundfile を実行してください。")
    sys.exit(1)

# 4. 最後に speechbrain をインポート
#    (huggingface_hub<0.25.0 が入っていれば use_auth_token エラーも出ません)
from speechbrain.inference.speaker import EncoderClassifier
from sklearn.svm import SVC

# =========================================================

def train():
    # フォルダ設定
    base_dir = os.path.dirname(os.path.abspath(__file__))
    me_dir = os.path.join(base_dir, "my_voice_samples")
    others_dir = os.path.join(base_dir,"others_voice_samples")

    print(f"\n実行場所: {base_dir}")
    print("AIモデルを準備中...")

    try:
        # モデル読み込み
        speaker_encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    except Exception as e:
        print(f"\n【エラー】モデル読み込み失敗: {e}")
        print("対策: pip install \"huggingface_hub<0.25.0\" を実行してください。")
        return

    # --- 堅牢な読み込み関数 (soundfile使用) ---
    def extract_embedding_robust(wav_path):
        """torchaudioを使わずsoundfileで直接読むことでエラー回避"""
        # 1. soundfileで読み込み (TorchCodecエラーを回避)
        data, samplerate = sf.read(wav_path)
        
        # 2. ステレオ(2ch)なら平均をとってモノラル化
        if len(data.shape) > 1:
            data = data.mean(axis=1)
            
        # 3. AI用データ型(Tensor)に変換
        signal = torch.from_numpy(data).float()
        
        # 4. 次元を合わせる
        if len(signal.shape) == 1:
            signal = signal.unsqueeze(0)
            
        # 5. 特徴量変換
        embeddings = speaker_encoder.encode_batch(signal)
        return embeddings.squeeze().numpy()

    X = []
    y = []

    print("-" * 40)
    print("学習データの読み込み")
    print("-" * 40)

    # 自分の声
    if os.path.exists(me_dir):
        files = [f for f in os.listdir(me_dir) if f.lower().endswith(".wav")]
        print(f"自分の声: {len(files)} ファイル")
        for filename in files:
            path = os.path.join(me_dir, filename)
            try:
                emb = extract_embedding_robust(path)
                X.append(emb)
                y.append(1) # ラベル1: 自分
                print(f"  [OK] {filename}")
            except Exception as e:
                print(f"  [NG] {filename} -> {e}")
    else:
        print(f"エラー: フォルダがありません {me_dir}")

    # 他人の声
    if os.path.exists(others_dir):
        files = [f for f in os.listdir(others_dir) if f.lower().endswith(".wav")]
        print(f"他人の声: {len(files)} ファイル")
        for filename in files:
            path = os.path.join(others_dir, filename)
            try:
                emb = extract_embedding_robust(path)
                X.append(emb)
                y.append(0) # ラベル0: 他人
                print(f"  [OK] {filename}")
            except Exception as e:
                print(f"  [NG] {filename} -> {e}")

    # 学習実行
    if len(X) > 0:
        print("\n分類器を作成中...")
        clf = SVC(probability=True)
        
        # データ不足時の救済措置
        if len(set(y)) < 2:
            print("警告: 比較データが不足しているため、仮データを追加して学習させます。")
            X.append(np.random.rand(192))
            y.append(0 if y[0]==1 else 1)

        clf.fit(X, y)
        save_path = os.path.join(base_dir, 'my_voice_model.pkl')
        joblib.dump(clf, save_path)
        print("\n" + "="*40)
        print(f"★ 成功です！ モデルを作成しました: {save_path}")
        print("="*40)
    else:
        print("\n【失敗】学習できるデータがありませんでした。")

if __name__ == "__main__":
    train()