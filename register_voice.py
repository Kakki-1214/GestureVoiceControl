import librosa
import numpy as np
from sklearn.svm import OneClassSVM, SVC  # OneClassSVM と SVC をインポート
from sklearn.metrics import confusion_matrix
import joblib
import glob
import os
import noisereduce as nr
import soundfile as sf  # soundfile をインポート
import tempfile  # 一時ファイル作成のためにインポート

def extract_features(file_path):
    """
    音声ファイルから特徴量（MFCC）を抽出する関数。
    音声の読み込みに soundfile を使用。
    """
    try:
        # --- 変更点: soundfileで音声データを読み込む ---
        # y: 音声データ（Numpy配列）, sr: サンプリングレート
        y, sr = sf.read(file_path, dtype='float32')
        # -----------------------------------------

        # ステレオ音声の場合、モノラルに変換
        if y.ndim > 1:
            y = y.T
            y = librosa.to_mono(y)

        # 無音部分を削除
        # y, _ = librosa.effects.trim(y, top_db=20)  # top_dbで無音の閾値を設定

        # (ノイズ除去処理はコメントアウトのまま)
        # ...

        # MFCC特徴量を抽出
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        mfccs_std = np.std(mfccs.T, axis=0)
        mfccs_processed = np.concatenate([mfccs_mean, mfccs_std])

        return mfccs_processed

    except Exception as e:
        print(f"特徴量抽出エラー ({os.path.basename(file_path)}): {e}")
        return None


def train_model():
    """
    音声データから学習を行い、話者認識モデルを作成する関数。
    """
    print("モデルの学習を開始します...")
    voice_dir = "my_voice_samples"
    if not os.path.exists(voice_dir):
        print(f"'{voice_dir}' ディレクトリを作成してください。その中にあなたの音声ファイルを .wav 形式で入れてください。")
        return

    features = []

    for audio_file in glob.glob(os.path.join(voice_dir, "*.wav")):
        print(f"特徴量を抽出中: {audio_file}")
        mfcc_features = extract_features(audio_file)
        
        # 特徴量抽出が成功した場合のみ追加
        if mfcc_features is not None:
            features.append(mfcc_features)

    if not features:
        print("有効な音声ファイルが見つからなかったため、学習をスキップします。")
        return

    # OneClassSVMモデルを学習
    print("OneClassSVMモデルを学習中（異常検知モード）...")
    # nu: 訓練データ内の異常値の割合の推定値。
    # 0.05 (5%) に設定するのが一般的。値を小さくすると判定が厳しくなります。
    model = OneClassSVM(kernel='rbf', nu=0.05)
    model.fit(features)

    # モデルを保存
    model_filename = 'speaker_model_oneclass.pkl'
    joblib.dump(model, model_filename)
    print(f"モデルが '{model_filename}' として保存されました。")

def train_model_with_others():
    """
    自分の声と他人の声を学習し、分類モデルを作成する関数。
    """
    print("自分の声と他人の声を学習するモデルの作成を開始します...")
    my_voice_dir = "my_voice_samples"
    others_voice_dir = "others_voice_samples"

    if not os.path.exists(my_voice_dir) or not os.path.exists(others_voice_dir):
        print(f"'{my_voice_dir}' または '{others_voice_dir}' ディレクトリを作成してください。")
        print("それぞれに自分の声と他人の声の音声ファイルを .wav 形式で入れてください。")
        return

    features = []
    labels = []

    # 自分の声の特徴量を抽出してラベルを付ける
    for audio_file in glob.glob(os.path.join(my_voice_dir, "*.wav")):
        print(f"自分の声の特徴量を抽出中: {audio_file}")
        mfcc_features = extract_features(audio_file)
        if mfcc_features is not None:
            features.append(mfcc_features)
            labels.append(1)  # 自分の声をラベル1とする

    # 他人の声の特徴量を抽出してラベルを付ける
    for audio_file in glob.glob(os.path.join(others_voice_dir, "*.wav")):
        print(f"他人の声の特徴量を抽出中: {audio_file}")
        mfcc_features = extract_features(audio_file)
        if mfcc_features is not None:
            features.append(mfcc_features)
            labels.append(0)  # 他人の声をラベル0とする

    if not features:
        print("有効な音声ファイルが見つからなかったため、学習をスキップします。")
        return

    # SVCモデルを学習
    print("SVCモデルを学習中...")
    # model = SVC(kernel='rbf', probability=True)
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
    model.fit(features, labels)

    # 混同行列の表示
    predictions = model.predict(features)
    cm = confusion_matrix(labels, predictions)
    print("混同行列:\n", cm)

    # モデルを保存
    model_filename = 'speaker_model_svc.pkl'
    joblib.dump(model, model_filename)
    print(f"モデルが '{model_filename}' として保存されました。")

# --- 強化学習の導入 ---
def update_model(audio_data, label):
    temp_fname = None
    try:
        # AudioDataオブジェクトからwavデータを一時ファイルに保存
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data.get_wav_data())
            temp_fname = tmp.name

        # 音声データをロード
        features = extract_features(temp_fname)
        if features is None:
            return

        # 特徴量データを2次元配列に変換
        features = features.reshape(1, -1)

        # 既存データの読み込み
        try:
            existing_data = joblib.load('existing_data.pkl')
            existing_features = existing_data['features']
            existing_labels = existing_data['labels']
        except FileNotFoundError:
            existing_features = np.empty((0, features.shape[1]))
            existing_labels = np.array([])

        # 新しいデータを統合
        updated_features = np.vstack([existing_features, features])
        updated_labels = np.hstack([existing_labels, [label]])

        # ラベルデータが1クラスの場合、仮のデータを追加
        if len(np.unique(updated_labels)) < 2:
            print("ラベルデータが1クラスしか含まれていません。仮のデータを追加します。")
            dummy_features = np.random.rand(1, features.shape[1])  # 仮の特徴量データ
            dummy_label = 1 - label  # 仮のラベル（逆のクラス）
            updated_features = np.vstack([updated_features, dummy_features])
            updated_labels = np.hstack([updated_labels, [dummy_label]])

        # モデルを再学習
        speaker_model.fit(updated_features, updated_labels)
        joblib.dump(speaker_model, 'speaker_model_svc.pkl')
        print("モデルを更新しました。")

        # 統合データを保存
        joblib.dump({'features': updated_features, 'labels': updated_labels}, 'existing_data.pkl')
        print("統合データを保存しました。")

    except Exception as e:
        print(f"モデル更新中にエラーが発生しました: {e}")
    finally:
        # 一時ファイルを削除
        try:
            if temp_fname and os.path.exists(temp_fname):
                os.remove(temp_fname)
        except Exception:
            pass

# speaker_modelの定義を追加
try:
    speaker_model = joblib.load('speaker_model_svc.pkl')
    print("SVC話者認識モデルをロードしました。")
except Exception:
    from sklearn.svm import SVC
    speaker_model = SVC(probability=True)
    print("新しいSVC話者認識モデルを作成しました。")

if __name__ == "__main__":
    # train_model()  # 必要に応じてコメントを外して実行
    train_model_with_others()  # 自分の声と他人の声のモデルを学習