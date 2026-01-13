"""
SVM（サポートベクターマシン）ベースの話者認識

SVCを使用した二値分類による話者認識を行います。
"""

import os
import glob
import tempfile
import numpy as np
import librosa
import soundfile as sf
import joblib
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

from .base import SpeakerRecognizerBase, RecognitionResult, get_base_dir


class SVMRecognizer(SpeakerRecognizerBase):
    """SVM（SVC）ベースの話者認識クラス"""

    def __init__(self, config: dict):
        super().__init__(config)
        self._scaler = None
        self._existing_features = None
        self._existing_labels = None

    def _get_model_path(self) -> str:
        """モデルファイルのパスを取得"""
        base_dir = get_base_dir()
        return os.path.join(
            base_dir,
            self.config.get('model_path', 'speaker_model_svc.pkl')
        )

    def _get_data_path(self) -> str:
        """学習データファイルのパスを取得"""
        base_dir = get_base_dir()
        return os.path.join(base_dir, 'existing_data.pkl')

    def _extract_features(self, file_path: str) -> np.ndarray:
        """
        音声ファイルからMFCC特徴量を抽出

        Args:
            file_path: 音声ファイルのパス

        Returns:
            np.ndarray: MFCC特徴量（平均と標準偏差を連結）
        """
        try:
            y, sr = sf.read(file_path, dtype='float32')

            # ステレオ→モノラル変換
            if y.ndim > 1:
                y = y.T
                y = librosa.to_mono(y)

            # MFCC特徴量を抽出
            n_mfcc = self.config.get('n_mfcc', 13)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            mfccs_std = np.std(mfccs.T, axis=0)
            mfccs_processed = np.concatenate([mfccs_mean, mfccs_std])

            return mfccs_processed

        except Exception as e:
            print(f"SVM特徴量抽出エラー ({os.path.basename(file_path)}): {e}")
            return None

    def load_model(self) -> bool:
        """モデルをロード"""
        model_path = self._get_model_path()
        try:
            if os.path.exists(model_path):
                self._model = joblib.load(model_path)
                print(f"SVMモデルをロードしました: {model_path}")
            else:
                # 新しいモデルを作成
                kernel = self.config.get('kernel', 'rbf')
                C = self.config.get('C', 1.0)
                gamma = self.config.get('gamma', 'scale')
                self._model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
                print("新しいSVMモデルを作成しました")

            # 既存の学習データをロード
            data_path = self._get_data_path()
            if os.path.exists(data_path):
                data = joblib.load(data_path)
                self._existing_features = data.get('features')
                self._existing_labels = data.get('labels')

            self._is_loaded = True
            return True

        except Exception as e:
            print(f"SVMモデルのロードに失敗しました: {e}")
            return False

    def recognize(self, audio_data) -> RecognitionResult:
        """話者を認識"""
        if not self._is_loaded:
            return RecognitionResult(is_registered=False, confidence=0.0)

        temp_fname = None
        try:
            # AudioDataを一時ファイルに保存
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_data.get_wav_data())
                temp_fname = tmp.name

            # 特徴量抽出
            features = self._extract_features(temp_fname)
            if features is None:
                return RecognitionResult(is_registered=False, confidence=0.0)

            features = features.reshape(1, -1)

            # 予測
            try:
                prediction = self._model.predict(features)
                probabilities = self._model.predict_proba(features)
                is_registered = prediction[0] == 1
                confidence = float(np.max(probabilities))

                print(f"SVM出力: 登録={probabilities[0][1]:.4f}, 未登録={probabilities[0][0]:.4f}")

                return RecognitionResult(
                    is_registered=is_registered,
                    confidence=confidence,
                    raw_output=probabilities
                )
            except Exception as e:
                # モデルが未学習の場合
                print(f"SVM予測エラー（モデル未学習の可能性）: {e}")
                return RecognitionResult(is_registered=False, confidence=0.0)

        except Exception as e:
            print(f"SVM話者認識エラー: {e}")
            return RecognitionResult(is_registered=False, confidence=0.0)
        finally:
            if temp_fname and os.path.exists(temp_fname):
                try:
                    os.remove(temp_fname)
                except Exception:
                    pass

    def update(self, audio_data, label: int) -> bool:
        """モデルを更新（オンライン学習）"""
        if not self._is_loaded:
            return False

        temp_fname = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_data.get_wav_data())
                temp_fname = tmp.name

            features = self._extract_features(temp_fname)
            if features is None:
                return False

            features = features.reshape(1, -1)

            # 既存データとマージ
            if self._existing_features is not None:
                updated_features = np.vstack([self._existing_features, features])
                updated_labels = np.hstack([self._existing_labels, [label]])
            else:
                updated_features = features
                updated_labels = np.array([label])

            # 1クラスしかない場合はダミーデータを追加
            if len(np.unique(updated_labels)) < 2:
                print("1クラスのみのため、ダミーデータを追加します")
                dummy_features = np.random.rand(1, features.shape[1])
                dummy_label = 1 - label
                updated_features = np.vstack([updated_features, dummy_features])
                updated_labels = np.hstack([updated_labels, [dummy_label]])

            # 再学習
            self._model.fit(updated_features, updated_labels)

            # 保存
            self._existing_features = updated_features
            self._existing_labels = updated_labels
            joblib.dump(self._model, self._get_model_path())
            joblib.dump(
                {'features': updated_features, 'labels': updated_labels},
                self._get_data_path()
            )
            print("SVMモデルを更新しました")
            return True

        except Exception as e:
            print(f"SVMモデル更新エラー: {e}")
            return False
        finally:
            if temp_fname and os.path.exists(temp_fname):
                try:
                    os.remove(temp_fname)
                except Exception:
                    pass

    def train(self, my_voice_dir: str, others_voice_dir: str) -> bool:
        """モデルを学習"""
        print("SVMモデルの学習を開始します...")

        if not os.path.exists(my_voice_dir) or not os.path.exists(others_voice_dir):
            print(f"ディレクトリが見つかりません: {my_voice_dir}, {others_voice_dir}")
            return False

        features = []
        labels = []

        # 自分の声
        for audio_file in glob.glob(os.path.join(my_voice_dir, "*.wav")):
            print(f"自分の声を処理中: {audio_file}")
            mfcc_features = self._extract_features(audio_file)
            if mfcc_features is not None:
                features.append(mfcc_features)
                labels.append(1)

        # 他人の声
        for audio_file in glob.glob(os.path.join(others_voice_dir, "*.wav")):
            print(f"他人の声を処理中: {audio_file}")
            mfcc_features = self._extract_features(audio_file)
            if mfcc_features is not None:
                features.append(mfcc_features)
                labels.append(0)

        if not features:
            print("有効な音声ファイルがありません")
            return False

        # 学習
        self._model.fit(features, labels)

        # 評価
        predictions = self._model.predict(features)
        cm = confusion_matrix(labels, predictions)
        print("混同行列:\n", cm)

        # 保存
        self._existing_features = np.array(features)
        self._existing_labels = np.array(labels)
        joblib.dump(self._model, self._get_model_path())
        joblib.dump(
            {'features': self._existing_features, 'labels': self._existing_labels},
            self._get_data_path()
        )
        print(f"SVMモデルを保存しました: {self._get_model_path()}")
        return True
