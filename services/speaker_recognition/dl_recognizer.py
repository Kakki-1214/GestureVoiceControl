"""
ディープラーニング（LSTM/CNN）ベースの話者認識

TensorFlow/Kerasを使用したニューラルネットワークによる話者認識を行います。
"""

import os
import tempfile
import numpy as np
import librosa
import soundfile as sf

from .base import SpeakerRecognizerBase, RecognitionResult, get_base_dir

# TensorFlowのインポート（遅延インポート対応）
_tf = None
_tf_loaded = False


def _load_tensorflow():
    """TensorFlowを遅延ロード"""
    global _tf, _tf_loaded
    if not _tf_loaded:
        try:
            import tensorflow as tf
            _tf = tf
            _tf_loaded = True
        except ImportError:
            print("警告: TensorFlowがインストールされていません")
            _tf = None
    return _tf


class DLRecognizer(SpeakerRecognizerBase):
    """ディープラーニング（LSTM/CNN）ベースの話者認識クラス"""

    def __init__(self, config: dict):
        super().__init__(config)
        self._n_mfcc = config.get('n_mfcc', 13)
        self._max_len = config.get('max_len', 100)
        self._confidence_threshold = config.get('confidence_threshold', 0.5)

    def _get_model_path(self) -> str:
        """モデルファイルのパスを取得"""
        base_dir = get_base_dir()
        return os.path.join(
            base_dir,
            self.config.get('model_path', 'speaker_model_dl.keras')
        )

    def _create_model(self, input_shape: tuple):
        """新しいモデルを作成"""
        tf = _load_tensorflow()
        if tf is None:
            return None

        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Dense, Dropout, Input, LSTM, Conv1D,
            MaxPooling1D, BatchNormalization
        )
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.regularizers import l2

        model = Sequential([
            Input(shape=input_shape),
            Conv1D(filters=64, kernel_size=3, activation='relu', kernel_regularizer=l2(0.01)),
            MaxPooling1D(pool_size=2),
            BatchNormalization(),
            LSTM(64, return_sequences=False, kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(2, activation='softmax')
        ])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def _extract_features(self, file_path: str, augment: bool = False) -> np.ndarray:
        """
        音声ファイルからMFCC特徴量（シーケンス）を抽出

        Args:
            file_path: 音声ファイルのパス
            augment: データ拡張を行うかどうか

        Returns:
            np.ndarray: MFCC特徴量 (time x n_mfcc)
        """
        try:
            y, sr = sf.read(file_path, dtype='float32')
            if y.ndim > 1:
                y = librosa.to_mono(y)

            # 音声エネルギーチェック
            rms = np.sqrt(np.mean(y**2))
            energy_threshold = self.config.get('energy_threshold', 0.004)
            if rms < energy_threshold:
                print(f"音声エネルギーが低すぎます: {rms:.6f}")
                return None

            # データ拡張（ノイズ付加）
            if augment:
                noise_amp = 0.005 * np.random.uniform() * np.amax(y)
                y = y + noise_amp * np.random.normal(size=y.shape[0])
                y = y.astype('float32')

            # ノイズ除去（オプション）
            try:
                import noisereduce as nr
                y = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.9)
            except ImportError:
                pass
            except Exception as e:
                print(f"ノイズ除去エラー: {e}")

            # MFCC特徴量を抽出
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self._n_mfcc)
            mfccs = mfccs.T  # (time x n_mfcc)

            # 長さを揃える
            if mfccs.shape[0] < self._max_len:
                pad_width = self._max_len - mfccs.shape[0]
                mfccs = np.pad(mfccs, ((0, pad_width), (0, 0)), mode='constant')
            else:
                mfccs = mfccs[:self._max_len, :]

            return mfccs

        except Exception as e:
            print(f"DL特徴量抽出エラー: {e}")
            return None

    def load_model(self) -> bool:
        """モデルをロード"""
        tf = _load_tensorflow()
        if tf is None:
            print("TensorFlowが利用できないため、DLモデルをロードできません")
            return False

        model_path = self._get_model_path()
        try:
            if os.path.exists(model_path):
                from tensorflow.keras.optimizers import Adam
                self._model = tf.keras.models.load_model(model_path)
                self._model.compile(
                    optimizer=Adam(learning_rate=0.001),
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
                print(f"DLモデルをロードしました: {model_path}")
            else:
                self._model = self._create_model(input_shape=(self._max_len, self._n_mfcc))
                print("新しいDLモデルを作成しました")

            self._is_loaded = True
            return True

        except Exception as e:
            print(f"DLモデルのロードに失敗しました: {e}")
            return False

    def recognize(self, audio_data) -> RecognitionResult:
        """話者を認識"""
        if not self._is_loaded:
            return RecognitionResult(is_registered=False, confidence=0.0)

        temp_fname = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_data.get_wav_data())
                temp_fname = tmp.name

            features = self._extract_features(temp_fname)
            if features is None:
                print("特徴量抽出に失敗しました")
                return RecognitionResult(is_registered=False, confidence=0.0)

            # バッチ次元を追加
            features = np.expand_dims(features, axis=0)

            # 予測
            prediction = self._model.predict(features, verbose=0)

            print(f"DL出力: 登録={prediction[0][1]:.4f}, 未登録={prediction[0][0]:.4f}")

            confidence = float(np.max(prediction))
            is_registered = np.argmax(prediction) == 1

            # 確信度閾値チェック
            if confidence < self._confidence_threshold:
                is_registered = False
                print(f"確信度が閾値未満: {confidence:.2f} < {self._confidence_threshold}")

            return RecognitionResult(
                is_registered=is_registered,
                confidence=confidence,
                raw_output=prediction
            )

        except Exception as e:
            print(f"DL話者認識エラー: {e}")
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

            features = np.expand_dims(features, axis=0)
            # ラベルをone-hot形式に変換
            labels = np.array([[1, 0] if label == 0 else [0, 1]])

            # 1エポックで学習
            self._model.fit(features, labels, epochs=1, verbose=1)
            self._model.save(self._get_model_path())
            print("DLモデルを更新しました")
            return True

        except Exception as e:
            print(f"DLモデル更新エラー: {e}")
            return False
        finally:
            if temp_fname and os.path.exists(temp_fname):
                try:
                    os.remove(temp_fname)
                except Exception:
                    pass

    def train(self, my_voice_dir: str, others_voice_dir: str) -> bool:
        """モデルを学習"""
        tf = _load_tensorflow()
        if tf is None:
            return False

        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from sklearn.model_selection import train_test_split
        from sklearn.utils.class_weight import compute_class_weight

        print("DLモデルの学習を開始します...")

        if not os.path.exists(my_voice_dir):
            print(f"ディレクトリが見つかりません: {my_voice_dir}")
            return False

        X = []
        y = []

        # 自分の声（データ拡張あり）
        my_files = [f for f in os.listdir(my_voice_dir) if f.endswith('.wav')]
        print(f"登録話者サンプル数: {len(my_files)}")

        for fname in my_files:
            file_path = os.path.join(my_voice_dir, fname)
            # オリジナル
            features = self._extract_features(file_path)
            if features is not None:
                X.append(features)
                y.append([0, 1])
            # データ拡張
            for _ in range(2):
                features_aug = self._extract_features(file_path, augment=True)
                if features_aug is not None:
                    X.append(features_aug)
                    y.append([0, 1])

        # 他人の声（データ拡張あり）
        if os.path.exists(others_voice_dir):
            others_files = [f for f in os.listdir(others_voice_dir) if f.endswith('.wav')]
            print(f"未登録話者サンプル数: {len(others_files)}")

            for fname in others_files:
                file_path = os.path.join(others_voice_dir, fname)
                features = self._extract_features(file_path)
                if features is not None:
                    X.append(features)
                    y.append([1, 0])
                for _ in range(2):
                    features_aug = self._extract_features(file_path, augment=True)
                    if features_aug is not None:
                        X.append(features_aug)
                        y.append([1, 0])

        if not X:
            print("学習データがありません")
            return False

        X = np.array(X)
        y = np.array(y)
        print(f"総データ数: {len(X)}")

        # 検証データ分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=np.argmax(y, axis=1), random_state=42
        )

        # クラス重み
        class_weights_array = compute_class_weight(
            'balanced',
            classes=np.unique(np.argmax(y_train, axis=1)),
            y=np.argmax(y_train, axis=1)
        )
        class_weights = {i: class_weights_array[i] for i in range(len(class_weights_array))}

        # コールバック
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001)
        ]

        # 学習
        self._model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=8,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )

        # 評価
        val_loss, val_acc = self._model.evaluate(X_val, y_val, verbose=0)
        print(f"検証精度: {val_acc:.4f}")

        # 保存
        self._model.save(self._get_model_path())
        print(f"DLモデルを保存しました: {self._get_model_path()}")
        return True
