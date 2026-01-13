import librosa
import numpy as np
import soundfile as sf
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM, Conv1D, MaxPooling1D, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os
import tempfile
import noisereduce as nr # ノイズ除去用

# 定数定義
N_MFCC = 13
MAX_LEN = 100  # シーケンスの最大長（フレーム数）

# --- ディープラーニングベースの話者認識モデル (LSTM/CNN) ---
def create_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        # 1D Convolution for local feature extraction
        Conv1D(filters=64, kernel_size=3, activation='relu', kernel_regularizer=l2(0.01)),
        MaxPooling1D(pool_size=2),
        BatchNormalization(),
        
        # LSTM for temporal dependencies
        LSTM(64, return_sequences=False, kernel_regularizer=l2(0.01)),
        Dropout(0.5),  # 0.3 -> 0.5に強化
        
        # Dense layers for classification
        Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.5),  # 0.3 -> 0.5に強化
        Dense(2, activation='softmax')  # 2クラス分類（登録話者 vs 未登録話者）
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# --- データ拡張（ノイズ付加） ---
def augment_audio(y, sr):
    # ホワイトノイズを追加
    noise_amp = 0.005 * np.random.uniform() * np.amax(y)
    y_noise = y.astype('float64') + noise_amp * np.random.normal(size=y.shape[0])
    return y_noise.astype('float32')

# --- 音声エネルギー検出 ---
def has_audio_energy(y, sr, energy_threshold=0.004, min_duration=0.1):
    """
    音声データに実際の発話が含まれているかチェック
    
    Args:
        y: 音声データ (numpy array)
        sr: サンプリングレート
        energy_threshold: RMSエネルギーの閾値
        min_duration: 最小音声長(秒)
    
    Returns:
        bool: 音声が含まれている場合True
    """
    try:
        # 音声長チェック
        duration = len(y) / sr
        if duration < min_duration:
            print(f"音声が短すぎます: {duration:.2f}秒 (最小: {min_duration}秒)")
            return False
        
        # RMSエネルギー計算
        rms = np.sqrt(np.mean(y**2))
        
        # エネルギーが閾値以上かチェック
        if rms < energy_threshold:
            print(f"音声エネルギーが低すぎます: {rms:.6f} (閾値: {energy_threshold})")
            return False
        
        print(f"音声エネルギー検出: RMS={rms:.6f}, 長さ={duration:.2f}秒")
        return True
    except Exception as e:
        print(f"音声エネルギー検出エラー: {e}")
        return False

# --- 特徴量抽出（シーケンスとして抽出） ---
def extract_features(file_path, max_len=MAX_LEN, augment=False):
    try:
        y, sr = sf.read(file_path, dtype='float32')
        if y.ndim > 1:
            y = librosa.to_mono(y)
        
        # 音声エネルギーチェック（学習時は拡張前にチェック）
        if not augment and not has_audio_energy(y, sr):
            print("音声エネルギーが不足しています。特徴量抽出をスキップします。")
            return None
            
        # データ拡張
        if augment:
            y = augment_audio(y, sr)

        # --- ノイズ除去 (Training時も推論時と同じ条件にする) ---
        # noisereduceは16bit intまたはfloat32を期待するが、ここではfloat32
        # stationary=Trueで推論時と合わせる
        try:
            y = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.9)
        except Exception as e:
            print(f"ノイズ除去エラー(学習時): {e}")

        # MFCC特徴量を抽出 (n_mfcc x time)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        
        # 転置して (time x n_mfcc) にする
        mfccs = mfccs.T
        
        # 長さを揃える（パディングまたは切り捨て）
        if mfccs.shape[0] < max_len:
            pad_width = max_len - mfccs.shape[0]
            mfccs = np.pad(mfccs, ((0, pad_width), (0, 0)), mode='constant')
        else:
            mfccs = mfccs[:max_len, :]
            
        return mfccs
    except Exception as e:
        print(f"特徴量抽出エラー: {e}")
        return None

# --- モデルのロードまたは初期化 ---
model_path = 'speaker_model_dl.keras'

def load_or_create_model():
    if os.path.exists(model_path):
        try:
            model = tf.keras.models.load_model(model_path)
            print("ディープラーニング話者認識モデルをロードしました。")
            # モデルを再コンパイルして警告を解消
            model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
            return model
        except Exception as e:
            print(f"モデルのロードに失敗しました: {e}")
            print("新しいモデルを作成します。")
    
    # 新しいモデルを作成
    model = create_model(input_shape=(MAX_LEN, N_MFCC))
    print("新しいディープラーニング話者認識モデルを作成しました。")
    return model

model = load_or_create_model()

# --- 話者認識（デバッグ用出力を追加） ---
def is_registered_speaker(audio_data):
    temp_fname = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data.get_wav_data())
            temp_fname = tmp.name

        features = extract_features(temp_fname)
        if features is None:
            print("特徴量抽出に失敗しました（音声エネルギー不足の可能性）")
            return False, 0.0

        # バッチ次元を追加 (1, time, n_mfcc)
        features = np.expand_dims(features, axis=0)
        
        prediction = model.predict(features, verbose=0)

        # デバッグ用: モデルの出力を表示
        print(f"モデル出力: 登録話者={prediction[0][1]:.4f}, 未登録話者={prediction[0][0]:.4f}")

        confidence = np.max(prediction)
        is_registered = np.argmax(prediction) == 1 # 1: 登録話者

        # 確信度の閾値チェック（0.75に引き上げて誤検出を削減）
        if confidence < 0.5:
            is_registered = False
            print(f"確信度が閾値未満: {confidence:.2f} < 0.5")

        print(f"判定結果: is_registered={is_registered}, confidence={confidence:.2f}")
        return is_registered, confidence
    except Exception as e:
        print(f"話者認識中にエラーが発生しました: {e}")
        return False, 0.0
    finally:
        if temp_fname and os.path.exists(temp_fname):
            try:
                os.remove(temp_fname)
            except:
                pass

# --- モデルの強化学習 ---
def update_model(audio_data, label):
    temp_fname = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data.get_wav_data())
            temp_fname = tmp.name

        features = extract_features(temp_fname)
        if features is None:
            return

        features = np.expand_dims(features, axis=0)
        labels = np.array([[1, 0] if label == 0 else [0, 1]])  # 未登録話者: [1, 0], 登録話者: [0, 1]

        model.fit(features, labels, epochs=1, verbose=1)
        model.save(model_path)
        print("モデルを更新しました。")
    except Exception as e:
        print(f"モデル更新中にエラーが発生しました: {e}")
    finally:
        if temp_fname and os.path.exists(temp_fname):
            try:
                os.remove(temp_fname)
            except:
                pass

# --- 学習用コード ---
def train_model():
    try:
        # データセットの準備
        my_voice_dir = 'my_voice_samples'
        others_voice_dir = 'others_voice_samples'
        
        if not os.path.exists(my_voice_dir):
            os.makedirs(my_voice_dir)
        if not os.path.exists(others_voice_dir):
            os.makedirs(others_voice_dir)

        my_voice_files = [os.path.join(my_voice_dir, f) for f in os.listdir(my_voice_dir) if f.endswith('.wav')]
        others_voice_files = [os.path.join(others_voice_dir, f) for f in os.listdir(others_voice_dir) if f.endswith('.wav')]

        X = []
        y = []

        print(f"登録話者サンプル数: {len(my_voice_files)}")
        print(f"未登録話者サンプル数: {len(others_voice_files)}")

        if len(my_voice_files) == 0:
            print("警告: 登録話者の音声ファイルがありません。学習できません。")
            return

        # 登録話者のデータを追加 (データ拡張あり)
        for file_path in my_voice_files:
            # オリジナル
            features = extract_features(file_path)
            if features is not None:
                X.append(features)
                y.append([0, 1])  # 登録話者: [0, 1]
            
            # データ拡張（ノイズ付加）を2回行う（3回 -> 2回に削減）
            for _ in range(2):
                features_aug = extract_features(file_path, augment=True)
                if features_aug is not None:
                    X.append(features_aug)
                    y.append([0, 1])

        # 未登録話者のデータを追加 (データ拡張あり)
        for file_path in others_voice_files:
            # オリジナル
            features = extract_features(file_path)
            if features is not None:
                X.append(features)
                y.append([1, 0])  # 未登録話者: [1, 0]
            
            # データ拡張（ノイズ付加）を2回行う（1回 -> 2回に増加）
            for _ in range(2):
                features_aug = extract_features(file_path, augment=True)
                if features_aug is not None:
                    X.append(features_aug)
                    y.append([1, 0])

        if not X:
             print("学習データがありません。")
             return

        # データをnumpy配列に変換
        X = np.array(X)
        y = np.array(y)
        
        print(f"総データ数: {len(X)}")
        print(f"登録話者: {np.sum(y[:, 1])}, 未登録話者: {np.sum(y[:, 0])}")

        # 検証データ分割（20%を検証用に）
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=np.argmax(y, axis=1), random_state=42
        )
        print(f"訓練データ: {len(X_train)}, 検証データ: {len(X_val)}")
        
        # クラス重み付けの計算
        from sklearn.utils.class_weight import compute_class_weight
        class_weights_array = compute_class_weight(
            'balanced',
            classes=np.unique(np.argmax(y_train, axis=1)),
            y=np.argmax(y_train, axis=1)
        )
        class_weights = {i: class_weights_array[i] for i in range(len(class_weights_array))}
        print(f"クラス重み: {class_weights}")

        # 既存モデルを使用（継続学習）
        global model
        if os.path.exists(model_path):
            print("既存モデルをロードして継続学習します...")
            try:
                model = tf.keras.models.load_model(model_path)
                model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
            except Exception as e:
                print(f"既存モデルのロード失敗: {e}")
                print("新しいモデルを作成します。")
                model = create_model(input_shape=(MAX_LEN, N_MFCC))
        else:
            print("新しいモデルを作成します。")
            model = create_model(input_shape=(MAX_LEN, N_MFCC))

        # コールバックの設定
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                verbose=1,
                min_lr=0.00001
            )
        ]

        # モデルの学習
        print("モデルの学習を開始します...")
        epochs = 100  # Early Stoppingで自動的に停止
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=8,
            verbose=1,
            shuffle=True,
            callbacks=callbacks,
            class_weight=class_weights
        )

        # 検証データでの評価
        print("\n=== 検証データでの評価 ===")
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        print(f"検証精度: {val_acc:.4f}")
        print(f"検証损失: {val_loss:.4f}")
        
        # 訓練データでの評価（過学習チェック）
        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        print(f"訓練精度: {train_acc:.4f}")
        print(f"訓練损失: {train_loss:.4f}")
        
        if train_acc - val_acc > 0.1:
            print("\n警告: 過学習の可能性があります（訓練精度 >> 検証精度）")
        else:
            print("\n過学習は見られません。")

        # 学習済みモデルを保存
        model.save(model_path)
        print("学習済みモデルを保存しました。")

    except Exception as e:
        print(f"学習中にエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()

# --- メイン処理 ---
if __name__ == "__main__":
    print("ディープラーニング話者認識システム (LSTM/CNN版)")
    train_model()  # 学習を実行