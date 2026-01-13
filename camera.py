import subprocess
import time
import concurrent.futures
import threading
import pygetwindow as gw
import speech_recognition as sr
import cv2
from ultralytics import YOLO
import gc
from collections import deque
import pyautogui
from window_controller import WindowController, WindowSnapper
import numpy as np
import os
import yaml

# --- 設定ファイル読み込み ---
def load_config(config_path='config.yaml'):
    """config.yamlから設定を読み込む"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(script_dir, config_path)
    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"警告: 設定ファイル '{full_path}' が見つかりません。デフォルト値を使用します。")
        return {}
    except yaml.YAMLError as e:
        print(f"警告: 設定ファイルの読み込みエラー: {e}")
        return {}

config = load_config()

# --- 話者認識サービスの初期化 ---
from services.speaker_recognition import create_recognizer
speaker_recognizer = create_recognizer(config)

# optional imports for noise reduction and soundfile
try:
    import noisereduce as nr
    has_noisereduce = True
except Exception:
    nr = None
    has_noisereduce = False

try:
    import soundfile as sf
    has_soundfile = True
except Exception:
    sf = None
    has_soundfile = False

# optional tkinter import (for headless envs may fail)
try:
    import tkinter as tk
    has_tk = True
except Exception:
    tk = None
    has_tk = False

# --- 話者認識モデルの確認 ---
has_speaker_model = speaker_recognizer.is_loaded
if has_speaker_model:
    model_info = speaker_recognizer.get_model_info()
    print(f"話者認識機能が有効です（タイプ: {model_info['type']}）")
else:
    print("警告: 話者認識モデルのロードに失敗しました")

# --- グローバル変数 ---
last_verified_time = 0
# 設定ファイルから定数を読み込み（デフォルト値付き）
VERIFICATION_CACHE_DURATION = config.get('speaker_recognition', {}).get('verification_cache_duration', 15)
ENERGY_THRESHOLD = config.get('speaker_recognition', {}).get('energy_threshold', 0.004)
wake_expiry_time = 0.0 # ウェイクタイマー（ラッチ機能）
WAKE_DURATION = config.get('wake', {}).get('duration', 10.0)
last_audio_data = None # 強化学習用: 最後に認識した音声データ
feedback_pending = False # フィードバック待ち状態
last_recognition_result = None # 最後の認識結果 (True/False)

# ジェスチャー認識設定
RAISE_START_THRESHOLD = config.get('gesture', {}).get('raise_start_threshold', 0.6)
RAISE_STOP_THRESHOLD = config.get('gesture', {}).get('raise_stop_threshold', 0.4)

# 音声認識設定
SPEECH_CONFIG = config.get('speech_recognition', {})

# アプリのレイアウト（設定ファイルから読み込み）
layouts = config.get('layouts', {})
window_controller = WindowController()
def wait_for_window(title, timeout=20, check_interval=0.5): # タイムアウトとチェック間隔を調整
    """指定されたタイトルのウィンドウを待機し、見つかったら返す"""
    start_time = time.time()
    while time.time() - start_time < timeout:
        windows = gw.getWindowsWithTitle(title)
        if windows:
            return windows[0]
        time.sleep(check_interval) 
    return None

def list_open_windows(): 
    windows = gw.getAllWindows()
    print("現在開いているウィンドウ一覧:")
    for win in windows:
        if win.title:
            print(f"- {win.title}")

def apply_layout(layout):
    for app_info in layout:
        app_path = app_info["path"]
        app_title = app_info["title"]
        
        # 既存のウィンドウを探す
        existing_windows = gw.getWindowsWithTitle(app_title)
        
        # ウィンドウが見つからない場合のみ起動を試みる
        if not existing_windows:
            try:
                    print(f"'{app_title}' ({app_path}) を起動中...")
                    subprocess.Popen(app_path)
            except FileNotFoundError:
                    print(f"エラー: {app_path} が見つかりません。パスを確認してください。")
                    continue
            except OSError as e:
                    print(f"エラー: '{app_title}' の起動中に問題が発生しました: {e}")
                    print("このアプリケーションの起動には管理者権限が必要な場合があります。")
                    continue
        
        win = wait_for_window(app_title, timeout=20)
        if not win:
                print(f"警告: '{app_title}' のウィンドウがタイムアウト時間内に見つかりませんでした。")
                continue
        
        try:
            if win.isMinimized:
                win.restore()
            win.activate()
            time.sleep(0.5)
            win.moveTo(app_info["x"], app_info["y"])
            win.resizeTo(app_info["width"], app_info["height"])
            print(f"'{app_title}' を配置しました (x={app_info['x']}, y={app_info['y']})。")
        except Exception as e:
            print(f"エラー: '{app_title}' のウィンドウ操作中に問題が発生しました: {e}")
            continue
        

# 音声認識
def process_audio_command(recognizer, audio):
    global last_verified_time, wake_expiry_time, last_audio_data, feedback_pending, last_recognition_result
    
    # アクティブ判定 (ウェイクタイマー内かチェック)
    if time.time() > wake_expiry_time:
        return

    print("-> 音声入力を処理中...")

    # --- 音声エネルギーチェック（無音/ノイズのみの場合はスキップ） ---
    try:
        raw_data = audio.get_raw_data(convert_rate=16000, convert_width=2)
        audio_np = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0  # 正規化
        rms = np.sqrt(np.mean(audio_np**2))
        
        # エネルギー閾値チェック
        if rms < ENERGY_THRESHOLD:
            print(f"音声エネルギーが低すぎます (RMS={rms:.6f})。処理をスキップします。")
            return
        
        print(f"音声エネルギー検出: RMS={rms:.6f}")
    except Exception as e:
        print(f"音声エネルギーチェックエラー: {e}")
        return

    # --- ノイズ除去処理 ---
    if has_noisereduce and nr is not None:
        try:
            raw_data = audio.get_raw_data(convert_rate=16000, convert_width=2)
            audio_np = np.frombuffer(raw_data, dtype=np.int16)
            reduced_noise_audio = nr.reduce_noise(y=audio_np, sr=16000, stationary=True, prop_decrease=0.9)
            audio = sr.AudioData(reduced_noise_audio.tobytes(), 16000, 2)
            print("ノイズ除去を適用しました。")
        except Exception as e:
            print(f"ノイズ除去に失敗しました: {e}")

    # 強化学習用に保存
    last_audio_data = audio

    # --- 並列処理の準備 ---
    command = None
    is_user = False
    confidence = 0.0
    
    # キャッシュチェック
    use_cache = False
    if time.time() - last_verified_time < VERIFICATION_CACHE_DURATION:
        print("キャッシュされた認証情報を使用します。")
        is_user = True
        confidence = 1.0
        use_cache = True

    # スレッドプールで実行
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_speech = executor.submit(recognizer.recognize_google, audio, language="ja-JP")

        future_speaker = None
        if not use_cache and has_speaker_model:
            future_speaker = executor.submit(speaker_recognizer.recognize, audio)

        # 結果の取得
        try:
            command = future_speech.result()
            print(f"認識されたコマンド: {command}")
        except sr.UnknownValueError:
            pass
        except sr.RequestError as e:
            print(f"Google音声認識サービスに接続できませんでした: {e}")
            return

        if future_speaker:
            try:
                result = future_speaker.result()
                is_user = result.is_registered
                confidence = result.confidence
                if is_user:
                    print(f"話者認識: 登録されたユーザーの声です。 (確信度: {confidence:.2f})")
                    last_verified_time = time.time()
                    last_recognition_result = True
                    feedback_pending = True  # フィードバックを求める
                else:
                    print(f"話者認識: 未登録の声です。 (確信度: {confidence:.2f}) -> 処理をスキップします。")
                    last_recognition_result = False
                    feedback_pending = True  # フィードバックを求める
                    return
            except Exception as e:
                print(f"話者認識エラー: {e}")
                return
        elif not use_cache and has_speaker_model:
             return

    # コマンド処理
    if command:
        if command == "シャットダウン":
            print("シャットダウンコマンドを認識しました。全ウィンドウを閉じてプログラムを終了します。")
            windows = gw.getAllWindows()
            for win in windows:
                try:
                    win.close()
                except Exception as e:
                    print(f"ウィンドウ閉じる際のエラー: {e}")
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
            try:
                global recognition_window
                if 'recognition_window' in globals() and recognition_window is not None:
                    try:
                        recognition_window.destroy()
                    except Exception:
                        pass
            except Exception:
                pass
            import os
            os._exit(0)
        elif command in layouts:
            print(f"'{command}' のレイアウトを適用中...")
            apply_layout(layouts[command])
        else:
            print(f"コマンド '{command}' に対応するレイアウトが見つかりません。")

def main():
    model = YOLO('yolov8n-pose.pt')
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    except Exception:
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)

    is_listening = False
    stop_listening_callback = None
    global recognition_window, feedback_pending
    recognition_window = None

    print("YOLOv8を使用してジェスチャー認識を開始します。")
    print("カメラに向かって手を挙げている間、音声認識が有効になります。")
    print("カメラウィンドウで 'Esc' キーを押すと終了します。")
    print("話者認識後、Y(正解)/N(不正解)でフィードバックできます。")

    frame_count = 0
    raise_history = deque(maxlen=7)
    raise_start_threshold = RAISE_START_THRESHOLD
    raise_stop_threshold = RAISE_STOP_THRESHOLD
    
    global wake_expiry_time
    wake_expiry_time = 0.0

    if has_tk:
        import tkinter as tk

    cam_window_name = 'YOLOv8 Pose Estimation'
    try:
        cv2.namedWindow(cam_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cam_window_name, 500, 500)
    except Exception:
        pass

    try:
        cv2.namedWindow(cam_window_name, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(cam_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        import pygetwindow as gw
        cam_window = gw.getWindowsWithTitle(cam_window_name)
        if cam_window:
            cam_window[0].minimize()
            cam_window[0].restore()
            cam_window[0].lower()
    except Exception:
        pass

    try:
        # Use pyautogui for correct screen dimensions
        screen_width, screen_height = pyautogui.size()
        window_width = 500
        window_height = 500
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        cv2.resizeWindow(cam_window_name, window_width, window_height)
        cv2.moveWindow(cam_window_name, x, y)
    except Exception:
        pass

    try:
        window_width = 800
        window_height = 600
        cv2.resizeWindow(cam_window_name, window_width, window_height)
    except Exception:
        pass

    if has_tk and recognition_window is not None:
        try:
            recognition_window.attributes('-topmost', True)
        except Exception:
            pass

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        results = model(image, stream=False, verbose=False)

        hand_is_raised_frame = False
        for r in results:
            keypoints = r.keypoints.xy
            if keypoints.numel() > 0:
                for person_kps in keypoints:
                    try:
                        nose = person_kps[0]
                        l_sh = person_kps[5]
                        r_sh = person_kps[6]
                        l_wr = person_kps[9]
                        r_wr = person_kps[10]
                    except Exception:
                        continue

                    img_height, img_width = image.shape[:2]
                    def valid(kp):
                        return (kp[0] > 0) and (kp[1] > 0)

                    shoulders = []
                    if valid(l_sh):
                        shoulders.append(l_sh[1])
                    if valid(r_sh):
                        shoulders.append(r_sh[1])
                    if shoulders:
                        shoulder_y = min(shoulders)
                    else:
                        shoulder_y = None

                    nose_y = nose[1] if valid(nose) else None
                    margin = img_height * 0.05

                    left_raised = False
                    right_raised = False
                    if valid(l_wr):
                        if shoulder_y is not None and l_wr[1] < shoulder_y - margin:
                            left_raised = True
                        elif nose_y is not None and l_wr[1] < nose_y + margin:
                            left_raised = True
                    if valid(r_wr):
                        if shoulder_y is not None and r_wr[1] < shoulder_y - margin:
                            right_raised = True
                        elif nose_y is not None and r_wr[1] < nose_y + margin:
                            right_raised = True

                    if left_raised or right_raised:
                        hand_is_raised_frame = True
                        break

            image = r.plot()

        raise_history.append(1 if hand_is_raised_frame else 0)
        avg = sum(raise_history) / len(raise_history)
        if not hasattr(main, "hand_is_raised_state"):
            main.hand_is_raised_state = False
        if not main.hand_is_raised_state and avg >= raise_start_threshold:
            main.hand_is_raised_state = True
        elif main.hand_is_raised_state and avg <= raise_stop_threshold:
            main.hand_is_raised_state = False

        hand_is_raised = main.hand_is_raised_state
        
        current_time = time.time()
        if hand_is_raised:
            wake_expiry_time = current_time + WAKE_DURATION
            
        is_active = current_time < wake_expiry_time
        remaining_time = max(0, int(wake_expiry_time - current_time))

        if has_tk:
            if is_active and recognition_window is None:
                try:
                    recognition_window = tk.Tk()
                    recognition_window.title("認識中")
                    window_width = 500
                    window_height = 500
                    try:
                        screen_width = recognition_window.winfo_screenwidth()
                        x = screen_width - window_width
                        y = 0
                    except:
                        x = 1000
                        y = 0
                    recognition_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
                    recognition_label = tk.Label(recognition_window, text="認識中...", font=("Meiryo", 24))
                    recognition_label.pack(expand=True)
                    recognition_window.attributes("-topmost", True)
                    recognition_window.update()
                except Exception as e:
                    print(f"認識ウィンドウの作成に失敗しました: {e}")
                    recognition_window = None
            elif is_active and recognition_window is not None:
                try:
                    if 'recognition_label' in locals():
                        recognition_label.config(text=f"認識中... ({remaining_time}s)")
                    recognition_window.update()
                except:
                    pass
            elif not is_active and recognition_window is not None:
                try:
                    recognition_window.destroy()
                except Exception:
                    pass
                recognition_window = None

        if not is_listening:
            is_listening = True
            print("\nシステム起動:バックグラウンドリスニングを開始します...")
            # 音声認識の設定（config.yamlから読み込み）
            recognizer.non_speaking_duration = SPEECH_CONFIG.get('non_speaking_duration', 0.2)
            recognizer.pause_threshold = SPEECH_CONFIG.get('pause_threshold', 0.5)
            recognizer.phrase_threshold = SPEECH_CONFIG.get('phrase_threshold', 0.1)
            phrase_time_limit = SPEECH_CONFIG.get('phrase_time_limit', 3)
            stop_listening_callback = recognizer.listen_in_background(
                microphone, process_audio_command, phrase_time_limit=phrase_time_limit
            )

        status_text = ""
        status_color = (0, 0, 0)
        if is_active:
            status_text = f"Active ({remaining_time}s)"
            status_color = (0, 255, 0)
        else:
            status_text = "Standby"
            status_color = (100, 100, 100)
            
        cv2.putText(image, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
        
        # フィードバックプロンプト表示
        if feedback_pending:
            prompt_text = "Was recognition correct?"
            result_text = f"Recognized as: {'USER' if last_recognition_result else 'OTHER'}"
            instruction_text = "Press Y (correct) or N (wrong)"
            
            cv2.putText(image, prompt_text, (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, result_text, (50, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, instruction_text, (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        try:
            cv2.imshow(cam_window_name, image)
        except Exception:
            pass
        if has_tk and recognition_window is not None:
            window_width = 500
            window_height = 500
            try:
                screen_width = recognition_window.winfo_screenwidth()
                x = screen_width - window_width
                y = 0
                recognition_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
            except Exception:
                pass

        key = cv2.waitKey(5) & 0xFF
        if key == 27:
            break
        elif key == ord('y'):
            if feedback_pending and last_audio_data is not None:
                if last_recognition_result:
                    print("フィードバック: 正解 (登録ユーザー) として学習します...")
                    threading.Thread(target=speaker_recognizer.update, args=(last_audio_data, 1)).start()
                else:
                    print("フィードバック: 正解 (未登録ユーザー) として学習します...")
                    threading.Thread(target=speaker_recognizer.update, args=(last_audio_data, 0)).start()

                feedback_pending = False
                cv2.putText(image, "Learning... (Correct)", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(cam_window_name, image)
                cv2.waitKey(1000)
            elif not feedback_pending:
                print("フィードバック待ち状態ではありません。")
        elif key == ord('n'):
            if feedback_pending and last_audio_data is not None:
                if last_recognition_result:
                    print("フィードバック: 不正解 (実際は未登録ユーザー) として学習します...")
                    threading.Thread(target=speaker_recognizer.update, args=(last_audio_data, 0)).start()
                else:
                    print("フィードバック: 不正解 (実際は登録ユーザー) として学習します...")
                    threading.Thread(target=speaker_recognizer.update, args=(last_audio_data, 1)).start()

                feedback_pending = False
                cv2.putText(image, "Learning... (Corrected)", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                cv2.imshow(cam_window_name, image)
                cv2.waitKey(1000)
            elif not feedback_pending:
                print("フィードバック待ち状態ではありません。")

        del results
        del image
        gc.collect()

        frame_count += 1
        if frame_count % 10 == 0:
            gc.collect()

    print("プログラムを終了します。")
    if is_listening and stop_listening_callback:
        stop_listening_callback(wait_for_stop=False)
    cap.release()
    cv2.destroyAllWindows()
    gc.collect()

    gc.collect()

if __name__ == "__main__":
    main()