from pathlib import Path

def rename_files_sequential(target_folder_path):
    # パスオブジェクトを作成
    p = Path(target_folder_path)
    
    # フォルダが存在するか確認
    if not p.exists():
        print("指定されたフォルダが見つかりません。")
        return

    # ファイルリストを取得し、名前順にソートする
    # ソートしないと、どのファイルが「1」になるかランダムになる可能性があります
    files = sorted([f for f in p.iterdir() if f.is_file()])

    print(f"{len(files)}個のファイルを検出しました。リネームを開始します...")

    # enumerateを使って1からカウントアップ
    for i, file_path in enumerate(files, start=1):
        # 新しいファイル名を作成 (例: "1" + ".jpg")
        # suffixプロパティで元の拡張子(.jpgなど)を維持します
        new_name = f"{i}{file_path.suffix}"
        
        # 新しいパスを作成
        new_path = p / new_name

        # リネーム実行
        try:
            file_path.rename(new_path)
            print(f"Renamed: {file_path.name} -> {new_name}")
        except Exception as e:
            print(f"Error renaming {file_path.name}: {e}")

    print("完了しました。")

# --- 実行部分 ---
# ここに対象のフォルダパスを入力してください
# Windowsの場合の例: r"C:\Users\Name\Pictures\TargetFolder"
# Mac/Linuxの場合の例: "/Users/Name/Pictures/TargetFolder"
target_dir = r"C:\newpython\test"

rename_files_sequential(target_dir)