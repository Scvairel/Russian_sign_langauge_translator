import os
import pickle
import shutil
import sys

# ============================================================
#  ФАЙЛЫ (как в please.py)
# ============================================================
STATIC_DATA = "russian_signs_data.pkl"
DYNAMIC_DATA = "dynamic_signs_data.pkl"
NEW_DATA = "all_signs_data.pkl"
NEW_MODEL = "all_signs_model.pkl"

DYNAMIC_SET = {"Д", "Ё", "З", "Й", "Ц", "Щ", "Ъ", "Ь"}
ALL_LETTERS = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def load_pkl(path):
    if not os.path.exists(path):
        print(f"  ⚠ {path} не найден — пропускаю")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(path, obj):
    # резервная копия
    if os.path.exists(path):
        bak = path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
            print(f"  💾 Резервная копия: {bak}")
        else:
            print(f"  ℹ Резервная копия уже существует: {bak}")
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  ✅ Сохранено: {path}")


def filter_dataset(saved, letters_to_remove):
    """Возвращает (новый_dict, удалено_шт)"""
    if saved is None:
        return None, 0
    data = saved.get("data", [])
    labels = saved.get("labels", [])

    kept_data, kept_labels = [], []
    removed = 0
    for item, lbl in zip(data, labels):
        if lbl in letters_to_remove:
            removed += 1
        else:
            kept_data.append(item)
            kept_labels.append(lbl)

    return {"data": kept_data, "labels": kept_labels}, removed


def print_stats(name, saved):
    if saved is None:
        print(f"  {name}: файла нет")
        return
    labels = saved.get("labels", [])
    from collections import Counter
    cnt = Counter(labels)
    print(f"  {name}: всего {len(labels)} примеров, букв: {len(cnt)}")
    if cnt:
        line = ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items()))
        print(f"     {line}")


def main():
    print("=" * 60)
    print("  ОЧИСТКА ДАТАСЕТОВ РЖЯ")
    print("=" * 60)

    print("\nДоступные файлы:")
    for p in (NEW_DATA, STATIC_DATA, DYNAMIC_DATA, NEW_MODEL):
        print(f"  {'✔' if os.path.exists(p) else '✘'} {p}")

    # ---- ввод букв ----
    raw = input(
        "\nВведи буквы для удаления (через пробел или запятую, "
        "например: Д Ё З  или  Д,Ё,З): "
    ).strip()
    if not raw:
        print("Ничего не введено — выход.")
        return

    # нормализуем разделители
    raw = raw.replace(",", " ").replace(";", " ")
    letters = [ch.strip().upper() for ch in raw.split() if ch.strip()]
    if not letters:
        print("Нет букв — выход.")
        return

    unknown = [l for l in letters if l not in ALL_LETTERS]
    if unknown:
        print(f"⚠ Неизвестные буквы (игнорирую): {unknown}")
        letters = [l for l in letters if l in ALL_LETTERS]
    if not letters:
        print("Нет валидных букв — выход.")
        return

    letters_to_remove = set(letters)
    print(f"\nБудут удалены буквы: {sorted(letters_to_remove)}")

    # ---- подтверждение ----
    ans = input("Продолжить? [y/N]: ").strip().lower()
    if ans not in ("y", "yes", "д", "да"):
        print("Отменено.")
        return

    # ---- показываем статистику ДО ----
    print("\n--- ДО очистки ---")
    all_saved = load_pkl(NEW_DATA)
    static_saved = load_pkl(STATIC_DATA)
    dynamic_saved = load_pkl(DYNAMIC_DATA)

    print_stats(NEW_DATA, all_saved)
    print_stats(STATIC_DATA, static_saved)
    print_stats(DYNAMIC_DATA, dynamic_saved)

    # ---- очистка ----
    print("\n--- Очистка ---")

    # 1) all_signs_data.pkl
    if all_saved is not None:
        new_all, rem = filter_dataset(all_saved, letters_to_remove)
        print(f"  {NEW_DATA}: удалено {rem} примеров")
        save_pkl(NEW_DATA, new_all)

    # 2) исходники (чистим тоже, чтобы при миграции не вернулись)
    if static_saved is not None:
        new_static, rem = filter_dataset(static_saved, letters_to_remove)
        print(f"  {STATIC_DATA}: удалено {rem} примеров")
        save_pkl(STATIC_DATA, new_static)

    if dynamic_saved is not None:
        new_dyn, rem = filter_dataset(dynamic_saved, letters_to_remove)
        print(f"  {DYNAMIC_DATA}: удалено {rem} примеров")
        save_pkl(DYNAMIC_DATA, new_dyn)

    # 3) модель — удаляем, чтобы не предсказывала удалённые буквы
    if os.path.exists(NEW_MODEL):
        bak = NEW_MODEL + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(NEW_MODEL, bak)
            print(f"  💾 Резервная копия модели: {bak}")
        os.remove(NEW_MODEL)
        print(f"  🗑 Модель {NEW_MODEL} удалена (переобучи в режиме 2).")

    # если есть dynamic_signs_model.pkl — тоже удаляем
    for extra_model in ("dynamic_signs_model.pkl",):
        if os.path.exists(extra_model):
            bak = extra_model + ".bak"
            if not os.path.exists(bak):
                shutil.copy2(extra_model, bak)
                print(f"  💾 Резервная копия модели: {bak}")
            os.remove(extra_model)
            print(f"  🗑 Модель {extra_model} удалена.")

    # ---- статистика ПОСЛЕ ----
    print("\n--- ПОСЛЕ очистки ---")
    print_stats(NEW_DATA, load_pkl(NEW_DATA))
    print_stats(STATIC_DATA, load_pkl(STATIC_DATA))
    print_stats(DYNAMIC_DATA, load_pkl(DYNAMIC_DATA))

    print("\nГотово. Запусти please.py, зайди в режим «Обучение» (2) "
          "и нажми ENTER, чтобы пересобрать модель.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПрервано пользователем.")
        sys.exit(1)