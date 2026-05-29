'''
Module "quick_draw_utils.py"
Description:
    модуль содержит готовые функции для загрузки данных из набора Quick, Draw! в формате .npy
'''

import numpy as np
import math
from pathlib import Path

#---------------------------------------------------------------------------#
def load_quickdraw_npys(data_dir: Path, classes=None, max_per_class=None):
    """
    Загружает per-class .npy файлы из data_dir и возвращает объединённые X, y и список имён классов.

    Args:
        data_dir (Path): директория с файлами формата CLASS.npy.
        classes (list[str] | None): опциональный список имён файлов для загрузки.
            Если None — загружаются все найденные .npy в каталоге.
        max_per_class (int | None): если задано, берётся не более этого числа примеров из каждого файла.

    Returns:
        X (np.ndarray, dtype=uint8): объединённый массив изображений формы (N_total, H, W).
        y (np.ndarray, dtype=int64): вектор меток длины N_total, метки - индексы файлов в порядке files.
        class_names (list[str]): список имён классов (без .npy), порядок соответствует меткам.


    """
    data_dir = Path(data_dir)
    files = sorted([p for p in data_dir.glob('*.npy')])
    
    if classes is not None:
        files = [data_dir/f'{c}.npy' for c in classes]
    
    X_list = []
    y_list = []
    class_names = []
    
    # Для каждого файла загружаем массив
    for idx, f in enumerate(files):
        if not f.exists():
            print('Warning: missing', f)
            continue
        # Загружаем массив
        arr = np.load(f)
        # Преобразуем в (N,H,W)
        N, D = arr.shape
        s = int(math.isqrt(D))
        arr = arr.reshape((N, s, s))
        n = arr.shape[0]
        
        if max_per_class is not None:         # max_per_class обрезает количество
            arr = arr[:max_per_class]
            n = arr.shape[0]
        X_list.append(arr.astype(np.uint8))
        y_list.append(np.full(n, idx, dtype=np.int64))
        class_names.append(f.stem)
    
    if len(X_list) == 0:
        return np.zeros((0,32,32), dtype=np.uint8), np.array([], dtype=np.int64), []
    
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm], class_names
#============================================================================#