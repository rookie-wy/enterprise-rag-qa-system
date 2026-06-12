# utils.py
import hashlib
import pickle

def compute_md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()

def safe_pickle_load(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except:
        return None

def safe_pickle_dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)