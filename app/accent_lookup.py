"""Optional accent-number lookup via pyopenjtalk (pip install pyopenjtalk; needs a C++ build toolchain).
Returns None when unavailable. Unverified here: always confirm against OJAD/UniDic."""
import re


def lookup(kana: str):
    try:
        import pyopenjtalk
    except ImportError:
        return None
    types = set()
    for lab in pyopenjtalk.extract_fullcontext(kana):
        m = re.search(r"/F:\d+_(\d+|xx)#", lab)
        if m and m.group(1) != "xx":
            types.add(int(m.group(1)))
    return types.pop() if len(types) == 1 else None
