"""从 ModelScope 高速源下载开源语音/噪声/混响数据，支持断点续传与解压。

用法:
    python download_data.py --keys rir,aishell1_train
    python download_data.py --keys all
"""
import argparse
import os
import subprocess
import sys
import time

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
EXTRACT_DIR = os.path.join(DATA_ROOT, "extracted")

MS_REPO = "https://modelscope.cn/api/v1/datasets/{ns}/{name}/repo?Revision=master&FilePath={path}"

# 每个数据集: 下载地址 / 本地文件名 / 期望字节数 / 解压子目录 / 是否压缩包
DATASETS = {
    "rir": {
        "url": MS_REPO.format(ns="manyeyes", name="rirs_noises", path="rirs_noises.zip"),
        "file": "rirs_noises.zip",
        "size": 1311200000,
        "extract": "rirs_noises",
        "is_archive": True,
    },
    "musan": {
        "url": MS_REPO.format(ns="manyeyes", name="MUSAN", path="raw/musan.tar.gz"),
        "file": "musan.tar.gz",
        "size": 11086114085,
        "extract": "musan",
        "is_archive": True,
    },
    "aishell1_train": {
        "url": MS_REPO.format(
            ns="speech_asr",
            name="speech_asr_aishell1_trainsets",
            path="speech_asr_aishell_trainsets.zip",
        ),
        "file": "speech_asr_aishell_trainsets.zip",
        "size": 13187900000,
        "extract": "aishell1",
        "is_archive": True,
    },
    "aishell1_dev": {
        "url": MS_REPO.format(
            ns="speech_asr",
            name="speech_asr_aishell1_trainsets",
            path="speech_asr_aishell_devsets.zip",
        ),
        "file": "speech_asr_aishell_devsets.zip",
        "size": 1585600000,
        "extract": "aishell1",
        "is_archive": True,
    },
    "aishell1_test": {
        "url": MS_REPO.format(
            ns="speech_asr",
            name="speech_asr_aishell1_trainsets",
            path="speech_asr_aishell_testsets.zip",
        ),
        "file": "speech_asr_aishell_testsets.zip",
        "size": 870200000,
        "extract": "aishell1",
        "is_archive": True,
    },
    "aishell3": {
        "url": MS_REPO.format(ns="speech_tts", name="AISHELL-3", path="aishell3.zip"),
        "file": "aishell3.zip",
        "size": 19103600000,
        "extract": "aishell3",
        "is_archive": True,
    },
    # 负样本: Primewords 中文语料(约 100 h, mp3) 与 KeSpeech 前 3 个分卷(约 570 h, 16k wav)
    # 用于 24h 误唤醒统计与二阶段判别器的真实负样本，覆盖朗读/方言/电话/远场等多种环境。
    "primewords": {
        "url": MS_REPO.format(
            ns="manyeyes",
            name="Primewords-Chinese-Corpus-Set-1",
            path="primewords_md_2018_set1.tar.gz",
        ),
        "file": "primewords_md_2018_set1.tar.gz",
        "size": 9057625192,
        "extract": "primewords",
        "is_archive": True,
    },
    "kespeech": {
        "parts": [
            "KeSpeech.tar.gz.aa",
            "KeSpeech.tar.gz.ab",
            "KeSpeech.tar.gz.ac",
        ],
        "part_size": 18000000000,
        "extract": "kespeech",
        "is_archive": True,
    },
}


def _apply_fetch(url, target, expected_size):
    """用 curl 断点续传下载单个文件，校验大小。"""
    if os.path.exists(target) and os.path.getsize(target) >= expected_size * 0.995:
        print("[skip] 已存在: %s" % target)
        return True
    os.makedirs(RAW_DIR, exist_ok=True)
    cmd = [
        "curl.exe", "-L", "-C", "-", "--retry", "10", "--retry-delay", "3",
        "-o", target, url,
    ]
    print("[download] %s -> %s" % (os.path.basename(target), target), flush=True)
    code = subprocess.call(cmd)
    if code != 0:
        print("[warn] curl 退出码 %d (断点续传可能已结束部分), 校验大小" % code)
    size = os.path.getsize(target) if os.path.exists(target) else 0
    ratio = size / expected_size
    print("[check] %s %.2f GB / %.2f GB (%.1f%%)"
          % (os.path.basename(target), size / 1e9, expected_size / 1e9, ratio * 100))
    return ratio >= 0.995


def _apply_download(item):
    """下载逻辑：单文件，或分卷(.aa/.ab/...)逐卷下载。"""
    if "parts" not in item:
        return _apply_fetch(item["url"], os.path.join(RAW_DIR, item["file"]), item["size"])
    ok = True
    for part in item["parts"]:
        url = MS_REPO.format(ns="pengzhendong", name="KeSpeech", path=part)
        target = os.path.join(RAW_DIR, part)
        if not _apply_fetch(url, target, item["part_size"]):
            ok = False
    return ok


class _ConcatReader:
    """把分卷文件当成单个 gzip 字节流读取，避免二次落盘(节省 50GB 空间)。"""

    def __init__(self, paths):
        self.paths = paths
        self.index = 0
        self.handle = open(paths[0], "rb")

    def read(self, size=-1):
        while True:
            data = self.handle.read(size)
            if data:
                return data
            if self.index + 1 >= len(self.paths):
                return b""
            self.handle.close()
            self.index += 1
            print("[extract] 切换到分卷 %s" % os.path.basename(self.paths[self.index]),
                  flush=True)
            self.handle = open(self.paths[self.index], "rb")

    def close(self):
        self.handle.close()


def _extract_archive(archive, target_dir):
    """解压单文件压缩包(bsdtar 可处理 zip/tar.gz)。"""
    return subprocess.call(["tar", "-xf", archive, "-C", target_dir])


def _extract_split(item, archive, target_dir):
    """流式解压分卷 tar.gz；分卷不足(只下前几卷)时保留已解压部分并给出提示。"""
    import tarfile

    reader = _ConcatReader([os.path.join(RAW_DIR, part) for part in item["parts"]])
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            tar.extractall(target_dir)
    except tarfile.ReadError as error:
        print("[warn] 分卷不完整(%s)，已保留已解压部分：%s" % (error, target_dir))
    finally:
        reader.close()
    for part in item["parts"]:
        os.remove(os.path.join(RAW_DIR, part))
    return 0


def _apply_extract(item):
    """解压到 data/extracted/<extract>，用标记文件避免重复解压。"""
    if not item["is_archive"]:
        return True
    target_dir = os.path.join(EXTRACT_DIR, item["extract"])
    stamp_name = item["parts"][0] if "parts" in item else item["file"]
    stamp = os.path.join(target_dir, ".%s.done" % stamp_name)
    if os.path.exists(stamp):
        print("[skip] 已解压: %s" % target_dir)
        return True
    os.makedirs(target_dir, exist_ok=True)
    print("[extract] %s -> %s (可能需要较长时间)" % (stamp_name, target_dir), flush=True)
    if "parts" in item:
        code = _extract_split(item, archive=None, target_dir=target_dir)
    else:
        code = _extract_archive(os.path.join(RAW_DIR, item["file"]), target_dir)
    if code != 0:
        print("[error] 解压失败: %s" % stamp_name)
        return False
    open(stamp, "w").close()
    return True


def _apply_one(key):
    item = DATASETS[key]
    started = time.time()
    ok = _apply_download(item)
    if not ok:
        print("[fail] 下载不完整: %s" % key)
        return False
    ok = _apply_extract(item)
    print("[done] %s 用时 %.1f 分钟" % (key, (time.time() - started) / 60))
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", default="all", help="逗号分隔, 可选: all 或 %s" % ",".join(DATASETS))
    args = parser.parse_args()
    keys = list(DATASETS) if args.keys == "all" else [k.strip() for k in args.keys.split(",")]
    for key in keys:
        if key not in DATASETS:
            print("[error] 未知数据集: %s" % key)
            sys.exit(1)
        if not _apply_one(key):
            sys.exit(2)


if __name__ == "__main__":
    main()
