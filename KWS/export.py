"""导出 ONNX(fp32) 与 int8 权重包，供盒端 onnxruntime / 自研 C 引擎使用。

说明: 当前环境的 onnxruntime.quantization 导入会崩溃(protobuf ABI 问题)，
因此 int8 采用"权重 per-tensor 对称量化 + 反量化系数"的权重包形式输出，
C 引擎按 manifest 加载即可，体积约为 fp32 的 1/4。
"""
import argparse
import json
import os

import numpy as np
import torch

from KWS.task.alarm_kws.config import AUDIO, CKPT_PATH, MODEL, MODEL_VARIANTS, RUN_DIR, VOCAB_PATH
from KWS.net.ctc.model import CTCNet
from KWS.task.alarm_kws.label import load_vocab


def _apply_export(onnx_path, sequence_frames=400, ckpt_path=CKPT_PATH):
    """导出 fp32 ONNX(动态时间轴)，并用 onnxruntime 自检一次。"""
    import onnxruntime as ort

    vocab = load_vocab(VOCAB_PATH)
    state = torch.load(ckpt_path, map_location="cpu")
    arch = state.get("arch", "small")
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch]).eval()
    model.load_state_dict(state["model"])
    dummy = torch.zeros(1, sequence_frames, AUDIO["n_mels"])
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["mel"],
        output_names=["logits"],
        dynamic_axes={
            "mel": {0: "batch", 1: "frames"},
            "logits": {0: "batch", 1: "out_frames"},
        },
        opset_version=13,
    )
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    probe = np.zeros((1, 200, AUDIO["n_mels"]), dtype=np.float32)
    output = session.run(None, {"mel": probe})[0]
    print("[onnx] 自检通过, 输出形状 %s" % (output.shape,))
    return onnx_path


def _apply_pack_int8(output_dir, ckpt_path=CKPT_PATH):
    """逐张量对称量化权重并打包为 bin + json 清单。"""
    vocab = load_vocab(VOCAB_PATH)
    state = torch.load(ckpt_path, map_location="cpu")
    arch = state.get("arch", "small")
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch]).eval()
    model.load_state_dict(state["model"])

    blob_path = os.path.join(output_dir, "kws_ctc_int8.bin")
    manifest = {"units": vocab, "tensors": []}
    offset = 0
    with open(blob_path, "wb") as handle:
        for name, tensor in sorted(model.state_dict().items()):
            if tensor.dim() == 0 or "num_batches_tracked" in name:
                continue
            array = tensor.detach().float().numpy()
            max_abs = float(np.abs(array).max())
            if max_abs < 1e-8 or "running_" in name:
                handle.write(array.astype(np.float32).tobytes())
                manifest["tensors"].append({
                    "name": name, "shape": list(array.shape), "dtype": "fp32",
                    "scale": 1.0, "offset": offset,
                })
                offset += array.nbytes
                continue
            scale = max_abs / 127.0
            quantized = np.clip(np.round(array / scale), -127, 127).astype(np.int8)
            handle.write(quantized.tobytes())
            manifest["tensors"].append({
                "name": name, "shape": list(array.shape), "dtype": "int8",
                "scale": scale, "offset": offset,
            })
            offset += quantized.nbytes
    with open(os.path.join(output_dir, "kws_ctc_int8.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return blob_path


def _report(path, params=None):
    """打印模型体积与参数量。"""
    print("%-28s %8.1f KB" % (os.path.basename(path), os.path.getsize(path) / 1024.0))
    if params is not None:
        print("%-28s %8.1f K" % ("参数量", params / 1000.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=os.path.join(RUN_DIR, "export"))
    parser.add_argument("--ckpt", default=CKPT_PATH)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    vocab = load_vocab(VOCAB_PATH)
    state = torch.load(args.ckpt, map_location="cpu")
    arch = state.get("arch", "small")
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch])
    params = sum(parameter.numel() for parameter in model.parameters())
    fp32_path = os.path.join(args.outdir, "kws_ctc_fp32.onnx")
    _apply_export(fp32_path, ckpt_path=args.ckpt)
    _report(fp32_path, params)
    blob_path = _apply_pack_int8(args.outdir, ckpt_path=args.ckpt)
    _report(blob_path)
    print("[export] arch=%s 输入 [batch, frames, %d], 单元数 %d, 时间下采样 %d"
          % (arch, AUDIO["n_mels"], len(vocab), MODEL["time_stride"]))


if __name__ == "__main__":
    main()
