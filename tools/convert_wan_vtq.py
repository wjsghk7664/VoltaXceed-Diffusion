#!/usr/bin/env python3
"""Wan 2.1 / 2.2 Video Diffusion (T2V, I2V, TI2V-5B, S2V-14B + Optional Distilled/DMD LoRA)
-> Hybrid VTQ 1.0 (VTQ_T5 5.125 bpw / VTQ_T4 4.125 bpw + FP16/FP32) GGUF v3 Converter for VoltaXceed-Diffusion.

Pipeline:
  1. Streams upstream Hugging Face `Wan 2.1 / 2.2` `.safetensors` single-file, local sharded directory,
     or remote Hugging Face repository shard-by-shard (`--hf-repo`, keeping peak temp disk < 1 shard).
  2. Optionally fuses any PEFT / Diffusers `.safetensors` LoRA adapter (e.g., 4-step DMD / Self-Forcing / Lightning LoRAs
     on `q, k, v, o, ffn.0, ffn.2` and `audio_injector` with `scale = alpha / rank`) in exact FP32 so runtime LoRA overhead is 0.00 ms.
  3. Applies the Hybrid VTQ Precision Policy:
       - 98% large 128-aligned DiT & sequence-injector Linear weights -> Canonical Layer-1 `VTQ_T5` (`5.125 bpw`, ID 69)
         or `VTQ_T4` (`4.125 bpw`, ID 68) via `vtq_enc.dll` / `libvtq_enc.so` (CUDA) or clean-room `vtq_codec.py`.
       - <2% sensitive modulation/AdaLN (`FP32`), 1D norms/biases (`FP32`), AdaIN (`FP16`),
         condition/time/text/patch/head (`FP16`/`FP32`) kept unquantized for zero temporal or color drift.
  4. Emits a 64B-aligned GGUF v3 archive loadable by `vxd` across 1x..4x V100-16GB/32GB NVLink (`TPP-4` & `TP-4`).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
REPO_ROOT = Path(__file__).resolve().parents[2]
VTQ_PY_DIR = REPO_ROOT / "vtq" / "python"
if VTQ_PY_DIR.exists() and str(VTQ_PY_DIR) not in sys.path:
    sys.path.append(str(VTQ_PY_DIR))
import vtq_codec  # type: ignore

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGN = 64

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_VTQ_T4 = vtq_codec.VTQ_T4  # 68
DTYPE_VTQ_T5 = vtq_codec.VTQ_T5  # 69

SENSITIVE_SUBSTRINGS = (
    "modulation",
    "adain",
    "time_embedding",
    "time_projection",
    "text_embedding",
    "casual_audio_encoder",
    "causal_audio_encoder",
    "frame_packer",
    "patch_embedding",
    "cond_encoder",
    "trainable_cond_mask",
    "norm",
)


def prod_shape(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def should_quantize_vtq(name: str, shape: tuple[int, ...], quant_all_fp: bool = False) -> bool:
    if quant_all_fp:
        return False
    if len(shape) != 2:
        return False
    rows, cols = shape
    if rows < 128 or cols < 128 or (rows % 8) != 0 or (cols % 128) != 0:
        return False
    if not name.endswith(".weight"):
        return False
    if name.startswith("head.") or name.startswith("vae.") or name.startswith("encoder.") or name.startswith("decoder."):
        return False
    for sub in SENSITIVE_SUBSTRINGS:
        if sub in name:
            return False
    return name.startswith("blocks.") or name.startswith("audio_injector.injector.")


def should_keep_fp32(name: str, shape: tuple[int, ...]) -> bool:
    numel = prod_shape(shape)
    if len(shape) <= 1 or numel <= 65536:
        if len(shape) <= 1 or "modulation" in name or "norm" in name or "gamma" in name or "bias" in name or "weights" in name:
            return True
    if "modulation" in name or "norm" in name or "gamma" in name:
        return True
    return False


def classify_target_dtype_and_bytes(name: str, shape: tuple[int, ...], vtype: int, fp_only: bool = False) -> tuple[int, int]:
    if should_quantize_vtq(name, shape, quant_all_fp=fp_only):
        nb = (shape[0] * shape[1]) // 128
        return vtype, nb * vtq_codec.BLOCK_BYTES[vtype]
    numel = prod_shape(shape)
    if should_keep_fp32(name, shape):
        return DTYPE_F32, numel * 4
    return DTYPE_F16, numel * 2


class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        self.header = json.loads(bytes(self._mm[8 : 8 + hdr_len]).decode("utf-8"))
        self.data_base = 8 + hdr_len
        self.tensors = {k: v for k, v in self.header.items() if k != "__metadata__"}

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def load_raw_u16_if_bf16(self, name: str) -> np.ndarray | None:
        meta = self.tensors[name]
        if meta["dtype"] != "BF16":
            return None
        shape = tuple(int(x) for x in meta["shape"])
        s, e = meta["data_offsets"]
        raw = memoryview(self._mm)[self.data_base + s : self.data_base + e]
        return np.frombuffer(raw, dtype="<u2").reshape(shape)

    def load_f32(self, name: str) -> np.ndarray:
        meta = self.tensors[name]
        dt = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        s, e = meta["data_offsets"]
        raw = memoryview(self._mm)[self.data_base + s : self.data_base + e]
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")


def write_safetensors(path: Path, arrays_bf16_or_f32: dict[str, tuple[np.ndarray, str]]) -> None:
    header: dict[str, dict] = {}
    payloads: list[bytes] = []
    offset = 0
    for name, (arr, dt) in arrays_bf16_or_f32.items():
        if dt == "BF16":
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            bf16 = ((u32 + rounding) >> 16).astype("<u2")
            raw = bf16.tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


class LoRAMerger:
    """Indexes PEFT / Diffusers LoRA pairs (`lora_A` / `lora_B` or `lora_down` / `lora_up`)."""

    def __init__(self, lora_path: Path | None, rank: int = 128, alpha: float = 64.0):
        self.reader = SafetensorsReader(lora_path) if lora_path else None
        self.default_scale = alpha / float(rank)
        self.pairs: dict[str, tuple[str, str]] = {}
        if self.reader:
            a_keys: dict[str, str] = {}
            b_keys: dict[str, str] = {}
            for k in self.reader.tensors:
                norm = k
                for pref in ("base_model.model.", "diffusion_model.", "transformer."):
                    if norm.startswith(pref):
                        norm = norm[len(pref) :]
                if ".lora_A." in norm:
                    base = norm.split(".lora_A.")[0] + ".weight"
                    a_keys[base] = k
                elif ".lora_down." in norm:
                    base = norm.split(".lora_down.")[0] + ".weight"
                    a_keys[base] = k
                elif ".lora_B." in norm:
                    base = norm.split(".lora_B.")[0] + ".weight"
                    b_keys[base] = k
                elif ".lora_up." in norm:
                    base = norm.split(".lora_up.")[0] + ".weight"
                    b_keys[base] = k
            for base, ak in a_keys.items():
                if base in b_keys:
                    self.pairs[base] = (ak, b_keys[base])

    def close(self) -> None:
        if self.reader:
            self.reader.close()

    def has_lora(self, weight_name: str) -> bool:
        return bool(self.reader and weight_name in self.pairs)

    def apply_if_present(self, weight_name: str, w_f32: np.ndarray, alpha_override: float | None = None) -> tuple[np.ndarray, bool]:
        if not self.reader or weight_name not in self.pairs:
            return w_f32, False
        ak, bk = self.pairs[weight_name]
        la = self.reader.load_f32(ak)
        lb = self.reader.load_f32(bk)
        r = la.shape[0]
        scale = (alpha_override / float(r)) if alpha_override is not None else self.default_scale
        merged = w_f32 + scale * (lb @ la)
        return merged.astype(np.float32, copy=False), True


class VtqEncoderBackend:
    """Uses native CUDA `vtq_enc.dll` / `libvtq_enc.so` when available, otherwise clean-room NumPy `vtq_codec`."""

    def __init__(self, lib_path: str | None = None, gpu_id: int = 0):
        self.lib = None
        self.gpu_id = gpu_id
        self.total_sqnr_weighted = 0.0
        self.total_blocks = 0

        candidates: list[Path] = []
        if lib_path:
            candidates.append(Path(lib_path))
        candidates.extend([
            REPO_ROOT / "vtq" / "build-cuda" / "vtq_enc.dll",
            REPO_ROOT / "vtq" / "build-cuda" / "libvtq_enc.so",
            REPO_ROOT / "vtq" / "build" / "vtq_enc.dll",
            REPO_ROOT / "vtq" / "build" / "libvtq_enc.so",
        ])
        chosen = next((p for p in candidates if p.exists()), None)
        if chosen is not None:
            self.lib = ctypes.CDLL(str(chosen))
            # C signature: int vtq128_encode_f32(int gpu_id, int type, const float* f32_host,
            #                                    int64_t n_blocks, uint8_t* out_host, double* out_sqnr_db)
            sig = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.vtq128_encode_f32.argtypes = sig
            self.lib.vtq128_encode_f32.restype = ctypes.c_int
            self.lib.vtq128_encode_bf16.argtypes = sig
            self.lib.vtq128_encode_bf16.restype = ctypes.c_int
            self.backend_name = f"CUDA ({chosen.name}, gpu={gpu_id})"
        else:
            self.backend_name = "CPU NumPy (vtq_codec.py)"

    def encode_canonical_bf16(self, w_bf16_u16: np.ndarray, vtype: int) -> bytes:
        w_c = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = w_c.shape
        nb = cols // 128
        n_blocks = rows * nb
        bb = vtq_codec.BLOCK_BYTES[vtype]
        if self.lib is not None:
            out = np.empty(n_blocks * bb, dtype=np.uint8)
            sqnr = ctypes.c_double(0.0)
            rc = self.lib.vtq128_encode_bf16(
                ctypes.c_int(self.gpu_id),
                ctypes.c_int(vtype),
                w_c.ctypes.data,
                ctypes.c_int64(n_blocks),
                out.ctypes.data,
                ctypes.byref(sqnr),
            )
            if rc != 0:
                raise RuntimeError(f"vtq128_encode_bf16 failed with rc={rc}")
            self.total_sqnr_weighted += float(sqnr.value) * n_blocks
            self.total_blocks += n_blocks
            return out.tobytes()
        u32 = w_c.astype(np.uint32) << 16
        return self.encode_canonical(u32.view(np.float32), vtype)

    def encode_canonical(self, w_f32: np.ndarray, vtype: int) -> bytes:
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        rows, cols = w_c.shape
        nb = cols // 128
        n_blocks = rows * nb
        bb = vtq_codec.BLOCK_BYTES[vtype]
        if self.lib is not None:
            out = np.empty(n_blocks * bb, dtype=np.uint8)
            sqnr = ctypes.c_double(0.0)
            rc = self.lib.vtq128_encode_f32(
                ctypes.c_int(self.gpu_id),
                ctypes.c_int(vtype),
                w_c.ctypes.data,
                ctypes.c_int64(n_blocks),
                out.ctypes.data,
                ctypes.byref(sqnr),
            )
            if rc != 0:
                raise RuntimeError(f"vtq128_encode_f32 failed with rc={rc}")
            self.total_sqnr_weighted += float(sqnr.value) * n_blocks
            self.total_blocks += n_blocks
            return out.tobytes()
        blob, rec = vtq_codec.encode_canonical_vtq(w_c, vtype)
        err = float(np.sum((w_c - rec) ** 2))
        sig = float(np.sum(w_c ** 2))
        db = 10.0 * np.log10(sig / max(err, 1e-30)) if sig > 1e-30 else 99.0
        self.total_sqnr_weighted += db * n_blocks
        self.total_blocks += n_blocks
        return blob

    @property
    def mean_sqnr_db(self) -> float:
        return (self.total_sqnr_weighted / self.total_blocks) if self.total_blocks > 0 else 0.0


def pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def align_up(v: int, a: int = GGUF_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def build_gguf_header(
    manifest: list[tuple[str, tuple[int, ...], int, int]],
    kv_pairs: dict[str, str],
) -> tuple[bytes, list[int]]:
    """Builds 64B-aligned GGUF v3 header from [(name, shape, dt_id, payload_len), ...]."""
    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(manifest), len(kv_pairs) + 1)
    hdr += pack_gguf_str("general.alignment") + struct.pack("<II", 4, GGUF_ALIGN)
    for k, v in kv_pairs.items():
        hdr += pack_gguf_str(k) + struct.pack("<I", 8) + pack_gguf_str(v)

    rel_offsets: list[int] = []
    cur_rel = 0
    for name, shape, dt_id, nbytes in manifest:
        cur_rel = align_up(cur_rel, GGUF_ALIGN)
        rel_offsets.append(cur_rel)
        cur_rel += nbytes

        hdr += pack_gguf_str(name)
        hdr += struct.pack("<I", len(shape))
        for d in reversed(shape):
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", dt_id, rel_offsets[-1])

    padded_hdr_len = align_up(len(hdr), GGUF_ALIGN)
    hdr += b"\x00" * (padded_hdr_len - len(hdr))
    return bytes(hdr), rel_offsets


def encode_single_tensor(
    reader: SafetensorsReader,
    name: str,
    dt_id: int,
    merger: LoRAMerger,
    encoder: VtqEncoderBackend,
    lora_alpha: float | None,
) -> tuple[bytes, bool]:
    if dt_id in (DTYPE_VTQ_T4, DTYPE_VTQ_T5) and not merger.has_lora(name):
        raw_bf16 = reader.load_raw_u16_if_bf16(name)
        if raw_bf16 is not None:
            return encoder.encode_canonical_bf16(raw_bf16, dt_id), False

    w = reader.load_f32(name)
    w, did_merge = merger.apply_if_present(name, w, alpha_override=lora_alpha)
    if dt_id in (DTYPE_VTQ_T4, DTYPE_VTQ_T5):
        return encoder.encode_canonical(w, dt_id), did_merge
    if dt_id == DTYPE_F32:
        return np.ascontiguousarray(w, dtype="<f4").tobytes(), did_merge
    return np.ascontiguousarray(w, dtype="<f2").tobytes(), did_merge


def fetch_remote_safetensors_header(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "VoltaXceed-Diffusion/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        hdr_len = struct.unpack("<Q", resp.read(8))[0]
    req2 = urllib.request.Request(
        url,
        headers={"Range": f"bytes=8-{8 + hdr_len - 1}", "User-Agent": "VoltaXceed-Diffusion/0.2"},
    )
    with urllib.request.urlopen(req2, timeout=60) as resp2:
        return json.loads(resp2.read().decode("utf-8"))


def download_file_curl(url: str, dst: Path, num_streams: int = 8) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    t0 = time.time()
    curl_bin = "curl.exe" if os.name == "nt" else "curl"

    # Probe exact size via 1-byte Range request
    total_size = 0
    try:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "curl/8.7.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                total_size = int(cr.split("/")[-1].strip())
    except Exception:
        total_size = 0

    if total_size >= 64 * 1024 * 1024 and num_streams > 1:
        print(
            f"  [download {num_streams}x native curl] {dst.name} ({total_size / (1024*1024):.1f} MiB) ...",
            flush=True,
        )
        seg_size = (total_size + num_streams - 1) // num_streams
        seg_files: list[Path] = []
        procs: list[subprocess.Popen] = []
        try:
            for i in range(num_streams):
                s_off = i * seg_size
                if s_off >= total_size:
                    break
                e_off = min(s_off + seg_size - 1, total_size - 1)
                seg_p = dst.parent / f"{dst.name}.seg{i}"
                if seg_p.exists() and seg_p.stat().st_size == (e_off - s_off + 1):
                    seg_files.append(seg_p)
                    continue
                if seg_p.exists():
                    seg_p.unlink()
                seg_files.append(seg_p)
                cmd = [
                    curl_bin, "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "2",
                    "--range", f"{s_off}-{e_off}", "-o", str(seg_p), url,
                ]
                procs.append(subprocess.Popen(cmd))

            while any(p.poll() is None for p in procs):
                time.sleep(4.0)
                cur_bytes = sum(sp.stat().st_size for sp in seg_files if sp.exists())
                el = max(time.time() - t0, 1e-3)
                pct = 100.0 * cur_bytes / total_size
                spd = (cur_bytes / (1024 * 1024)) / el
                print(
                    f"    [{dst.name}] {pct:5.1f}% ({cur_bytes/(1024*1024):.0f}/{total_size/(1024*1024):.0f} MiB) @ {spd:.1f} MiB/s",
                    flush=True,
                )

            failed = [p.returncode for p in procs if p.returncode != 0]
            if failed:
                raise RuntimeError(f"Parallel curl segment failed: {failed}")

            # Fast 16 MiB buffered concatenation on scratch disk
            with open(part, "wb") as out_f:
                for sp in seg_files:
                    with open(sp, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
                    sp.unlink()
            if part.stat().st_size != total_size:
                raise RuntimeError(f"Concatenated size mismatch: {part.stat().st_size} != {total_size}")
            part.replace(dst)
            mb = total_size / (1024 * 1024)
            dt = max(time.time() - t0, 1e-3)
            print(f"  [download] Done {dst.name}: {mb:.1f} MiB in {dt:.1f}s ({mb / dt:.1f} MiB/s)", flush=True)
            return
        except Exception as e:
            print(f"  [download] Parallel curl fallback to single curl ({e})", flush=True)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for sp in seg_files:
                if sp.exists():
                    try:
                        sp.unlink()
                    except OSError:
                        pass

    cmd = [
        curl_bin,
        "-L",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "2",
        "-C",
        "-",
        "-o",
        str(part),
        url,
    ]
    print(f"  [download] {url} -> {dst.name}", flush=True)
    subprocess.run(cmd, check=True)
    part.replace(dst)
    mb = dst.stat().st_size / (1024 * 1024)
    dt = max(time.time() - t0, 1e-3)
    print(f"  [download] Done {dst.name}: {mb:.1f} MiB in {dt:.1f}s ({mb / dt:.1f} MiB/s)", flush=True)


def convert_model(
    src_dir_or_file: Path,
    out_gguf: Path,
    vtype: int = DTYPE_VTQ_T5,
    lora_path: Path | None = None,
    lora_rank: int = 128,
    lora_alpha: float = 64.0,
    lib_path: str | None = None,
    gpu_id: int = 0,
    arch_name: str = "wan2.2_dit",
    fp_only: bool = False,
) -> dict[str, int | float]:
    t0 = time.time()
    readers: list[SafetensorsReader] = []
    tensor_map: dict[str, SafetensorsReader] = {}

    if src_dir_or_file.is_file():
        r = SafetensorsReader(src_dir_or_file)
        readers.append(r)
        for k in r.tensors:
            tensor_map[k] = r
    else:
        idx_file = src_dir_or_file / "diffusion_pytorch_model.safetensors.index.json"
        if idx_file.exists():
            idx = json.loads(idx_file.read_text(encoding="utf-8"))
            by_shard: dict[str, SafetensorsReader] = {}
            for tname, sname in sorted(idx["weight_map"].items()):
                if sname not in by_shard:
                    sr = SafetensorsReader(src_dir_or_file / sname)
                    by_shard[sname] = sr
                    readers.append(sr)
                tensor_map[tname] = by_shard[sname]
        else:
            for sf in sorted(src_dir_or_file.glob("*.safetensors")):
                sr = SafetensorsReader(sf)
                readers.append(sr)
                for k in sr.tensors:
                    tensor_map[k] = sr

    if not tensor_map:
        raise FileNotFoundError(f"No safetensors found in {src_dir_or_file}")

    merger = LoRAMerger(lora_path, rank=lora_rank, alpha=lora_alpha)
    encoder = VtqEncoderBackend(lib_path=lib_path, gpu_id=gpu_id)
    print(f"VTQ Encoder Backend: {encoder.backend_name}", flush=True)

    sorted_names = sorted(tensor_map.keys())
    manifest: list[tuple[str, tuple[int, ...], int, int]] = []
    for name in sorted_names:
        meta = tensor_map[name].tensors[name]
        shape = tuple(int(x) for x in meta["shape"])
        dt_id, nbytes = classify_target_dtype_and_bytes(name, shape, vtype, fp_only=fp_only)
        manifest.append((name, shape, dt_id, nbytes))

    kv_pairs = {
        "general.architecture": arch_name,
        "general.name": out_gguf.stem,
        "vxd.quant_tier": "FP16_FP32" if fp_only else vtq_codec.FORMAT_NAMES[vtype],
        "vxd.lora_premerged": "true" if lora_path else "false",
    }
    hdr, rel_offsets = build_gguf_header(manifest, kv_pairs)

    vtq_count = 0
    lora_merged_count = 0
    vtq_bytes = 0
    fp_bytes = 0

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out_gguf, "wb") as f:
            f.write(hdr)
            written = 0
            for (name, shape, dt_id, expected_bytes), off in zip(manifest, rel_offsets):
                if off > written:
                    f.write(b"\x00" * (off - written))
                    written = off
                payload, did_merge = encode_single_tensor(
                    tensor_map[name], name, dt_id, merger, encoder, lora_alpha
                )
                assert len(payload) == expected_bytes, f"Size mismatch for {name}: {len(payload)} != {expected_bytes}"
                f.write(payload)
                written += len(payload)
                if did_merge:
                    lora_merged_count += 1
                if dt_id in (DTYPE_VTQ_T4, DTYPE_VTQ_T5):
                    vtq_count += 1
                    vtq_bytes += len(payload)
                else:
                    fp_bytes += len(payload)
    finally:
        merger.close()
        for r in readers:
            r.close()

    return {
        "total_tensors": len(manifest),
        "vtq_tensors": vtq_count,
        "lora_merged": lora_merged_count,
        "vtq_bytes": vtq_bytes,
        "fp_bytes": fp_bytes,
        "mean_sqnr_db": encoder.mean_sqnr_db,
        "elapsed_s": time.time() - t0,
    }


def convert_hf_streaming(
    hf_repo: str,
    out_gguf: Path,
    vtype: int = DTYPE_VTQ_T5,
    hf_lora_url_or_path: str | None = None,
    lora_rank: int = 128,
    lora_alpha: float = 64.0,
    lib_path: str | None = None,
    gpu_id: int = 0,
    arch_name: str = "wan2.2_dit",
    tmp_dir: Path | None = None,
    min_free_gib: float = 10.0,
    keep_lora: bool = False,
) -> dict[str, int | float]:
    """Shard-by-shard streaming HuggingFace -> Hybrid VTQ GGUF v3 converter.
    Never holds more than 1 raw safetensors shard on disk at any moment.
    """
    t0 = time.time()
    work_dir = tmp_dir if tmp_dir else (out_gguf.parent / "_tmp_stream")
    work_dir.mkdir(parents=True, exist_ok=True)

    base_url = f"https://huggingface.co/{hf_repo}/resolve/main"
    idx_url = f"{base_url}/diffusion_pytorch_model.safetensors.index.json"
    print(f"[1/4] Fetching shard index from {idx_url} ...", flush=True)
    req = urllib.request.Request(idx_url, headers={"User-Agent": "VoltaXceed-Diffusion/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        idx_data = json.loads(resp.read().decode("utf-8"))

    shards = sorted(set(idx_data["weight_map"].values()))
    print(f"  Found {len(shards)} shards ({len(idx_data['weight_map'])} tensors total).", flush=True)

    # Fetch remote headers of all shards (only ~40 KB each) to precompute exact GGUF v3 layout
    shard_headers: dict[str, dict] = {}
    ordered_records: list[tuple[str, str, tuple[int, ...], int, int, int]] = []
    for sname in shards:
        sh = fetch_remote_safetensors_header(f"{base_url}/{sname}")
        tensors = {k: v for k, v in sh.items() if k != "__metadata__"}
        shard_headers[sname] = tensors
        # Order tensors within each shard sequentially by source data_offsets[0]
        for tname, meta in sorted(tensors.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            shape = tuple(int(x) for x in meta["shape"])
            dt_id, nbytes = classify_target_dtype_and_bytes(tname, shape, vtype, fp_only=False)
            ordered_records.append((sname, tname, shape, dt_id, nbytes, meta["data_offsets"][0]))

    manifest = [(tname, shape, dt_id, nbytes) for (_, tname, shape, dt_id, nbytes, _) in ordered_records]

    # Download or open optional LoRA
    local_lora: Path | None = None
    downloaded_lora = False
    if hf_lora_url_or_path:
        if hf_lora_url_or_path.startswith("http://") or hf_lora_url_or_path.startswith("https://"):
            local_lora = work_dir / Path(hf_lora_url_or_path).name
            if not local_lora.exists():
                download_file_curl(hf_lora_url_or_path, local_lora)
            downloaded_lora = True
        elif Path(hf_lora_url_or_path).exists():
            local_lora = Path(hf_lora_url_or_path)
        else:
            # Treat as "org/repo/filename.safetensors"
            parts = hf_lora_url_or_path.split("/")
            if len(parts) >= 3:
                l_repo = "/".join(parts[:2])
                l_file = "/".join(parts[2:])
                l_url = f"https://huggingface.co/{l_repo}/resolve/main/{l_file}"
                local_lora = work_dir / Path(l_file).name
                if not local_lora.exists():
                    download_file_curl(l_url, local_lora)
                downloaded_lora = True
            else:
                raise FileNotFoundError(f"LoRA path not found: {hf_lora_url_or_path}")

    merger = LoRAMerger(local_lora, rank=lora_rank, alpha=lora_alpha)
    encoder = VtqEncoderBackend(lib_path=lib_path, gpu_id=gpu_id)
    print(f"[2/4] VTQ Encoder: {encoder.backend_name} | Indexed LoRA pairs: {len(merger.pairs)}", flush=True)

    kv_pairs = {
        "general.architecture": arch_name,
        "general.name": out_gguf.stem,
        "vxd.quant_tier": vtq_codec.FORMAT_NAMES[vtype],
        "vxd.lora_premerged": "true" if local_lora else "false",
        "vxd.source_repo": hf_repo,
    }
    hdr, rel_offsets = build_gguf_header(manifest, kv_pairs)
    total_gguf_bytes = len(hdr) + (rel_offsets[-1] + manifest[-1][3] if manifest else 0)
    print(f"[3/4] Writing GGUF v3 header ({len(hdr)} B); target archive size = {total_gguf_bytes / (1024**3):.3f} GiB", flush=True)

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    vtq_count = 0
    lora_merged_count = 0
    vtq_bytes = 0
    fp_bytes = 0

    # Group tensor indices by shard (sequential order preserved!)
    by_shard_indices: dict[str, list[int]] = {s: [] for s in shards}
    for idx_rec, rec in enumerate(ordered_records):
        by_shard_indices[rec[0]].append(idx_rec)

    try:
        with open(out_gguf, "wb") as f:
            f.write(hdr)
            written = 0

            for s_idx, sname in enumerate(shards, start=1):
                free_gib = shutil.disk_usage(out_gguf.parent).free / (1024 ** 3)
                print(f"\n--- Shard {s_idx}/{len(shards)}: {sname} (Free disk: {free_gib:.2f} GiB) ---", flush=True)
                if free_gib < min_free_gib:
                    raise RuntimeError(f"Aborting for disk safety: {free_gib:.2f} GiB free < {min_free_gib:.2f} GiB limit")

                shard_path = work_dir / sname
                if not shard_path.exists():
                    download_file_curl(f"{base_url}/{sname}", shard_path)

                sr = SafetensorsReader(shard_path)
                s_t0 = time.time()
                indices = by_shard_indices[sname]
                try:
                    for k_i, rec_i in enumerate(indices, start=1):
                        _, tname, shape, dt_id, expected_bytes, _ = ordered_records[rec_i]
                        off = rel_offsets[rec_i]
                        if off > written:
                            f.write(b"\x00" * (off - written))
                            written = off
                        payload, did_merge = encode_single_tensor(sr, tname, dt_id, merger, encoder, lora_alpha)
                        if len(payload) != expected_bytes:
                            raise RuntimeError(f"Byte mismatch on {tname}: {len(payload)} != {expected_bytes}")
                        f.write(payload)
                        written += len(payload)
                        if did_merge:
                            lora_merged_count += 1
                        if dt_id in (DTYPE_VTQ_T4, DTYPE_VTQ_T5):
                            vtq_count += 1
                            vtq_bytes += len(payload)
                        else:
                            fp_bytes += len(payload)
                        if (k_i % 50 == 0) or (k_i == len(indices)):
                            el = time.time() - s_t0
                            print(
                                f"  [encode {s_idx}/{len(shards)}] {k_i}/{len(indices)} tensors | "
                                f"VTQ={vtq_count} LoRA={lora_merged_count} MeanSQNR={encoder.mean_sqnr_db:.2f} dB ({el:.1f}s)",
                                flush=True,
                            )
                finally:
                    sr.close()
                    if shard_path.exists():
                        shard_path.unlink()
                        free_after = shutil.disk_usage(out_gguf.parent).free / (1024 ** 3)
                        print(f"  [cleanup] Deleted temp shard {sname} -> Free disk: {free_after:.2f} GiB", flush=True)
            f.flush()
    finally:
        merger.close()
        if downloaded_lora and not keep_lora and local_lora and local_lora.exists():
            local_lora.unlink()
            print(f"  [cleanup] Deleted temp LoRA {local_lora.name}", flush=True)
        try:
            work_dir.rmdir()
        except OSError:
            pass

    return {
        "total_tensors": len(manifest),
        "vtq_tensors": vtq_count,
        "lora_merged": lora_merged_count,
        "vtq_bytes": vtq_bytes,
        "fp_bytes": fp_bytes,
        "mean_sqnr_db": encoder.mean_sqnr_db,
        "elapsed_s": time.time() - t0,
    }


def run_self_test(lib_path: str | None = None) -> int:
    print("Running Wan 2.1/2.2 Optional-LoRA-PreMerge + Hybrid VTQ_T5 GGUF v3 Converter Self-Test...")
    rng = np.random.default_rng(20261213)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        base_sf = tmp_p / "base_wan_dit.safetensors"
        lora_sf = tmp_p / "distill_dmd_lora.safetensors"
        out_gguf = tmp_p / "wan_hybrid_vtq5.gguf"

        w_q = rng.standard_normal((128, 128), dtype=np.float32) * 0.04
        w_ffn = rng.standard_normal((256, 128), dtype=np.float32) * 0.03
        w_mod = rng.standard_normal((1, 6, 128), dtype=np.float32) * 0.02
        w_head = rng.standard_normal((64, 128), dtype=np.float32) * 0.05

        write_safetensors(
            base_sf,
            {
                "blocks.0.self_attn.q.weight": (w_q, "BF16"),
                "blocks.0.ffn.0.weight": (w_ffn, "BF16"),
                "blocks.0.modulation": (w_mod, "F32"),
                "head.head.weight": (w_head, "BF16"),
            },
        )

        la = rng.standard_normal((16, 128), dtype=np.float32) * 0.02
        lb = rng.standard_normal((128, 16), dtype=np.float32) * 0.02
        write_safetensors(
            lora_sf,
            {
                "base_model.model.blocks.0.self_attn.q.lora_A.default.weight": (la, "BF16"),
                "base_model.model.blocks.0.self_attn.q.lora_B.default.weight": (lb, "BF16"),
            },
        )

        stats = convert_model(
            base_sf,
            out_gguf,
            vtype=DTYPE_VTQ_T5,
            lora_path=lora_sf,
            lora_rank=16,
            lora_alpha=8.0,
            lib_path=lib_path,
        )
        print("Conversion stats:", stats)
        assert stats["total_tensors"] == 4
        assert stats["vtq_tensors"] == 2
        assert stats["lora_merged"] == 1
        assert stats["mean_sqnr_db"] > 26.5, f"Mean SQNR too low: {stats['mean_sqnr_db']}"
        assert out_gguf.exists() and out_gguf.stat().st_size > 1024

    print("SELF-TEST PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Wan 2.1 / 2.2 DiT & VAE models (+ optional LoRA) to Hybrid VTQ GGUF v3")
    ap.add_argument("--src", type=Path, default=None, help="Path to local Wan 2.1 / 2.2 directory or .safetensors file")
    ap.add_argument("--hf-repo", type=str, default=None, help="Remote HuggingFace repo ID for shard-by-shard streaming conversion")
    ap.add_argument("--vae-url", type=str, default=None, help="Download and convert a single-file Wan 2.1 VAE .safetensors URL to FP16/FP32 GGUF")
    ap.add_argument("--lora", type=str, default=None, help="Optional local path, URL, or org/repo/file.safetensors LoRA to fuse in FP32")
    ap.add_argument("--lora-rank", type=int, default=128)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--arch", type=str, default="wan2.2_dit", help="GGUF general.architecture metadata string")
    ap.add_argument("--out", type=Path, help="Output Hybrid VTQ GGUF v3 path")
    ap.add_argument("--tier", choices=["5.1bpw", "4.1bpw", "fp16"], default="5.1bpw")
    ap.add_argument("--lib", type=str, default=None, help="Optional vtq_enc.dll / libvtq_enc.so path for CUDA encoding")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tmp-dir", type=Path, default=None, help="Optional scratch directory on high-capacity disk for temporary shards")
    ap.add_argument("--keep-lora", action="store_true", help="Keep downloaded LoRA file after streaming conversion")
    ap.add_argument("--self-test", action="store_true", help="Run built-in end-to-end LoRA+VTQ5 self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(lib_path=args.lib)
    if not args.out or (not args.src and not args.hf_repo and not args.vae_url):
        ap.error("--out and one of (--src, --hf-repo, --vae-url) are required unless --self-test is specified")

    fp_only = args.tier == "fp16"
    vtype = DTYPE_VTQ_T4 if args.tier == "4.1bpw" else DTYPE_VTQ_T5

    if args.vae_url:
        tmp_sf = (args.tmp_dir if args.tmp_dir else args.out.parent) / "_tmp_wan21_vae.safetensors"
        download_file_curl(args.vae_url, tmp_sf)
        try:
            stats = convert_model(tmp_sf, args.out, vtype=vtype, lib_path=args.lib, gpu_id=args.gpu, arch_name="wan2.1_vae", fp_only=True)
        finally:
            if tmp_sf.exists():
                tmp_sf.unlink()
    elif args.hf_repo:
        stats = convert_hf_streaming(
            hf_repo=args.hf_repo,
            out_gguf=args.out,
            vtype=vtype,
            hf_lora_url_or_path=args.lora,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lib_path=args.lib,
            gpu_id=args.gpu,
            arch_name=args.arch,
            tmp_dir=args.tmp_dir,
            keep_lora=args.keep_lora,
        )
    else:
        lora_p = Path(args.lora) if args.lora else None
        stats = convert_model(
            args.src,
            args.out,
            vtype=vtype,
            lora_path=lora_p,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lib_path=args.lib,
            gpu_id=args.gpu,
            arch_name=args.arch,
            fp_only=fp_only,
        )
    print(
        f"[4/4] Done in {stats['elapsed_s']:.1f}s: {stats['total_tensors']} tensors "
        f"({stats['vtq_tensors']} VTQ={stats['vtq_bytes']/1e9:.2f} GB @ {stats['mean_sqnr_db']:.2f} dB, "
        f"Sensitive FP={stats['fp_bytes']/1e9:.2f} GB, {stats['lora_merged']} LoRAs pre-merged) -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
