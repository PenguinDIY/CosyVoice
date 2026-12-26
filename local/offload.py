# -*- coding: utf-8 -*-
"""CosyVoice 模型显存/内存换出（offload）管理。

模型（llm / flow / hift）、前端 spk2info 里的张量以及 speech tokenizer 的
onnxruntime CUDA 会话默认常驻显存。打游戏时这些显存会被白白占着，因此这里
提供一套换出机制：

* 空闲超过 ``idle_seconds`` 后，自动把模型与相关张量搬到 CPU 并释放显存（默认 0，即关闭空闲自动换出）；
* 下一次合成请求到来时，自动搬回 GPU，请求结束后继续按空闲时间换出；
* 检测到 Windows 全屏游戏时立即换出，并在游戏结束前拒绝加载（可通过参数关闭）；
* 提供手动换出/加载接口，WebUI 与 HTTP API 都能使用。

换出后权重仍在主机内存里，所以重新加载只是 H2D 拷贝，不需要重新读盘。
本模块不修改 ``cosyvoice/`` 推理内核，只通过包装 ``AutoModel`` 实例的方法接入。
"""
from __future__ import annotations

import ctypes
import gc
import logging
import os
import subprocess
import threading
import time
import weakref
from contextlib import nullcontext
from datetime import datetime

import onnxruntime
import torch

logger = logging.getLogger(__name__)

# 推理主干模块
_MODEL_MODULES = ("llm", "flow", "hift")
# 换出前需要清掉的推理会话缓存（正常结束后本来也会清，这里兜底处理异常中断）
_CACHE_DICTS = (
    "tts_speech_token_dict",
    "llm_end_dict",
    "mel_overlap_dict",
    "flow_cache_dict",
    "hift_cache_dict",
)
# 通过包装这些方法，保证任何推理入口都会先加载模型并占用活动计数
_WRAPPED_METHODS = (
    "inference_sft",
    "inference_zero_shot",
    "inference_cross_lingual",
    "inference_instruct",
    "inference_instruct2",
    "inference_vc",
    "add_zero_shot_spk",
)
# speech tokenizer 的文件名随 CosyVoice 代次变化
_TOKENIZER_FILES = (
    "speech_tokenizer_v3.onnx",
    "speech_tokenizer_v2.onnx",
    "speech_tokenizer_v1.onnx",
)

# 全屏但不是游戏的应用：命中这些进程时不触发“游戏保护”
_FULLSCREEN_EXCLUDE = {
    "explorer.exe", "python.exe", "pythonw.exe", "node.exe", "powershell.exe",
    "pwsh.exe", "cmd.exe", "conhost.exe", "windowsterminal.exe", "wt.exe",
    "code.exe", "code - insiders.exe", "cursor.exe", "idea64.exe", "pycharm64.exe",
    "devenv.exe", "sublime_text.exe", "notepad++.exe", "notepad.exe",
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe",
    "vivaldi.exe", "iexplore.exe", "arc.exe",
    "vlc.exe", "mpv.exe", "potplayermini64.exe", "potplayermini.exe", "wmplayer.exe",
    "musicbee.exe", "foobar2000.exe", "obs64.exe", "obs32.exe",
    "powerpnt.exe", "winword.exe", "excel.exe", "acrord32.exe", "sumatrapdf.exe",
    "discord.exe", "slack.exe", "teams.exe", "ms-teams.exe", "zoom.exe",
    "spotify.exe", "telegram.exe", "applicationframehost.exe", "lockapp.exe",
    "searchapp.exe", "textinputhost.exe", "shellexperiencehost.exe",
    "startmenuexperiencehost.exe", "taskmgr.exe",
}


class OffloadError(RuntimeError):
    """换出/加载过程中的可预期错误。"""


class ModelPausedError(OffloadError):
    """检测到游戏占显存，当前拒绝加载模型。"""


class ModelBusyError(OffloadError):
    """还有合成请求在运行，暂时不能换出。"""


# ---------------------------------------------------------------------------
# Windows 全屏游戏检测
# ---------------------------------------------------------------------------
_WIN = None


def _init_win():
    """延迟初始化 Win32 绑定，非 Windows 直接返回 None。"""
    global _WIN
    if _WIN is not None:
        return _WIN
    if os.name != "nt":
        _WIN = False
        return _WIN

    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", RECT),
            ("rcWork", RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    _WIN = {
        "user32": user32,
        "kernel32": kernel32,
        "RECT": RECT,
        "MONITORINFO": MONITORINFO,
        "wintypes": wintypes,
    }
    return _WIN


def _process_name(pid):
    win = _init_win()
    if not win or pid <= 0:
        return ""
    kernel32 = win["kernel32"]
    wintypes = win["wintypes"]
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return ""
        return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)


def detect_fullscreen_game():
    """返回当前前台全屏窗口对应的进程名；没有检测到则返回 None。"""
    win = _init_win()
    if not win:
        return None
    try:
        user32 = win["user32"]
        wintypes = win["wintypes"]
        RECT = win["RECT"]
        MONITORINFO = win["MONITORINFO"]

        hwnd = user32.GetForegroundWindow()
        if not hwnd or user32.IsIconic(hwnd):
            return None
        rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if not monitor:
            return None
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return None
        mon = info.rcMonitor
        # 覆盖整个显示器（允许 1px 误差）才视为全屏，普通最大化窗口露出任务栏，不会命中
        if (rect.left > mon.left + 1 or rect.top > mon.top + 1
                or rect.right < mon.right - 1 or rect.bottom < mon.bottom - 1):
            return None
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        name = _process_name(pid.value)
        if not name or name.lower() in _FULLSCREEN_EXCLUDE:
            return None
        return name
    except Exception:                                             # noqa: BLE001
        logger.debug("fullscreen game detection failed", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# 张量搬运
# ---------------------------------------------------------------------------
def _move_value(value, device):
    """递归把容器里的 torch.Tensor 搬到 target device，其它对象原样返回。"""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    return value


def _vram_mb():
    """PyTorch 当前已分配显存（MB）。"""
    try:
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
    except Exception:                                             # noqa: BLE001
        pass
    return 0.0


def _process_vram_mb(pid=None):
    """通过 nvidia-smi 查询本进程实际占用的显存（MB），失败返回 None。"""
    pid = os.getpid() if pid is None else int(pid)
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    total = 0.0
    matched = False
    known = False
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        if int(parts[0]) != pid:
            continue
        matched = True
        try:
            total += float(parts[1])
            known = True
        except ValueError:
            # WDDM 驱动下 nvidia-smi 对部分显卡返回 [N/A]，按未知处理
            continue
    if matched and not known:
        return None
    return round(total, 1)


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 管理器
# ---------------------------------------------------------------------------
class OffloadManager:
    """管理 CosyVoice 的显存常驻/换出状态。"""

    def __init__(self,
                 cosyvoice,
                 idle_seconds=0.0,
                 avoid_gaming=True,
                 poll_seconds=2.0,
                 log=None):
        self.cosyvoice = cosyvoice
        self.inner = getattr(cosyvoice, "model", cosyvoice)
        self.frontend = getattr(cosyvoice, "frontend", None)
        self.model_dir = str(getattr(cosyvoice, "model_dir", "") or "")
        self.idle_seconds = max(0.0, float(idle_seconds))
        self.avoid_gaming = bool(avoid_gaming)
        self.poll_seconds = max(0.5, float(poll_seconds))
        self.log = log or logger
        self._log = log or logger

        # _transition_lock 只串行化“加载/换出/请求准入”，不保护长时间推理
        self._transition_lock = threading.RLock()
        self._active_lock = threading.Lock()
        self._active_tokens = set()
        self._next_token = 0
        self._last_used = time.monotonic()
        self._game_process = None
        self._vram_sample = None
        self._vram_sample_at = 0.0

        self._state = "loaded" if self._is_on_cuda() else "offloaded"
        self._loaded = self._is_on_cuda()
        self._tokenizer_path = self._find_tokenizer_path()
        self._last_loaded_at = None
        self._last_offloaded_at = None
        self._last_reason = "startup"
        self._wrappers = {}

        self._install_wrappers()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._monitor_loop,
                                        name="cosyvoice-offload", daemon=True)
        self._thread.start()
        self._log.info(
            "offload: idle=%s, gaming_guard=%s, state=%s",
            "%.0fs" % self.idle_seconds if self.idle_seconds > 0 else "disabled",
            self.avoid_gaming, self._state)

    # -- 基本信息 ---------------------------------------------------------
    def _is_on_cuda(self):
        return getattr(self.inner, "device", torch.device("cpu")).type == "cuda"

    def _find_tokenizer_path(self):
        for name in _TOKENIZER_FILES:
            if self.model_dir:
                path = os.path.join(self.model_dir, name)
                if os.path.isfile(path):
                    return path
        if self.model_dir:
            try:
                for name in os.listdir(self.model_dir):
                    lower = name.lower()
                    if lower.startswith("speech_tokenizer") and lower.endswith(".onnx"):
                        return os.path.join(self.model_dir, name)
            except OSError:
                pass
        return ""

    def is_loaded(self):
        return self._loaded

    def is_paused(self):
        with self._active_lock:
            return bool(self._game_process) and self.avoid_gaming

    def active_requests(self):
        with self._active_lock:
            return len(self._active_tokens)

    # -- 状态 -------------------------------------------------------------
    def status(self):
        now = time.monotonic()
        with self._active_lock:
            active = len(self._active_tokens)
            idle = max(0.0, now - self._last_used)
            game = self._game_process if self.avoid_gaming else None
        return {
            "enabled": True,
            "state": self._state,
            "loaded": bool(self._loaded),
            "device": "cuda" if self._loaded else "cpu",
            "active_requests": active,
            "idle_seconds": round(idle, 1),
            "idle_timeout_seconds": self.idle_seconds,
            "auto_offload": self.idle_seconds > 0,
            "gaming_guard": bool(self.avoid_gaming),
            "game_process": game,
            "paused": bool(game),
            "last_loaded_at": self._last_loaded_at,
            "last_offloaded_at": self._last_offloaded_at,
            "last_reason": self._last_reason,
            "torch_vram_allocated_mb": _vram_mb(),
            "process_vram_mb": self._vram_sample,
            "tokenizer_path": self._tokenizer_path,
        }

    def status_text(self):
        st = self.status()
        labels = {
            "loaded": "已加载到显存",
            "offloaded": "已换出到内存",
            "loading": "正在加载到显存…",
            "offloading": "正在释放显存…",
            "error": "换出失败",
        }
        lines = [
            "**显存状态：%s**（%s）" % (labels.get(st["state"], st["state"]), st["device"]),
            "- 空闲 %.0f 秒，自动换出阈值 %s" % (
                st["idle_seconds"],
                "%.0fs" % st["idle_timeout_seconds"] if st["auto_offload"] else "已关闭",
            ),
            "- 进行中的合成请求：%d" % st["active_requests"],
        ]
        if st["gaming_guard"]:
            lines.append("- 游戏保护：%s" % (
                "检测到 `%s`，已暂停加载" % st["game_process"] if st["paused"] else "开启"))
        else:
            lines.append("- 游戏保护：关闭")
        if st["process_vram_mb"] is not None:
            lines.append("- 本进程显存占用：约 %.0f MB（PyTorch 已分配 %.0f MB）" % (
                st["process_vram_mb"], st["torch_vram_allocated_mb"]))
        else:
            lines.append("- PyTorch 已分配显存：约 %.0f MB" % st["torch_vram_allocated_mb"])
        if st["last_loaded_at"]:
            lines.append("- 上次加载：%s" % st["last_loaded_at"])
        if st["last_offloaded_at"]:
            lines.append("- 上次换出：%s" % st["last_offloaded_at"])
        return "\n".join(lines)

    # -- 请求准入 / 活动计数 ----------------------------------------------
    def _refresh_game_locked(self):
        if not self.avoid_gaming or not torch.cuda.is_available():
            with self._active_lock:
                self._game_process = None
            return None
        game = detect_fullscreen_game()
        with self._active_lock:
            self._game_process = game
        return game

    def prepare(self, force=False):
        """确保模型可用于推理；游戏保护生效时抛 ModelPausedError。"""
        with self._transition_lock:
            game = None if force else self._refresh_game_locked()
            if game:
                if self._loaded and not self.active_requests():
                    self._offload_locked("gaming:%s" % game)
                raise ModelPausedError(
                    "检测到全屏应用 %s，已暂停加载 CosyVoice 以避免抢占显卡；"
                    "退出游戏后会恢复，或关闭游戏保护/使用 force 继续。" % game)
            self._load_locked("request")

    def _admit(self, force=False):
        # prepare 与活动计数必须处于同一把锁内，否则定时器可能在两者之间把
        # 刚加载好的模型又换出，导致推理在 CPU 上执行。
        with self._transition_lock:
            self.prepare(force=force)
            with self._active_lock:
                self._next_token += 1
                token = self._next_token
                self._active_tokens.add(token)
                self._last_used = time.monotonic()
        return token

    def _release(self, token):
        with self._active_lock:
            self._active_tokens.discard(token)
            self._last_used = time.monotonic()

    # -- 手动操作 ---------------------------------------------------------
    def load(self, force=False):
        with self._transition_lock:
            if not force:
                game = self._refresh_game_locked()
                if game:
                    raise ModelPausedError(
                        "检测到全屏应用 %s，已暂停加载 CosyVoice；使用 force 可强制加载。" % game)
            return self._load_locked("manual")

    def offload(self, wait=True, timeout=30.0):
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if not wait:
                break
            if not self.active_requests():
                break
            if time.monotonic() >= deadline:
                raise ModelBusyError(
                    "仍有 %d 个合成请求在运行，无法立即换出；请稍后重试。"
                    % self.active_requests())
            time.sleep(0.05)
        with self._transition_lock:
            if self.active_requests():
                raise ModelBusyError("仍有合成请求在运行，无法换出。")
            return self._offload_locked("manual")

    # -- 实际搬运 ---------------------------------------------------------
    def _load_locked(self, reason):
        if self._loaded:
            return False
        if not torch.cuda.is_available():
            self._state = "offloaded"
            self._last_reason = "cuda-unavailable"
            return False
        self._state = "loading"
        try:
            self._to_cuda()
        except Exception as exc:                                   # noqa: BLE001
            self._log.exception("offload: load to GPU failed: %s", exc)
            try:
                self._to_cpu()
            except Exception:                                      # noqa: BLE001
                self._log.exception("offload: rollback to CPU failed")
            self._state = "offloaded"
            self._loaded = False
            self._last_reason = "load-failed"
            raise OffloadError("加载模型到显存失败：%s" % exc) from exc
        self._loaded = True
        self._state = "loaded"
        self._last_loaded_at = _now_iso()
        self._last_reason = reason
        with self._active_lock:
            self._last_used = time.monotonic()
        self._log.info("offload: loaded to GPU (%s), allocated=%.0f MB", reason, _vram_mb())
        return True

    def _offload_locked(self, reason):
        if not self._loaded and self._state == "offloaded":
            return False
        self._state = "offloading"
        try:
            self._to_cpu()
        except Exception as exc:                                   # noqa: BLE001
            self._log.exception("offload: move to CPU failed: %s", exc)
            self._state = "loaded" if self._is_on_cuda() else "error"
            self._last_reason = "offload-failed"
            raise OffloadError("换出模型到内存失败：%s" % exc) from exc
        self._loaded = False
        self._state = "offloaded"
        self._last_offloaded_at = _now_iso()
        self._last_reason = reason
        self._log.info("offload: moved to RAM (%s), allocated=%.0f MB", reason, _vram_mb())
        return True

    def _clear_sessions(self):
        for attr in _CACHE_DICTS:
            value = getattr(self.inner, attr, None)
            if isinstance(value, dict):
                value.clear()

    def _to_cpu(self):
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:                                      # noqa: BLE001
                pass
        self._clear_sessions()
        # Captured kernels refer to the old weight addresses; recapture lazily
        # after reload rather than replaying against stale CUDA pointers.
        graph_pool = getattr(getattr(self.inner, 'llm', None), 'decode_graph', None)
        if graph_pool is not None:
            graph_pool.clear()
        for name in _MODEL_MODULES:
            module = getattr(self.inner, name, None)
            if module is not None:
                module.to("cpu")
        device = torch.device("cpu")
        self.inner.device = device
        if self.frontend is not None:
            self.frontend.device = device
            spk2info = getattr(self.frontend, "spk2info", None)
            if spk2info is not None:
                self.frontend.spk2info = _move_value(spk2info, device)
            # 丢弃 speech tokenizer 的 CUDA ORT 会话；它本身也占显存
            self.frontend.speech_tokenizer_session = None
        if hasattr(self.inner, "llm_context"):
            self.inner.llm_context = nullcontext()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:                                      # noqa: BLE001
                pass
        self._sample_vram(force=True)

    def _to_cuda(self):
        device = torch.device("cuda")
        for name in _MODEL_MODULES:
            module = getattr(self.inner, name, None)
            if module is not None:
                module.to(device)
        self.inner.device = device
        if self.frontend is not None:
            self.frontend.device = device
            spk2info = getattr(self.frontend, "spk2info", None)
            if spk2info is not None:
                self.frontend.spk2info = _move_value(spk2info, device)
            self._restore_tokenizer_session()
        if hasattr(self.inner, "llm_context"):
            self.inner.llm_context = torch.cuda.stream(torch.cuda.Stream(device))
        torch.cuda.synchronize()
        self._sample_vram(force=True)

    def _restore_tokenizer_session(self):
        if not self._tokenizer_path or not os.path.isfile(self._tokenizer_path):
            raise OffloadError(
                "找不到 speech tokenizer 模型文件（model_dir=%s），无法恢复 CUDA 会话"
                % self.model_dir)
        option = onnxruntime.SessionOptions()
        option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        option.intra_op_num_threads = 1
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if torch.cuda.is_available() else ["CPUExecutionProvider"])
        self.frontend.speech_tokenizer_session = onnxruntime.InferenceSession(
            self._tokenizer_path, sess_options=option, providers=providers)

    # -- 自动换出线程 -----------------------------------------------------
    def _sample_vram(self, force=False):
        now = time.monotonic()
        if not force and now - self._vram_sample_at < 10.0:
            return
        self._vram_sample_at = now
        self._vram_sample = _process_vram_mb()

    def _monitor_loop(self):
        while not self._stop.wait(self.poll_seconds):
            try:
                game = (detect_fullscreen_game()
                        if self.avoid_gaming and torch.cuda.is_available() else None)
                with self._active_lock:
                    self._game_process = game
                    active = len(self._active_tokens)
                    idle = time.monotonic() - self._last_used
                should_offload = False
                reason = ""
                if self._loaded and active == 0:
                    if game:
                        should_offload = True
                        reason = "gaming:%s" % game
                    elif self.idle_seconds > 0 and idle >= self.idle_seconds:
                        should_offload = True
                        reason = "idle"
                if should_offload:
                    with self._transition_lock:
                        with self._active_lock:
                            still_active = len(self._active_tokens)
                            still_idle = time.monotonic() - self._last_used
                        if still_active == 0 and (
                                game or (self.idle_seconds > 0
                                         and still_idle >= self.idle_seconds)):
                            self._offload_locked(reason)
                self._sample_vram()
            except Exception:                                      # noqa: BLE001
                self._log.debug("offload monitor iteration failed", exc_info=True)

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # -- 包装推理入口 -----------------------------------------------------
    def _install_wrappers(self):
        for name in _WRAPPED_METHODS:
            original = getattr(self.cosyvoice, name, None)
            if not callable(original):
                continue
            self._wrappers[name] = original
            if name == "add_zero_shot_spk":
                def wrapper(*args, _original=original, **kwargs):
                    token = self._admit()
                    try:
                        return _original(*args, **kwargs)
                    finally:
                        self._release(token)
            else:
                def wrapper(*args, _original=original, **kwargs):
                    token = self._admit()
                    box = {}

                    def run():
                        try:
                            yield from _original(*args, **kwargs)
                        finally:
                            fin = box.get("finalizer")
                            if fin is not None:
                                fin.detach()
                            self._release(token)

                    generator = run()
                    box["finalizer"] = weakref.finalize(generator, self._release, token)
                    return generator
            wrapper.__name__ = name
            wrapper.__doc__ = getattr(original, "__doc__", None)
            try:
                wrapper.__wrapped__ = original
            except Exception:                                      # noqa: BLE001
                pass
            setattr(self.cosyvoice, name, wrapper)


def install_offload(cosyvoice, idle_seconds=0.0, avoid_gaming=True, poll_seconds=2.0):
    """在 AutoModel 实例上安装换出管理，返回 OffloadManager。"""
    existing = getattr(cosyvoice, "_offload_manager", None)
    if existing is not None:
        return existing
    manager = OffloadManager(cosyvoice, idle_seconds=idle_seconds,
                             avoid_gaming=avoid_gaming, poll_seconds=poll_seconds)
    cosyvoice._offload_manager = manager
    return manager
