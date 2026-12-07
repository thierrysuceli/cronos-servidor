r"""
Em que placa roda cada modelo, em qualquer PC (nao so com NVIDIA):
  onnxruntime (leitor de texto, LaMa):  NVIDIA (CUDA) -> qualquer placa pelo DirectML -> processador
  OpenVINO (baloes, letras, layout):    placa Intel -> processador
onnxruntime-gpu (CUDA) e onnxruntime-directml nao cabem no mesmo ambiente: o instalador poe um ou outro
no .venv-cu12 (com NVIDIA: requirements.txt; sem: requirements-dml.txt).
OCR_PLACA=cuda|dml|cpu forca um modo; OCR_DML_PLACA=<n> escolhe a placa do DirectML (sem: a mais forte).
"""
from __future__ import annotations

import ctypes
import os
import sys

import onnxruntime as ort

_modo: str | None = None


def _cuda_funciona() -> bool:
    """Tem driver NVIDIA com placa de verdade (a lista do onnxruntime-gpu mostra CUDA mesmo sem placa)."""
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    try:
        nv = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        n = ctypes.c_int(0)
        return nv.cuInit(0) == 0 and nv.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0
    except OSError:
        return False


def _placas() -> list[str]:
    """Nomes das placas de video do Windows (do registro: classe "Display")."""
    if sys.platform != "win32":
        return []
    import winreg
    nomes = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Class"
                            r"\{4d36e968-e325-11ce-bfc1-08002be10318}") as cls:
            for i in range(winreg.QueryInfoKey(cls)[0]):
                try:
                    with winreg.OpenKey(cls, winreg.EnumKey(cls, i)) as k:
                        nomes.append(str(winreg.QueryValueEx(k, "DriverDesc")[0]))
                except OSError:
                    continue
    except OSError:
        pass
    return nomes


def _dml_vale_a_pena() -> bool:
    """DirectML so com placa AMD/NVIDIA/Arc. Na Intel integrada o leitor de texto ficou MAIS lento que no
    processador (cada tamanho de recorte e recompilado: 142 s na 1a pagina, 13 s nas outras), o LaMa nem
    roda e o processo caiu no meio de um teste; la a Intel fica so com o OpenVINO (baloes, letras, layout)."""
    return any(any(m in n for m in ("AMD", "Radeon", "NVIDIA", "GeForce", "Arc")) for n in _placas())


def modo() -> str:
    """"cuda", "dml" ou "cpu"."""
    global _modo
    if _modo is None:
        pedido = os.environ.get("OCR_PLACA", "").lower()
        disp = ort.get_available_providers()
        if pedido in ("cuda", "dml", "cpu"):
            _modo = pedido
        elif _cuda_funciona():
            _modo = "cuda"
        elif "DmlExecutionProvider" in disp and _dml_vale_a_pena():
            _modo = "dml"
        else:
            _modo = "cpu"
        if _modo == "cuda":
            try:
                ort.preload_dlls()  # CUDA/cuDNN instalados via pip
            except Exception:
                pass
    return _modo


def nome() -> str:
    return {"cuda": "NVIDIA (CUDA)", "dml": "placa de video (DirectML)", "cpu": "processador"}[modo()]


def _dml_cfg() -> dict:
    """Sem escolha: a placa mais forte (notebook com Intel + AMD/NVIDIA: a dedicada; o device_id 0 seria a
    integrada, ~5x mais lenta nos baloes)."""
    placa = os.environ.get("OCR_DML_PLACA", "")
    return {"device_id": int(placa)} if placa.isdigit() else {"performance_preference": "high_performance"}


def provedores_ort(limite_mb: int | None = None) -> list:
    """Lista de providers para ort.InferenceSession (sempre termina no processador)."""
    m = modo()
    if m == "cuda":
        cfg = {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}
        if limite_mb:
            cfg["gpu_mem_limit"] = limite_mb * 1024 * 1024
        return [("CUDAExecutionProvider", cfg), "CPUExecutionProvider"]
    if m == "dml":
        return [("DmlExecutionProvider", _dml_cfg()), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def opcoes_ort() -> ort.SessionOptions:
    """DirectML nao aceita o reaproveitamento de memoria nem execucao em paralelo dentro do modelo."""
    o = ort.SessionOptions()
    if modo() == "dml":
        o.enable_mem_pattern = False
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return o


def params_rapidocr() -> dict:
    """Parametros do RapidOCR para a placa escolhida."""
    m = modo()
    if m == "cuda":
        return {"EngineConfig.onnxruntime.use_cuda": True,
                "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
                "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": "kSameAsRequested"}
    if m == "dml":
        # o RapidOCR 3.10 entrega a configuracao do DirectML como DictConfig e o onnxruntime recusa (cai
        # no processador sem avisar direito): converte para dict
        from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig
        if not getattr(ProviderConfig, "_nox_dict", False):
            original = ProviderConfig.dml_ep_cfg
            ProviderConfig.dml_ep_cfg = lambda self: dict(original(self))
            ProviderConfig._nox_dict = True
        return {"EngineConfig.onnxruntime.use_dml": True, "EngineConfig.onnxruntime.dml_ep_cfg": _dml_cfg()}
    return {}


def placa_intel(core) -> str | None:
    """Placa Intel no OpenVINO (a integrada primeiro; Arc tambem serve), ou None. Placa de outra marca que o
    OpenVINO lista (NVIDIA pelo OpenCL) nao conta: nao e suportada de verdade."""
    achadas = []
    for d in core.available_devices:
        if not d.startswith("GPU"):
            continue
        try:
            nome_ = core.get_property(d, "FULL_DEVICE_NAME")
        except Exception:
            continue
        if "Intel" in nome_ or "iGPU" in nome_:
            achadas.append((0 if "iGPU" in nome_ else 1, d))
    return min(achadas)[1] if achadas else None
