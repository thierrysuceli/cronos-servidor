r"""
Gera modelos/koharu_layout_960.onnx (layout da pagina: quadros, texto, onomatopeias, baloes; usado por
layout_rf.py) a partir do modelo publicado mayocream/koharu-layout-highres (RF-DETR Seg 2XL, Apache-2.0).
Nao existe ONNX pronto dele para baixar, entao sai daqui, uma vez so. O servidor funciona sem ele
(responde "layout": "off").

Precisa de um ambiente separado (o torch e grande; nao misture com o do servidor):
    py -3.13 -m venv .venv-export
    .venv-export\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv-export\Scripts\python -m pip install rfdetr==1.7.0 safetensors onnx
    .venv-export\Scripts\python exportar_layout.py          (ou: exportar_layout.py 1152)
Roda so no processador (~3 min). Testado com torch 2.15 (cpu), rfdetr 1.7.0, transformers 5.26: o arquivo
saiu identico (mesmo sha256) ao usado nos testes.

A atencao do DINOv2 viraria uma matriz de 25 mil x 25 mil por cabeca (15 GB) no ONNX; aqui ela e trocada
por uma conta em pedacos de linhas (cada linha do softmax e independente: resultado identico).
"""
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from rfdetr import RFDETRSeg2XLarge  # noqa: E402
from rfdetr.models.backbone import dinov2_with_windowed_attn as dwa  # noqa: E402

AQUI = Path(__file__).resolve().parent
RES = int(sys.argv[1]) if len(sys.argv) > 1 else 960
LINHAS = 1024  # linhas da atencao por pedaco
PESOS = AQUI / "modelos" / "koharu_layout_highres.safetensors"
URL = "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"


def atencao_em_pedacos(q, k, v):
    esc = q.shape[-1] ** -0.5
    kt = k.transpose(-2, -1) * esc
    saidas = []
    for i in range(0, q.shape[-2], LINHAS):
        s = torch.matmul(q[..., i:i + LINHAS, :], kt)
        saidas.append(torch.matmul(torch.softmax(s, dim=-1), v))
    return saidas[0] if len(saidas) == 1 else torch.cat(saidas, dim=-2)


def forward_pedacos(self, hidden_states, output_attentions=False):
    q = self.transpose_for_scores(self.query(hidden_states))
    k = self.transpose_for_scores(self.key(hidden_states))
    v = self.transpose_for_scores(self.value(hidden_states))
    ctx = atencao_em_pedacos(q, k, v).permute(0, 2, 1, 3).contiguous()
    return ctx.view(ctx.size()[:-2] + (self.all_head_size,)), None


def main():
    if not PESOS.exists():
        print("baixando os pesos (~180 MB)...", flush=True)
        PESOS.parent.mkdir(parents=True, exist_ok=True)
        temp = PESOS.with_suffix(".baixando")
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "nox-ocr-instalador"})) as r, \
                open(temp, "wb") as f:
            while bloco := r.read(1 << 20):
                f.write(bloco)
        temp.replace(PESOS)
    dwa.Dinov2WithRegistersSdpaSelfAttention.forward = forward_pedacos
    # o modelo e de 1920; em 960 a placa Intel leva ~1,5 s por pagina e acha quase o mesmo
    m = RFDETRSeg2XLarge(pretrain_weights=None, resolution=RES, positional_encoding_size=160,
                         num_classes=4, num_select=160, device="cpu")
    net = m.model.model
    falta, sobra = net.load_state_dict(load_file(str(PESOS)), strict=False)
    if sobra:
        print(f"aviso: {len(sobra)} pesos nao usados: {sobra[:5]}")
    net.eval()
    net.export()
    saida = AQUI / "modelos" / f"koharu_layout_{RES}.onnx"
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(net, torch.randn(1, 3, RES, RES), str(saida), input_names=["input"],
                          output_names=["dets", "labels", "masks"], opset_version=17,
                          do_constant_folding=True, dynamo=False)
    print(f"pronto: {saida} ({saida.stat().st_size >> 20} MB, {time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
