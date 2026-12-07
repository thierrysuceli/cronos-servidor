"""Baixa os modelos que o servidor usa (uns 330 MB) para a pasta modelos/ e o cloudflared (acesso de fora de
casa, uns 60 MB) para bin/. So baixa o que estiver faltando.
Os modelos do leitor de texto (PP-OCRv6) o proprio RapidOCR baixa na primeira vez que liga."""
import sys
import urllib.request
from pathlib import Path

PASTA = Path(__file__).resolve().parent / "modelos"
HF = "https://huggingface.co"
MODELOS = {
    # baloes: YOLO11 de segmentacao treinado no Manga109
    "bolhas_manga109.onnx": f"{HF}/mednasserallah/manga109-segmentation-bubble-onnx/resolve/main/manga109_segmentation_bubble_1024.onnx",
    # mascara das letras (comic-text-detector)
    "comic_text_detector.onnx": f"{HF}/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx",
    # apagar letra sobre desenho (LaMa treinado em manga)
    "lama_manga.onnx": f"{HF}/mayocream/lama-manga-onnx/resolve/main/lama-manga.onnx",
    # leitor de texto treinado em manga (japones e ingles)
    "manga_ja/manga_det.onnx": f"{HF}/Kellenok/PP-OCRv6_manga/resolve/main/det/manga_det.onnx",
    "manga_ja/manga_rec.onnx": f"{HF}/Kellenok/PP-OCRv6_manga/resolve/main/rec/manga_rec.onnx",
    "manga_ja/ppocrv6_dict.txt": f"{HF}/Kellenok/PP-OCRv6_manga/resolve/main/ppocrv6_dict.txt",
    # segunda leitura do japones (segunda_leitura.py): manga-ocr-base-CPT-flex de muscgab, ONNX fp16 de hon-lu
    # (232 MB). Licenca CC BY-NC-SA 4.0: so uso nao comercial
    "manga_ocr_cpt/ocr-encoder.fp16.onnx": f"{HF}/hon-lu/manga-ocr-base-CPT-flex-onnx-fp16/resolve/main/ocr-encoder.fp16.onnx",
    "manga_ocr_cpt/ocr-decoder-cross.fp16.onnx": f"{HF}/hon-lu/manga-ocr-base-CPT-flex-onnx-fp16/resolve/main/ocr-decoder-cross.fp16.onnx",
    "manga_ocr_cpt/ocr-decoder-step.fp16.onnx": f"{HF}/hon-lu/manga-ocr-base-CPT-flex-onnx-fp16/resolve/main/ocr-decoder-step.fp16.onnx",
    "manga_ocr_cpt/vocab.txt": f"{HF}/hon-lu/manga-ocr-base-CPT-flex-onnx-fp16/resolve/main/vocab.txt",
    "manga_ocr_cpt/NOTICE.md": f"{HF}/hon-lu/manga-ocr-base-CPT-flex-onnx-fp16/resolve/main/NOTICE.md",
    # alternativa Apache-2.0 (um pouco pior nos kanji raros; usada se o CPT-flex nao estiver la), 122 MB:
    # "baberu/vision_int4.onnx": f"{HF}/genshiai-daichi/baberu-ocr/resolve/main/onnx/vision_int4.onnx",
    # "baberu/decoder_prefill_int8.onnx": f"{HF}/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_prefill_int8.onnx",
    # "baberu/decoder_step_int8.onnx": f"{HF}/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_step_int8.onnx",
    # "baberu/vocab.json": f"{HF}/genshiai-daichi/baberu-ocr/resolve/main/tokenizer/vocab.json",
}


def baixar(url: str, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    temp = destino.with_suffix(destino.suffix + ".baixando")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nox-ocr-instalador"})) as r:
        total = int(r.headers.get("Content-Length") or 0)
        feito = 0
        with open(temp, "wb") as f:
            while bloco := r.read(1 << 20):
                f.write(bloco)
                feito += len(bloco)
                if total:
                    print(f"\r    {feito / 2**20:6.1f} de {total / 2**20:.1f} MB", end="", flush=True)
    print()
    if temp.read_bytes()[:40].startswith(b"version https://git-lfs"):
        temp.unlink()
        raise RuntimeError("veio um link do Git LFS em vez do modelo")
    temp.replace(destino)


def main() -> int:
    falhas = 0
    for nome, url in MODELOS.items():
        destino = PASTA / nome
        if destino.exists() and destino.stat().st_size > 1000:
            print(f"  ok      {nome}")
            continue
        print(f"  baixando {nome}")
        try:
            baixar(url, destino)
        except Exception as e:
            falhas += 1
            print(f"  ERRO ao baixar {nome}: {e}")
    # layout da pagina (RF-DETR, opcional): nao ha ONNX pronto para baixar; sai de exportar_layout.py
    layout = PASTA / "koharu_layout_960.onnx"
    if layout.exists():
        print("  ok      koharu_layout_960.onnx")
    else:
        print("  (opcional) layout da pagina: falta modelos/koharu_layout_960.onnx -- veja exportar_layout.py;"
              " sem ele o servidor funciona igual, so sem ordem de leitura por quadros")
    # cloudflared (acesso de fora de casa): se falhar aqui o servidor baixa sozinho quando ligar
    import remoto
    if remoto.CLOUDFLARED.exists() and remoto.CLOUDFLARED.stat().st_size > 1_000_000:
        print("  ok      bin/cloudflared.exe")
    else:
        try:
            remoto.baixar_cloudflared()
        except Exception as e:
            print(f"  AVISO: nao consegui baixar o cloudflared ({e}); o servidor tenta de novo quando ligar")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
