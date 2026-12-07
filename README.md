# Cronos — servidor de OCR (alpha)

Este é o servidor que roda no PC e trabalha junto com o app [Cronos](https://github.com/thierrysuceli/project-nox-app/blob/cronos-alpha/CRONOS.md). O Cronos é um fork não oficial do Project Nox.

Para cada página que o celular envia, o servidor:

- acha os balões;
- lê o texto;
- descobre a ordem de leitura e o estilo da letra;
- apaga a letra original.

Depois disso, o app traduz o texto e o desenha na página.

> Não é afiliado ao Project Nox. É uma versão alpha, só para testes.

## Instalar (Windows)

1. Baixe este repositório (Code → Download ZIP) e extraia o ZIP numa pasta cujo caminho não tenha acentos.
2. Rode `Instalar-Servidor-OCR.bat` uma vez. Precisa de internet.
   - Ele baixa o Python 3.13 (se você ainda não tiver), as bibliotecas e os modelos.
   - Com placa NVIDIA, são uns 3 GB. Sem ela, mais ou menos 1 GB.
3. Rode `Ligar-Servidor-OCR.bat` e deixe a janela aberta. Para desligar, feche a janela.
   - Na primeira vez, o Windows pergunta sobre o firewall: permita em "Redes privadas".
4. No app, vá em Configurações → Tradução → OCR → **Servidor no PC** e toque em **"Procurar servidor no Wi-Fi"**.
   - Digite a senha que aparece na janela do servidor.

Na primeira vez que liga, o servidor cria sozinho, dentro de `servidor-ocr/`:

- os arquivos de senha (`senha.txt`, `senha.curta`);
- a chave de acesso remoto (`chave.txt`, `canal.txt`).

**Não compartilhe esses arquivos.**

### Placa de vídeo

| Situação | O que o servidor usa |
|---|---|
| Placa NVIDIA | CUDA. É o mais rápido. |
| Placa Intel ou AMD | DirectML |
| Sem placa de vídeo | O processador. Funciona, só é mais lento. |

### Layout da página (opcional)

O modelo que encontra os quadros e define a ordem de leitura não tem uma versão pronta para baixar. Para gerar o seu:

- siga as instruções no topo de `servidor-ocr/exportar_layout.py`;
- leva uns 3 minutos e usa só o processador.

Sem esse modelo, o servidor funciona do mesmo jeito: a página só não é refinada em segundo plano.

## Autores

- Thierry ([@thierrysuceli](https://github.com/thierrysuceli)), dono do projeto.
- Claude (Anthropic), colaborador.

## Licença

- O código deste repositório é **AGPL-3.0**: veja `LICENSE`.
- Os modelos **não fazem parte deste repositório**. O instalador baixa cada um da fonte original, e cada um tem a sua licença: veja `NOTICE`.
- Alguns desses modelos só podem ser usados de forma **não comercial**.
