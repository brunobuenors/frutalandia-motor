# Motor de geração

Gera takes de vídeo (Agnes Video Generator) e falas (Chatterbox) a partir de arquivos de lote.

- **Gerar takes:** Actions → "Gerar takes" → arquivo `producao/<pasta>/takes.json`.
- **Narrar falas:** Actions → "Narrar falas" → arquivo `producao/<pasta>/falas.json`. Cada fala pode ter `"voz"`.

Segredos necessários (Settings → Secrets and variables → Actions): `AGNES_API_KEY` e `VOZES_SENHA`.
As vozes de referência ficam criptografadas.
