# hf dockerfile

An [`hf` CLI extension](https://huggingface.co/docs/huggingface_hub/guides/cli-extensions) that writes a
Dockerfile from a plain-English description, ready for `hf containers build`.

```console
$ hf extensions install canstralian/hf-dockerfile
$ hf auth login                                        # or set HF_TOKEN

$ hf dockerfile new "FastAPI app in main.py, port 8000, needs ffmpeg, health check at /health"
$ hf dockerfile render                                 # rebuild after editing dockerfile.json, no AI
$ hf dockerfile check                                  # exit 1 if the Dockerfile was edited by hand (for CI)

$ hf containers create my-org/my-app                   # once
$ hf containers build -t cr.hf.co/my-org/my-app:v1 .
```

## How it works

```
description + project facts -> model -> dockerfile.json -> validation -> Dockerfile
                               (AI)     (the contract)     (plain code)  (plain code)
```

The model never writes Dockerfile text. It fills in a small spec, and code renders it. The same
`dockerfile.json` always gives the same Dockerfile. Commit both.

**It does not guess.** If the language version, port or package manager is in neither your description nor
your project files, it asks. Without a terminal it exits 3 and lists what to add with `--set`.
Values the model worked out, such as the start command, are printed for you to check.

## Supported

| Language | Dependencies | Final image | Runs as |
|---|---|---|---|
| Python | uv or `requirements.txt` | `python:X-slim-trixie` | 10001 |
| Node | npm | `node:X-trixie-slim` | 1000 |
| Static site (React, Vite, Vue) | npm | `nginx-unprivileged` | 101 |
| Go, without cgo | modules | distroless static | 65532 |

pnpm, Yarn, Bun and Poetry lockfiles are refused rather than ignored. GPU/CUDA images, monorepos and Compose
files are not supported. Application files are owned by root, so an app that writes to disk needs a volume.

## Options for `new`

| Option | |
|---|---|
| `--set NAME=VALUE` | fix a field yourself, e.g. `--set port=8000` (repeatable) |
| `--dry-run` | print the Dockerfile, write nothing |
| `--force` | replace an existing Dockerfile |
| `-C DIR` | project directory |
| `--model`, `HF_DOCKERFILE_MODEL` | default `openai/gpt-oss-120b` |
| `--base-url`, `HF_DOCKERFILE_BASE_URL` | another OpenAI-compatible server |

Fully local with Ollama. Your Hugging Face token is not sent there:

```console
$ hf dockerfile new "..." --base-url http://localhost:11434/v1 --model <a model you have pulled>
```

Exit codes: 0 done, 1 `check` found a difference, 2 error, 3 details missing.

## Security

- **Sent to the model:** your description, which known files exist, version constraints and npm scripts.
  Source code and `.env` are not read. If the text looks like it holds a credential, nothing is sent.
- **Rejected:** secrets in `env`, control characters and newlines, malformed package names, paths with `..`.
- **Build isolation:** building runs your project's own install scripts. Build only code you trust.
- **Pinning:** images are pinned by tag, not digest, and apt packages are not pinned.

## Development

```console
$ pip install -e '.[dev]' && ruff check . && pytest
```
