# Install the Lumen CLI

The CLI is a single Python package with no server to manage.

## Requirements

- Python 3.11 or newer
- An embedding endpoint compatible with the OpenAI API, or a local Ollama server
- About 200 MB of free disk space for the local index

## Install with uv

```bash
$ uv tool install lumen-cli
$ lumen --version
```

If you prefer pip, use an isolated environment:

```bash
$ python -m venv .venv
$ . .venv/bin/activate
$ pip install lumen-cli
```

## Verify the installation

Run `lumen doctor`. It checks that Python can load the package, that the data
directory is writable and that the embedding endpoint answers a test request.
A healthy installation prints four ticks and exits with status zero.
