# Quickstart

Go from an empty directory to a searchable workspace in three commands.

## Create your first workspace

A workspace is just a folder with a `workspace.toml` file. Create one and point
it at the Markdown files you want to make searchable.

```bash
$ lumen init demo --source ./notes
```

## Index a small folder

Indexing reads the files, splits them into sections and asks the embedding
endpoint for one vector per section.

```bash
$ lumen index --workspace demo
```

The command prints how many sections were added, reused from the cache and
removed because their source file no longer exists.

## Query from the CLI

Ask a question and Lumen prints the three closest sections together with their
source paths. Use `--show-text` to print the matched passage itself.

```bash
$ lumen query "how do I rotate a token?" --workspace demo --show-text
```
