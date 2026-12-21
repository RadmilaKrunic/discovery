# discovery: a local second brain

Point it at your folders, and it indexes your notes and documents so you can ask
questions and get answers that cite the exact file, section and page they came from.
Everything runs on your machine: [Ollama](https://ollama.com) provides the models,
and a single SQLite file holds the index.

Keep separate **collections** for separate purposes (work, health, a side project, recipes).
Each collection has its own folders, index and description, so you can index, search and
ask each one on its own without results from the others mixing in.

Supported files: Markdown/text (`.md`, `.markdown`, `.txt`), Word (`.docx`),
web pages (`.html`, `.htm`) and text-based PDFs (`.pdf`).

## How it works

```
folders ──► load (md/docx/html/pdf) ──► heading-aware chunks ──► embeddings (Ollama)
                                                                       │
                SQLite, one file per collection: files + chunks + FTS5 (BM25) + sqlite-vec
                                                                       │
question ──► hybrid search (keyword + vector, fused with RRF) ──► top passages
         ──► local chat model answers ONLY from those passages, citing [1], [2] ...
```

- **Incremental re-indexing.** Each file's SHA-256 is stored. Unchanged files are skipped
  (size and mtime are checked first, so most files aren't even hashed). Edited files are
  re-embedded, and deleted files leave the index.
- **Citations.** Each passage carries its file path, heading path (for example
  `Garden > Tomatoes`) and PDF page, and the answer cites them by number.
- **No framework.** It's about 1,200 lines of plain Python: `sqlite-vec`, `pypdf`,
  `python-docx`, `beautifulsoup4`, and the official `mcp` SDK.

## Setup

1. **Install Ollama** from https://ollama.com and pull the two models:

   ```bash
   ollama pull nomic-embed-text   # embeddings (~270 MB)
   ollama pull llama3.2           # answers (~2 GB); any chat model works
   ```

2. **Install this package** (Python 3.10+):

   ```bash
   git clone https://github.com/RadmilaKrunic/discovery.git
   cd discovery
   python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -e .
   ```

   `sqlite-vec` needs a Python whose `sqlite3` can load extensions. The python.org
   installers, Homebrew, pyenv and most Linux distributions are fine. macOS's built-in
   `/usr/bin/python3` is not, so use one of the others there.

3. **Create a collection per purpose, add folders, and ask:**

   ```bash
   sb create work -d "Client projects, meeting notes, team process"
   sb -c work add ~/Documents/work ~/Notes/meetings     # registers the folders and indexes them
   sb -c recipes add ~/Notes/cooking                    # `add` creates the collection if needed

   sb -c work ask "What did we decide about the Q3 billing launch?"
   sb -c recipes search "buttermilk pancakes"           # just the matching passages, no LLM
   sb collections                                       # list them all
   ```

   Without `-c`, commands use the `default` collection (or `$SB_COLLECTION`).
   `-c` also works after the command: `sb ask -c work "..."`.

   Example answer:

   ```
   The Q3 goal is to launch the billing dashboard by September [1].

   Sources:
     [1] /Users/you/Notes/projects/plan.docx (Quarterly plan)
   ```

## Commands

| Command | What it does |
|---|---|
| `sb create <name> [-d "purpose"]` | Create a collection, or update its description |
| `sb collections [--json]` | List collections with their purpose, folders and size |
| `sb drop <name> [--yes]` | Delete a collection's index (your files are never touched) |
| `sb -c <name> add <folder>...` | Add folders to a collection and index them (`--no-index` to skip) |
| `sb -c <name> remove <folder>` | Stop indexing a folder and drop its files from that collection |
| `sb index [-c <name>]` | Re-index changed, new and deleted files (all collections unless `-c`) |
| `sb index -c <name> --rebuild` | Drop and re-embed a collection (needed after changing the embedding model) |
| `sb watch [-c <name>] [--interval 60]` | Re-index on a timer while it runs (all collections unless `-c`) |
| `sb -c <name> search "<query>" [-k 8] [--json]` | Show the best matching passages |
| `sb -c <name> ask "<question>" [-k 6]` | Answer from that collection's files, with citations |
| `sb -c <name> status` | Folders, file and chunk counts, models in use |
| `sb mcp` / `sb -c <name> mcp` | Run as an MCP server (see below) |

Add `-v` before the command (`sb -v index`) to log every file.

**How collections stay independent.** Each collection is its own SQLite file in
`~/.secondbrain/collections/<name>.db`. A search or question only ever looks inside one
collection. The description you give a collection is passed to the answering model, so
answers fit the purpose. The same folder may belong to two collections. If you used
v0.1, your single index is moved into the `default` collection automatically.

## Configuration

Set environment variables to change the defaults:

| Variable | Default | Notes |
|---|---|---|
| `SB_HOME` | `~/.secondbrain` | Collections live in `collections/` under it |
| `SB_COLLECTION` | `default` | Collection used when `-c` isn't given |
| `SB_OLLAMA_URL` | `http://localhost:11434` | |
| `SB_EMBED_MODEL` | `nomic-embed-text` | Changing it needs `sb index --rebuild` |
| `SB_CHAT_MODEL` | `llama3.2` | Try `qwen3`, `gemma3` or `mistral` for better answers if you have the RAM |
| `SB_CHUNK_CHARS` | `3000` | About 750 tokens |
| `SB_OVERLAP_CHARS` | `400` | Text shared between neighbouring chunks |

## Use it from Claude Desktop or Claude Code (MCP)

The server exposes three tools: `list_collections`, `search_notes` and `read_note`
(limited to files inside that collection's folders). The answering is then done by
Claude, so only the embedding model has to run locally. There are two ways to run it:

- **One server per collection (recommended for strict separation):** `sb -c work mcp`.
  Claude only sees that collection, and you can enable it per project or conversation.
- **One server for everything:** `sb mcp`. Claude calls `list_collections`, reads each
  description, and searches the collection that fits the question.

> **Privacy:** with MCP, the passages Claude reads are sent to Anthropic. The `sb ask`
> path stays 100% local.

Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "second-brain": {
      "command": "/absolute/path/to/discovery/.venv/bin/sb",
      "args": ["mcp"]
    },
    "second-brain-work": {
      "command": "/absolute/path/to/discovery/.venv/bin/sb",
      "args": ["-c", "work", "mcp"]
    }
  }
}
```

Claude Code:

```bash
claude mcp add second-brain -- /absolute/path/to/discovery/.venv/bin/sb mcp
# or, inside one repo, only the collection that belongs to it:
claude mcp add --scope project work-notes -- /absolute/path/to/discovery/.venv/bin/sb -c work mcp
```

## Limits of this first version

- **Scanned PDFs** have no text layer. They are skipped with a "needs OCR" message.
  OCR (for example `ocrmypdf` before indexing) is a planned next step.
- `sb watch` polls on a timer rather than using filesystem events. This is simple and
  reliable, and it is cheap because unchanged files are skipped.
- Images, spreadsheets and email aren't indexed yet.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests use a fake embedder and a fake Ollama HTTP server, so they need no models.

## Layout

```
secondbrain/
  loaders.py     md / docx / html / pdf -> text blocks (headings normalised to Markdown)
  chunker.py     heading-aware chunking with overlap
  ollama.py      tiny stdlib client for /api/embed and /api/chat
  collections.py one SQLite file per collection; create/list/drop; v0.1 migration
  store.py       SQLite schema, FTS5 + sqlite-vec, file hashes
  indexer.py     folder walk and incremental sync
  search.py      hybrid retrieval (BM25 + vectors, Reciprocal Rank Fusion)
  answer.py      prompt with numbered sources, so answers can cite them
  cli.py         `sb` command
  mcp_server.py  MCP tools for Claude
tests/
```
