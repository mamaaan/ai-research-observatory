# AI Research Observatory

A self-improving research discovery system for staying current with AI/LLM/Agents developments. Built for local-first operation with automatic quality improvements.

## Features

### Core Capabilities
- **Multi-source collection**: arXiv, GitHub, RSS, Hacker News, Reddit
- **LLM-powered analysis**: Summarization, keyword extraction, relevance tagging
- **Semantic search**: Vector-based similarity search using ChromaDB
- **Self-improvement**: Autonomous keyword/source discovery from high-rated papers
- **Full audit trail**: Every change logged with LLM rationale and user approval workflow

### Self-Improving System
The observatory learns from your feedback:
1. Rate papers (1-5 stars) with notes
2. LLM analyzes high-rated papers (≥4★) for emerging keywords
3. Suggested changes are logged with confidence scores and rationale
4. You approve/reject changes → they automatically apply to future searches
5. Source weights adjust based on engagement rates

## Architecture

```
┌──────────────┐    ┌─────────────┐    ┌─────────────────┐
│  Collectors  │ →  │ LLMs (local │ →  │   Storage       │
│ (arXiv/GitHub│    │  + Claude)  │    │ (SQL + Vector)  │
└──────────────┘    └─────────────┘    └─────────────────┘
                                                  ↓
                    ┌────────────────────────────────────┐
                    │     Self-Improvement Optimizer     │
                    │  (keyword extraction, audit logs)  │
                    └────────────────────────────────────┘
```

## Installation

### From Source
```bash
# Clone and install
cd ~/ai-research-observatory
pip install -e .

# Or via uv (faster)
uv pip install -e .
```

### Via Nix (not yet packaged)
There is no home-manager module for this yet. Run it from source (above) or
`uv tool install`.

## Configuration

Edit `configs/default.yaml` to customize:
- **Sources**: Add/remove data sources with rationale
- **Keywords**: Search terms with domain tags
- **LLM**: Provider selection, model choices, quality thresholds
- **Self-improvement**: Extraction thresholds, auto-approval rules

## Usage

### Running a Research Scan
```bash
research-observatory scan --depth medium
```

### Searching Papers
```bash
# Semantic search
research-observatory query "LLM agents in quantitative finance"

# Filter by rating
research-observatory query "RAG" --min-rating 3.0
```

### Rating Papers
```bash
research-observatory rate 123 5 --notes "Key for my DeFi research" --status learn
```

### Managing Changes
```bash
# See pending autonomous changes
research-observatory changes pending

# Approve a keyword addition
research-observatory changes approve 5

# Reject with reason
research-observatory changes reject 7 "Not relevant to my research"
```

### Running Self-Improvement Analysis
```bash
research-observatory optimize
```

### Viewing Analytics
```bash
research-observatory analytics

# Full audit trail
research-observatory audit --type keyword_addition
```

## LLM Provider Setup

### Local (Ollama) - Default
Ollama already runs on your M2 Max at `http://localhost:11434`. The observatory uses:
- `qwen2.5:14b` (default)
- `mistral:7b` (fallback)
- `llama3.3:70b-instruct-q4_K_M` (for complex analysis)

### Cloud (Claude) - Optional Fallback
Set your API key:
```bash
export ANTHROPIC_API_KEY="sk-..."
```

The system will:
1. Try local Ollama first
2. On failure, fall back to Claude
3. Log quality comparisons when Claude is significantly better
4. Notify you when local is insufficient for your use case

## Database Schema

Key tables with audit tracking:
- `sources`: All data sources with `added_reason`, `user_approved`
- `keywords`: Search keywords with `added_reason`, `trigger_paper_id`
- `papers`: Collected research papers
- `audit_log`: All autonomous changes with full rationale

## CLI Commands

| Command | Description |
|---------|-------------|
| `scan` | Run research scan |
| `query` | Semantic search |
| `rate` | Rate a paper |
| `analytics` | Show statistics |
| `changes pending` | View pending changes |
| `changes approve` | Approve a change |
| `changes reject` | Reject a change |
| `audit` | View change history |
| `optimize` | Run self-improvement |
| `config show` | Show current config |

## Example Workflow

```bash
# 1. Run initial scan
research-observatory scan --depth deep

# 2. Read some papers, rate them
research-observatory rate 1 5 --notes "Foundational for agents"
research-observatory rate 2 4 --notes "Good for RAG"

# 3. Run optimization to discover new keywords
research-observatory optimize

# 4. Review and approve suggestions
research-observatory changes pending
research-observatory changes approve 1

# 5. Future scans now include new keywords
research-observatory scan --depth medium
```

## Requirements

- Python 3.11+
- Ollama (optional, for local LLM)
- SQLite (built-in)
- ChromaDB (for vector search)
- Anthropic API key (optional, for cloud fallback)

## GitHub Sharing

This project is designed to be portable:

1. Create a GitHub repo
2. Push the `ai-research-observatory/` directory
3. Users can clone and:
   - Copy the project
   - Run `pip install -e .`
   - Customize `configs/user.yaml`

## Roadmap

- [x] Multi-source collection
- [x] LLM analysis with local-first
- [x] Vector semantic search
- [x] Self-improvement optimizer
- [x] Full audit trail
- [ ] HuggingFace papers collector
- [ ] Reddit collector
- [ ] Substack collector
- [ ] Periodic scan scheduling
- [ ] Web UI dashboard

---

Part of [gougou's machine index](https://github.com/mamaaan/knowledge) (`~/Knowledge/README.md`).
Related: [nix-config](https://github.com/mamaaan/nix-config)
