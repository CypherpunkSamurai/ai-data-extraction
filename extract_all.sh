#!/bin/bash
# Extract from ALL AI coding assistants at once

EXPORT_ROOT="${PWD}/export"
while [ $# -gt 0 ]; do
    case "$1" in
        --export_dir|--export-dir)
            if [ -n "$2" ]; then
                EXPORT_ROOT="$2"
                shift 2
            else
                shift
            fi
            ;;
        --export_dir=*|--export-dir=*)
            EXPORT_ROOT="${1#*=}"
            shift
            ;;
        *)
            shift
            ;;
    esac
done

# Git Bash on Windows commonly exposes only `python`, while Linux/macOS CI
# exposes `python3`. Pick whichever interpreter is actually available.
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
else
    echo "ERROR: no Python interpreter found (tried python3 and python)" >&2
    exit 1
fi

echo "================================================================================"
echo "AI CODING ASSISTANT DATA EXTRACTION - ALL TOOLS"
echo "================================================================================"
echo ""

# Create output directory
mkdir -p "$EXPORT_ROOT"

# Track what we found
declare -a found_tools=()
declare -a not_found=()

# Extract from each tool
echo "🔍 Extracting from Claude Code..."
mkdir -p "$EXPORT_ROOT/claude_code"
if "$PYTHON_BIN" extract_claude_code.py --export_dir "$EXPORT_ROOT/claude_code" 2>&1 | tee "$EXPORT_ROOT/claude_code/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Claude Code")
else
    not_found+=("Claude Code")
fi
echo ""

echo "🔍 Extracting from Cursor..."
mkdir -p "$EXPORT_ROOT/cursor"
if "$PYTHON_BIN" extract_cursor.py --export_dir "$EXPORT_ROOT/cursor" 2>&1 | tee "$EXPORT_ROOT/cursor/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Cursor")
else
    not_found+=("Cursor")
fi
echo ""

echo "🔍 Extracting from Cursor CLI (cursor-agent)..."
mkdir -p "$EXPORT_ROOT/cursor_cli"
if "$PYTHON_BIN" extract_cursor_cli.py --export_dir "$EXPORT_ROOT/cursor_cli" 2>&1 | tee "$EXPORT_ROOT/cursor_cli/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Cursor CLI")
else
    not_found+=("Cursor CLI")
fi
echo ""

echo "🔍 Extracting from Codex..."
mkdir -p "$EXPORT_ROOT/codex"
if "$PYTHON_BIN" extract_codex.py --export_dir "$EXPORT_ROOT/codex" 2>&1 | tee "$EXPORT_ROOT/codex/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Codex")
else
    not_found+=("Codex")
fi
echo ""

echo "🔍 Extracting from Trae..."
mkdir -p "$EXPORT_ROOT/trae"
if "$PYTHON_BIN" extract_trae.py --export_dir "$EXPORT_ROOT/trae" 2>&1 | tee "$EXPORT_ROOT/trae/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Trae")
else
    not_found+=("Trae")
fi
echo ""

echo "🔍 Extracting from Windsurf..."
mkdir -p "$EXPORT_ROOT/windsurf"
if "$PYTHON_BIN" extract_windsurf.py --export_dir "$EXPORT_ROOT/windsurf" 2>&1 | tee "$EXPORT_ROOT/windsurf/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Windsurf")
else
    not_found+=("Windsurf")
fi
echo ""

echo "🔍 Extracting from Continue..."
mkdir -p "$EXPORT_ROOT/continue"
if "$PYTHON_BIN" extract_continue.py --export_dir "$EXPORT_ROOT/continue" 2>&1 | tee "$EXPORT_ROOT/continue/extraction.log" | grep -q "Found [1-9]"; then
    found_tools+=("Continue")
else
    not_found+=("Continue")
fi
echo ""

echo "🔍 Extracting from Gemini CLI..."
mkdir -p "$EXPORT_ROOT/gemini"
if "$PYTHON_BIN" extract_gemini.py --export_dir "$EXPORT_ROOT/gemini" 2>&1 | tee "$EXPORT_ROOT/gemini/extraction.log" | grep -q "Total conversations: [1-9]"; then
    found_tools+=("Gemini CLI")
else
    not_found+=("Gemini CLI")
fi
echo ""

echo "🔍 Extracting from OpenCode..."
mkdir -p "$EXPORT_ROOT/opencode"
if "$PYTHON_BIN" extract_opencode.py --export_dir "$EXPORT_ROOT/opencode" 2>&1 | tee "$EXPORT_ROOT/opencode/extraction.log" | grep -q "Total conversations extracted: [1-9]"; then
    found_tools+=("OpenCode")
else
    not_found+=("OpenCode")
fi
echo ""

# Pi and OMP share an ancestry-aware parser; Droid has its own session format.
# Antigravity, Cline, Freebuff and Qwen each have their own source layout.
for tool in pi omp droid antigravity cline freebuff qwen deepseekharness kilocode; do
    echo "🔍 Extracting from $tool..."
    mkdir -p "$EXPORT_ROOT/$tool"
    if "$PYTHON_BIN" "extract_$tool.py" --export_dir "$EXPORT_ROOT/$tool" 2>&1 | tee "$EXPORT_ROOT/$tool/extraction.log" | grep -q "Total conversations: [1-9]"; then
        found_tools+=("$tool")
    else
        not_found+=("$tool")
    fi
    echo ""
done

echo "================================================================================"
echo "EXTRACTION SUMMARY"
echo "================================================================================"
echo ""

if [ ${#found_tools[@]} -gt 0 ]; then
    echo "✅ Successfully extracted from:"
    for tool in "${found_tools[@]}"; do
        echo "   - $tool"
    done
    echo ""
fi

if [ ${#not_found[@]} -gt 0 ]; then
    echo "⚠️  No data found for:"
    for tool in "${not_found[@]}"; do
        echo "   - $tool"
    done
    echo ""
fi

# Count total conversations (per-chat JSON files excluding *.metadata.json)
total_chats=$(find "$EXPORT_ROOT" -type f -path '*/chats/*.json' ! -name '*.metadata.json' 2>/dev/null | wc -l | tr -d ' ')

echo "📊 Total chats extracted: $total_chats"
echo ""

# Show output directories
echo "📁 Output folders:"
for dir in "$EXPORT_ROOT"/*/; do
    [ -d "$dir" ] || continue
    chat_count=$(find "$dir" -type f -path '*/chats/*.json' ! -name '*.metadata.json' 2>/dev/null | wc -l | tr -d ' ')
    [ "$chat_count" -gt 0 ] || continue
    dir_size=$(du -sh "$dir" 2>/dev/null | awk '{print $1}')
    echo "   $dir ($chat_count chats, $dir_size)"
done
echo ""

echo "================================================================================"
echo "COMPLETE!"
echo "================================================================================"
