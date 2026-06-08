#!/usr/bin/env python3
"""
Parse a Claude Code JSONL conversation log and generate a self-contained HTML chat viewer.
"""

import json
import html
import re
import sys

INPUT_FILE = "/home/nathans/.claude/projects/-home-nathans-experiment/7c1758cf-acf6-428b-adf9-6a58fe4794a0.jsonl"
OUTPUT_FILE = "/home/nathans/experiment/conversation_log.html"


def extract_text_from_content(content):
    """Extract displayable text from a message content field."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n\n".join(parts)
    return str(content)


def is_meta_or_system_message(text):
    """Check if a message is a system/meta message that should be shown differently."""
    if not text:
        return True
    # Skip messages that are purely XML command tags
    if text.strip().startswith("<local-command-") or text.strip().startswith("<command-"):
        return True
    return False


def simple_markdown_to_html(text):
    """Convert simple markdown to HTML. Handles code blocks, inline code, bold, italic, newlines."""
    escaped = html.escape(text)

    # Fenced code blocks: ```lang\n...\n```
    def replace_code_block(m):
        lang = m.group(1) or ""
        code = m.group(2)
        lang_attr = f' class="language-{html.escape(lang)}"' if lang else ""
        return f'<pre><code{lang_attr}>{code}</code></pre>'

    escaped = re.sub(
        r"```(\w*)\n(.*?)```",
        replace_code_block,
        escaped,
        flags=re.DOTALL,
    )

    # Inline code
    escaped = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", escaped)

    # Bold
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)

    # Italic
    escaped = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", escaped)

    # Headings (lines starting with #)
    escaped = re.sub(r"^(#{1,3})\s+(.+)$", lambda m: f"<h{len(m.group(1))}>{m.group(2)}</h{len(m.group(1))}>", escaped, flags=re.MULTILINE)

    # Horizontal rules
    escaped = re.sub(r"^---+$", "<hr>", escaped, flags=re.MULTILINE)

    # Convert remaining newlines to <br> (but not inside <pre> blocks)
    parts = re.split(r"(<pre>.*?</pre>)", escaped, flags=re.DOTALL)
    for i, part in enumerate(parts):
        if not part.startswith("<pre>"):
            parts[i] = part.replace("\n", "<br>\n")
    escaped = "".join(parts)

    return escaped


def parse_jsonl(filepath):
    """Parse JSONL and return a list of (role, text) tuples for display."""
    turns = []
    seen_ids = set()

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg_type = obj.get("type", "")
            if msg_type not in ("user", "assistant"):
                continue

            message = obj.get("message")
            if not message or not isinstance(message, dict):
                continue

            # Skip meta messages (system injections, command wrappers)
            if obj.get("isMeta", False):
                continue

            content = message.get("content")
            text = extract_text_from_content(content)

            if not text or not text.strip():
                continue

            # Skip system-like messages
            if is_meta_or_system_message(text):
                continue

            # Deduplicate by uuid — some assistant messages stream multiple updates
            # Keep the last one (which has most content) by overwriting
            uuid = obj.get("uuid", f"line-{line_num}")

            # For assistant messages, we may see the same uuid with growing content.
            # We want the longest version.
            role = "human" if msg_type == "user" else "assistant"

            existing_idx = None
            if uuid in seen_ids:
                # Find and replace with longer version
                for i, (r, t, u) in enumerate(turns):
                    if u == uuid:
                        existing_idx = i
                        break
                if existing_idx is not None:
                    if len(text) >= len(turns[existing_idx][1]):
                        turns[existing_idx] = (role, text, uuid)
                    continue

            seen_ids.add(uuid)
            turns.append((role, text, uuid))

    return [(role, text) for role, text, _ in turns]


def generate_html(turns, output_path):
    """Generate a self-contained HTML chat viewer."""

    messages_html = []
    turn_num = 0
    for role, text in turns:
        turn_num += 1
        side = "right" if role == "human" else "left"
        bubble_class = "human-bubble" if role == "human" else "assistant-bubble"
        label = "You" if role == "human" else "Assistant"
        content_html = simple_markdown_to_html(text)

        messages_html.append(f"""
        <div class="message-row {side}">
          <div class="bubble {bubble_class}">
            <div class="bubble-header"><span class="label">{label}</span><span class="turn-num">#{turn_num}</span></div>
            <div class="bubble-body">{content_html}</div>
          </div>
        </div>""")

    all_messages = "\n".join(messages_html)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Conversation Log</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    background: #1a1a2e;
    color: #e0e0e0;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, sans-serif;
    font-size: 15px;
    line-height: 1.5;
  }}
  .container {{
    max-width: 900px;
    margin: 0 auto;
    padding: 20px 16px 40px;
  }}
  h1.title {{
    text-align: center;
    color: #a0a0c0;
    font-size: 18px;
    font-weight: 500;
    padding: 16px 0 24px;
    border-bottom: 1px solid #2a2a4a;
    margin-bottom: 24px;
  }}
  .message-row {{
    display: flex;
    margin-bottom: 16px;
  }}
  .message-row.left {{
    justify-content: flex-start;
  }}
  .message-row.right {{
    justify-content: flex-end;
  }}
  .bubble {{
    max-width: 78%;
    padding: 12px 16px;
    border-radius: 16px;
    word-wrap: break-word;
    overflow-wrap: break-word;
  }}
  .human-bubble {{
    background: #2563eb;
    color: #f0f0ff;
    border-bottom-right-radius: 4px;
  }}
  .assistant-bubble {{
    background: #2a2a3e;
    color: #e0e0e8;
    border-bottom-left-radius: 4px;
    border: 1px solid #3a3a5a;
  }}
  .bubble-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
    font-size: 12px;
    opacity: 0.7;
  }}
  .label {{ font-weight: 600; }}
  .turn-num {{ font-size: 11px; opacity: 0.5; }}
  .bubble-body {{
    font-size: 14px;
    line-height: 1.6;
  }}
  .bubble-body h1, .bubble-body h2, .bubble-body h3 {{
    margin: 12px 0 6px;
    color: #c0c0e0;
  }}
  .bubble-body h1 {{ font-size: 18px; }}
  .bubble-body h2 {{ font-size: 16px; }}
  .bubble-body h3 {{ font-size: 15px; }}
  .bubble-body hr {{
    border: none;
    border-top: 1px solid #444;
    margin: 10px 0;
  }}
  .bubble-body pre {{
    background: #0d0d1a;
    border: 1px solid #3a3a5a;
    border-radius: 8px;
    padding: 12px;
    overflow-x: auto;
    margin: 8px 0;
    font-size: 13px;
    line-height: 1.4;
  }}
  .bubble-body code {{
    font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 13px;
  }}
  .bubble-body code:not(pre code) {{
    background: rgba(255,255,255,0.08);
    padding: 2px 5px;
    border-radius: 4px;
  }}
  .bubble-body strong {{ color: #ffffff; }}
  .bubble-body em {{ font-style: italic; }}
</style>
</head>
<body>
<div class="container">
  <h1 class="title">Conversation Log &mdash; {len(turns)} turns</h1>
  {all_messages}
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)


def main():
    input_file = INPUT_FILE
    output_file = OUTPUT_FILE

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]

    print(f"Parsing {input_file} ...")
    turns = parse_jsonl(input_file)
    print(f"Found {len(turns)} displayable turns ({sum(1 for r,_ in turns if r=='human')} human, {sum(1 for r,_ in turns if r=='assistant')} assistant)")

    print(f"Generating HTML at {output_file} ...")
    generate_html(turns, output_file)
    print("Done.")


if __name__ == "__main__":
    main()
