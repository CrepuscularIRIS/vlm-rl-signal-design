"""Convert captured, visible ChatGPT response DOM to auditable Markdown.

No browser access. Original HTML remains the source of record.
"""
import re
import sys
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString


def render(node):
    if isinstance(node, NavigableString):
        return str(node)
    tag = node.name
    if tag in {"button", "svg", "script", "style"}:
        return ""
    classes = node.get("class", [])
    if node.get("data-code-block") == "true" and node.find(attrs={"data-math-display": "true"}):
        tex = node.get("data-markdown-copy-text")
        if tex:
            return "\n\n\\[\n" + tex + "\n\\]\n\n"
    copied = node.get("data-markdown-copy-text", "")
    if node.get("data-markdown-copy") == "code-block" and copied.startswith("```"):
        return "\n\n" + copied + "\n\n"
    if node.get("data-code-block") == "true":
        source = node.find(attrs={"data-code-block-source": "true"})
        if source:
            return "\n\n```text\n" + source.get_text().strip("\n") + "\n```\n\n"
    if "katex-display" in classes or "katex" in classes:
        tex = node.find("annotation", encoding="application/x-tex")
        if tex:
            text = tex.get_text()
            return "\n\n\\[\n" + text + "\n\\]\n\n" if "katex-display" in classes else "\\(" + text + "\\)"
    if tag == "table":
        rows = [[render(c).strip().replace("\n", " ").replace("|", "\\|") for c in r.find_all(["th", "td"], recursive=False)] for r in node.find_all("tr")]
        if not rows:
            return ""
        lines = ["| " + " | ".join(r) + " |" for r in rows]
        lines.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
        return "\n\n" + "\n".join(lines) + "\n\n"
    content = "".join(render(c) for c in node.children)
    if tag and re.fullmatch("h[1-6]", tag):
        return "\n\n" + "#" * int(tag[1]) + " " + content.strip() + "\n\n"
    if tag == "a":
        href = node.get("href", "")
        return "[" + content + "](" + href + ")" if href else content
    if tag in {"strong", "b"}:
        return "**" + content + "**"
    if tag in {"em", "i"}:
        return "*" + content + "*"
    if tag == "code":
        return "`" + content + "`"
    if tag == "li":
        return "\n- " + content.strip() + "\n"
    if tag == "br":
        return "\n"
    if tag == "hr":
        return "\n\n---\n\n"
    if tag in {"p", "ul", "ol", "blockquote", "pre"}:
        return "\n\n" + content.strip() + "\n\n"
    return content


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    doc = BeautifulSoup(source.read_text(), "html.parser")
    text = re.sub(r"\n{3,}", "\n\n", render(doc)).strip() + "\n"
    target.write_text(text)
    print(f"{target}: {len(text)} characters")
