"""Dump the narration of the Parts to media/script.md (for review), with word counts and estimated minutes.

    script.py            every Part
    script.py 2 4        some Parts
"""
import argparse
import ast

from render import MEDIA, part_files

WPM = 160  # Kokoro at speed 1.0, roughly


def lines(path):
    """Narration strings in source order: first argument of self.say(...) / self.narrate(...)."""
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("say", "narrate"):
            if node.args:
                a = node.args[0]
                text = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else ast.unparse(a)
                out.append((node.lineno, " ".join(text.split())))
    return sorted(out)


def main(nums):
    files = part_files()
    md, total = ["# Narration script\n"], 0
    for n in nums or sorted(files):
        ls = lines(files[n])
        words = sum(len(t.split()) for _, t in ls)
        total += words
        md.append(f"## {files[n].name} — {words} words, ~{words / WPM:.1f} min of speech\n")
        md += [f"- (L{ln}) {t}" for ln, t in ls]
        md.append("")
    md.insert(1, f"Total: {total} words, ~{total / WPM:.1f} min of speech.\n")
    out = MEDIA / "script.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print(f"wrote {out}: {total} words, ~{total / WPM:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Dump the narration of the Parts to media/script.md, with word counts "
                                            "and estimated minutes.")
    p.add_argument("parts", nargs="*", type=int, help="Part numbers (default: every Part)")
    main(p.parse_args().parts)
