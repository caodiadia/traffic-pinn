"""Convert inline LaTeX in Markdown to plain-text formulas."""

from __future__ import annotations

import re


def convert_latex_expr(expr: str) -> str:
  expr = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", expr)
  expr = re.sub(r"\\text\{([^}]+)\}", r"\1", expr)
  expr = re.sub(r"\\mathcal\{([^}]+)\}", r"\1", expr)
  expr = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", expr)
  expr = re.sub(r"\\mathbb\{([^}]+)\}", r"\1", expr)
  expr = re.sub(r"\\bar\s+([a-zA-Z]+)", r"\1_bar", expr)
  expr = re.sub(r"\\bar\{([^}]+)\}", r"\1_bar", expr)
  expr = re.sub(r"\\in\b", "∈", expr)
  expr = re.sub(r"\\times", "×", expr)
  expr = re.sub(r"\\cdot", "·", expr)
  expr = re.sub(r"\\ldots", "...", expr)
  expr = re.sub(r"\\le\b", "≤", expr)
  expr = re.sub(r"\\sim\b", "~", expr)
  expr = re.sub(r"\\left", "", expr)
  expr = re.sub(r"\\right", "", expr)
  expr = re.sub(r"_\{([^}]+)\}", r"_\1", expr)
  expr = re.sub(r"\^\{([^}]+)\}", r"^\1", expr)
  replacements = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\eta": "η",
    r"\lambda": "λ",
    r"\phi": "φ",
    r"\theta": "θ",
    r"\varepsilon": "ε",
    r"\epsilon": "ε",
    r"\eps": "ε",
    r"\sum": "Σ",
    r"\|": "|",
  }
  for k, v in replacements.items():
    expr = expr.replace(k, v)
  expr = expr.replace("{", "").replace("}", "")
  expr = re.sub(r"\\,", " ", expr)
  expr = re.sub(r"\\", "", expr)
  return expr.strip()


def latex_to_plain(text: str) -> str:
  text = re.sub(r"\\\((.+?)\\\)", lambda m: convert_latex_expr(m.group(1)), text)
  text = re.sub(r"\\\[(.+?)\\\]", lambda m: convert_latex_expr(m.group(1)), text)
  return text


def plainify_markdown(text: str) -> str:
  """Convert LaTeX math in markdown; leave ``` code fences unchanged."""
  out: list[str] = []
  in_fence = False
  for line in text.splitlines():
    if line.strip().startswith("```"):
      in_fence = not in_fence
      out.append(line)
      continue
    out.append(latex_to_plain(line) if not in_fence else line)
  return "\n".join(out) + ("\n" if text.endswith("\n") else "")
