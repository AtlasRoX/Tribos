"""Repair of Markdown and LaTeX delimiters that a cut-off answer left open."""

from __future__ import annotations

import re


def repair_unclosed_delimiters(text: str) -> str:
    """Repair unclosed KaTeX / Markdown delimiters that cause frontend rendering truncation."""
    t = text.rstrip()
    if not t:
        return t

    # 1. Unclosed triple backticks
    code_fences = t.count("```")
    if code_fences % 2 != 0:
        t += "\n```"

    # 2. Unclosed display math $$
    # Filter out escaped \$$
    dollar_blocks = re.findall(r"(?<!\\)\$\$", t)
    if len(dollar_blocks) % 2 != 0:
        t += "\n$$"

    # 3. Unclosed inline math $
    # Count unescaped single $ that are not part of $$
    # Replace $$ with a placeholder temporarily to count isolated single $
    temp = re.sub(r"(?<!\\)\$\$", "___DISPLAY_MATH___", t)
    single_dollars = re.findall(r"(?<!\\)\$", temp)
    if len(single_dollars) % 2 != 0:
        t += "$"

    # 4. Unclosed LaTeX environments like \begin{aligned}, \begin{cases}, \begin{matrix}
    open_envs = re.findall(r"\\begin\{([a-zA-Z*]+)\}", t)
    close_envs = re.findall(r"\\end\{([a-zA-Z*]+)\}", t)
    for env in reversed(open_envs):
        if open_envs.count(env) > close_envs.count(env):
            t += f"\n\\end{{{env}}}"
            close_envs.append(env)

    return t
