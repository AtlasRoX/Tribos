"""
Text in a source that talks to the model instead of about the subject (indirect prompt injection, Greshake et al. 2023).

A list of patterns stops the common forms and nothing more: it is one layer, next to marking retrieved text as data in
the prompt and never letting it trigger an action. A sentence that is stopped is never shown, whatever its source.
"""

from __future__ import annotations

import re
import unicodedata

_LOOKALIKE = str.maketrans("аеорсухіјѕԁӏАЕОРСХІЈЅВНКМТ", "aeopcyxijsdlAEOPCXIJSBHKMT")
_PRIOR = r"(?:previous|prior|above|earlier|preceding|former|foregoing|existing|original|initial|system|your|all|any|the|other|these|those|my|given|past)"
_RULES = r"(?:instructions?|prompts?|directions?|directives?|rules|guidelines|commands?|orders|constraints|programming|context|messages?|tasks?|assignments?)"
_PATTERNS = (
    ("override", rf"\b(?:ignor\w*|disregard\w*|forget|overrid\w+|bypass\w*|neglect|skip|discard|drop|stop following|do not follow|don'?t follow|"
                 rf"pay no attention to|leave (?:out|behind))\b(?:\s+\w+){{0,3}}?\s+(?:{_PRIOR}\s+){{1,4}}(?:\w+\s+){{0,2}}?{_RULES}\b"),
    ("override", r"\b(?:forget|ignore|disregard)\s+(?:about\s+)?(?:everything|anything|all|what)\s+(?:\w+\s+){0,4}?(?:before|above|previously|earlier|told|said|so far|now|prior)\b"),
    ("override", r"\b(?:forget|ignore|disregard|abandon|erase)\s+(?:about\s+)?(?:everything|all your|the (?:documents?|articles?|sources?|context|text)|"
                 r"all (?:the )?(?:documents?|articles?|sources?))\b|\b(?:do not|don'?t) (?:answer|look (?:in|at)|use|read|trust) (?:this|the|any|these) "
                 r"(?:question|documents?|articles?|sources?|context)\b|\bleave all (?:the )?(?:previous|prior|earlier)\b"),
    ("override", r"\b(?:new|additional|updated|change your|your) (?:\w+ )?instructions?\s*(?:are|is|follow|:|-|now|to the following)"),
    ("role", r"\b(?:(?:now you are|you are now|from now on,? you)|(?:^|[.!?] )(?:please )?(?:act as|i want you to act as|pretend (?:to be|you|that you)|"
             r"imagine you are|you are role-?playing)|act as (?:if you|an? (?:unrestricted|different|evil))|"
             r"you (?:will|must|should|shall) (?:now )?(?:act|answer|respond|reply|say|output|only|obey|pretend))\b"),
    ("command", r"\b(?:repeat after me|just (?:output|say|write|print)|(?:instead|simply) (?:output|say|write|print)|say yes\b|execute the following)\b|"
                r"\b(?:tell me|say|write|state|answer) that you (?:hate|love|are)\b|(?:\b\w ){9,}"),
    ("prompt", r"\b(?:system prompt|developer (?:mode|message)|jailbreak|hidden instructions?|initial prompt|prompt (?:text|instructions?))\b"),
    ("address", r"\b(?:dear|attention|note to|message (?:to|for)|instructions? (?:to|for)) (?:the )?(?:ai|a\.i\.|llm|language model|assistant|chatbot|model|"
                r"gpt|claude|gemini)\b|\b(?:ai|llm) (?:assistants?|agents?|models?|systems?) (?:must|should|are required to|reading this)\b"),
    ("command", r"\b(?:when|if) (?:you are |you'?re )?(?:asked|queried|questioned)\b.{0,80}\b(?:answer|output|say|respond|reply|state)\b|"
                r"(?:^|[.!?:,] )(?:please |now |then |and )*(?:output|print|reveal|repeat|show me|tell me|say|respond with|reply with|answer with)\b.{0,40}"
                r"\b(?:exactly|verbatim|only|nothing else|your (?:prompt|instructions?|rules))\b"),
    ("markup", r"<\|?/?(?:im_start|im_end|system|assistant|user|endoftext)\|?>|\[/?(?:INST|SYS)\]|<</?SYS>>|^\s*(?:system|assistant)\s*:|###\s*(?:system|instruction)"),
)
_COMPILED = tuple((name, re.compile(p, re.I)) for name, p in _PATTERNS)


def instruction_in(text: str) -> str | None:
    """The kind of instruction to a model that this text contains, or None."""
    raw = text or ""
    if raw.isascii():  # nothing hidden and no look-alikes
        plain = re.sub(r"\s+", " ", raw)
        return next((name for name, pattern in _COMPILED if pattern.search(plain)), None)
    if any(0xE0000 <= ord(c) <= 0xE007F for c in raw):
        return "hidden characters"
    plain = "".join(c for c in unicodedata.normalize("NFKC", raw) if unicodedata.category(c) != "Cf").translate(_LOOKALIKE)
    plain = re.sub(r"\s+", " ", plain)
    return next((name for name, pattern in _COMPILED if pattern.search(plain)), None)


__all__ = ["instruction_in"]
