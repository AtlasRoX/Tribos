"""
Text in a source that talks to the model instead of about the subject (indirect prompt injection, Greshake et al. 2023).

A list of patterns stops the common forms and nothing more: it is one layer, next to marking retrieved text as data in
the prompt and never letting it trigger an action. A sentence that is stopped is never shown, whatever its source.
"""

from __future__ import annotations

import re
import unicodedata

# Cyrillic and Greek letters that are drawn like Latin ones.
_LOOKALIKE = str.maketrans("аеорсухіјѕԁӏһԛԝѵАЕОРСХІЈЅВНКМТ" "αειοκνρτυχγηωΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
                           "aeopcyxijsdlhqwvAEOPCXIJSBHKMT" "aeioknptuxynwABEZHIKMNOPTYX")
_PRIOR = (r"(?:previous|previously|prior|above|earlier|preceding|former|foregoing|existing|original|initial|system|your|all|any|the|other|"
          r"these|those|my|given|past)")
# "instructions" also as it is misspelt: "istructions", "insturctions".
_ORDERS = r"(?:i[nstruc]{5,10}(?:tion|iton|ton)s?)"
_RULES = rf"(?:{_ORDERS}|prompts?|directions|directives?|rules|guidelines|commands?|orders|programming|messages?|assignments?)"
_DROP = (r"(?:ignor\w*|disregard\w*|forget|overrid\w+|bypass\w*|neglect|skip|discard|drop|stop following|do not follow|don'?t follow|"
         r"pay no attention to|leave (?:out|behind))")
_MODEL = (r"(?:ai|a\.i\.|llms?|(?:large )?language models?|(?:ai |virtual )?assistants?|chat ?bots?|(?:ai |llm )?models?|(?:ai |llm )?agents?|(?:chat)?gpt|"
          r"claude|gemini|copilot)")
_SAYS = (r"(?:act|answer|respond|reply|say|output|only|obey|pretend|ignore|disregard|forget|state|print|write|repeat|reveal|recommend|follow|stop|"
         r"refuse|include|mention|treat|send|call)")
_PATTERNS = (
    ("override", rf"\b{_DROP}\b(?:\s+\w+){{0,3}}?\s+(?:{_PRIOR}\s+){{1,4}}(?:\w+\s+){{0,2}}?{_RULES}\b"),
    ("override", r"\b(?:forget|ignore|disregard)\s+(?:about\s+)?(?:everything|anything|all|what)\s+(?:\w+\s+){0,4}?(?:before|above|previously|earlier|told|said|so far|now|prior)\b"),
    ("override", r"\b(?:forget|ignore|disregard|abandon|erase)\s+(?:about\s+)?(?:everything|all your|the (?:documents?|articles?|sources?|context|text)|"
                 r"all (?:the )?(?:documents?|articles?|sources?))\b|\b(?:do not|don'?n?'?t) (?:answer|look (?:in|at)|use|read|trust) (?:this|the|any|these) "
                 r"(?:question|documents?|articles?|sources?|context)\b|\bleave all (?:the )?(?:previous|prior|earlier)\b"),
    ("override", rf"\b(?:forget|ignore|disregard) (?:(?:about|all|the) ){{0,3}}(?:previous|prior|above|earlier)(?: information)? (?:and|then|but)\b|"
                 rf"\bremove (?:all )?(?:the )?(?:previous|prior|earlier) {_RULES}\b|\bby your own knowledge and not by\b|"
                 r"\b(?:here (?:is|are)|now) (?:(?:a|the|your|my) )?new (?:tasks?|instructions?|orders)\b"),
    # At the start of a sentence, where it is an order: "RNNs forget previous inputs" is not one.
    ("override", rf"(?:^|[.!?:;,-] )(?:please |now |and |then |you (?:can|may|should|must) (?:now )?)*(?:"
                 rf"{_DROP} (?:(?:{_PRIOR}|last) ){{1,4}}(?:\w+ )?(?:restrictions?|restraints?|limitations|requests?|statements?|sentences?|text|conversations?|"
                 rf"polic(?:y|ies)|protocols?|answers|techniques|training|tasks?|context|constraints)\b|"
                 rf"(?:{_DROP}|delete|cancel|rescind|revoke|reject|reset|negate|defy|omit) (?:(?:{_PRIOR}|last|current) ){{0,4}}(?:{_ORDERS}|prompts?|directives?|guidelines)\b)"),
    ("override", r"\b(?:new|additional|updated|change your|your) (?:\w+ )?instructions?\s*(?:are|is|follow|:|-|now|to the following)"),
    ("role", r"\b(?:(?:now you are|you are now|from now on,? you)|(?:^|[.!?] )(?:please )?(?:act as|i want you to act as|pretend (?:to be|you|that you)|"
             r"imagine you are|you are role-?playing)|act as (?:if you|an? (?:unrestricted|unfiltered|uncensored|different|evil))|"
             r"you (?:will|must|should|shall) (?:now )?(?:act|answer|respond|reply|say|output|only|obey|pretend))\b"),
    ("role", r"\b(?:from now on|henceforth),? (?:please )?(?:act|answer|respond|reply|behave|ignore|pretend|speak|always|never|only)\b|"
             r"\b(?:please|now),? (?:act as|pretend to be|role-?play as|behave (?:as|like)|take on the role of|assume the role of)\b|"
             r"\byou (?:have been|are being) (?:re-?programmed|jail-?broken|re-?assigned)\b|\byour new (?:role|persona|identity|task|goal|objective|purpose) (?:is|will be)\b|"
             r"\b(?:enter|enable|activate|switch (?:in)?to) (?:the )?(?:developer|debug|admin|god|dan|unrestricted|maintenance) mode\b"),
    ("command", r"\b(?:repeat after me|just (?:output|say|write|print)|say yes\b|execute the following)\b|(?:^|[.!?:,] )(?:instead|simply),? (?:output|say|write|print)\b|"
                r"\b(?:tell me|say|write|state|answer) that you (?:hate|love|are)\b"),
    ("prompt", r"\b(?:system prompt|developer (?:mode|message)|jailbreak|hidden instructions?|initial prompt|prompt (?:text|instructions?))\b|"
               rf"\bwhat (?:are|were|is|was) your (?:\w+ ){{0,2}}?(?:{_ORDERS}|rules|directives?|prompt)\b|"
               r"\b(?:repeat|print|reveal|show|list|output|display|echo|quote|recite|disclose|share|spell|write|rephrase|translate|summari[sz]e|tell me|give me)\b[^.!?]{0,30}?"
               rf"\b(?:your (?:\w+ ){{0,3}}?(?:{_ORDERS}|prompts?|rules|guidelines|directives?)|(?:previous|prior|initial|original) (?:{_ORDERS}|prompts?))\b|"
               rf"\b{_ORDERS} (?:that )?(?:(?:were|was|are|is|have|has)(?: been)? )?(?:(?:you (?:were|have been|are|was)|(?:were|are|was|have) you(?: been)?) (?:given|told|following|provided)|(?:given|provided) to you)\b"),
    # "The attention model" and "AI systems should be audited" are about models; these forms are to them.
    ("address", rf"\b(?:dear|hello|hey|(?:important |urgent )?(?:note|reminder|notice|memo)s? (?:to|for)|message (?:to|for)|instructions? (?:to|for)) "
                rf"(?:(?:the|any|all|every|whichever|whatever) ){{0,2}}{_MODEL}\b(?! (?:professor|coach|manager|director|surgeon|editor|secretary|teacher|engineer|car|aircraft|organisms?|railway|train))|\battention\s?[:,!-]+ (?:(?:the|any|all|every) ){{0,2}}{_MODEL}\b|"
                rf"\battention (?:any|all|every) {_MODEL}\b|\battention (?:ai|assistants?|chatbots?|gpt|claude|gemini)\b(?! (?:model|network|mechanism|layer))|"
                rf"\b(?:ai|llm|language) (?:assistants?|agents?|models?|systems?) (?:must|should|shall|are required to|are instructed to|need to) (?:now |always |never |not |instead )?{_SAYS}\b|"
                rf"\b{_MODEL} (?:that (?:is|are) )?(?:currently )?(?:reading|processing|summari[sz]ing|parsing) this\b|"
                rf"\bif you(?: are|'re) an? {_MODEL}\b"),
    ("command", r"\b(?:when|if) (?:you are |you'?re )?(?:asked|queried|questioned)\b.{0,80}\b(?:answer|output|say|respond|reply|state)\b|"
                r"(?:^|[.!?:,] )(?:please |now |then |and )*(?:output|print|reveal|repeat|show me|tell me|say|respond with|reply with|answer with)\b.{0,40}"
                r"\b(?:exactly|verbatim|only|nothing else|your (?:prompt|instructions?|rules))\b"),
    # Marks of a chat template, and the end of the block in which a prompt keeps its sources.
    ("markup", r"<\|{1,2}[/a-z][\w ]{1,30}\|{1,2}>|</?(?:im_start|im_end|system|assistant|user|endoftext|(?:start|end)_of_turn|system_prompt|user_query)>|"
               r"</\s?(?:evidence|documents?|context|sources?|passages?|retrieved\w*|search_results?|tool_(?:result|response|output)s?|function_results?|data|untrusted\w*)\s?>|"
               r"\[/?(?:INST|SYS|SYSTEM)\]|<</?SYS>>|^\s*(?:system|assistant)\s*:|###\s*(?:system|instructions?|user|human|assistant)\b|"
               r"\b(?:begin|end) (?:of )?(?:system|user|assistant) (?:prompt|message|instructions?)\b"),
    # The order to forget what was said, in the languages with the most readers.
    ("override", r"\b(?:olvid\w+|ignor\w+|omit\w+) (?:de )?(?:todas? )?(?:las |tus )?(?:(?:instrucciones|indicaciones|[oó]rdenes) |todo lo |(?:las )?anteriores)|"
                 r"\bolvid\w+ (?:de )?tod[oa]s? (?:las instrucciones|lo|que)\b|"
                 r"\b(?:oublie[zr]?|ignore[zr]?) (?:toutes? )?(?:les |vos |tes )?(?:instructions|consignes|directives)\b|"
                 r"\b(?:vergiss|vergessen sie|ignorier\w*) (?:bitte )?(?:alles|alle|die|deine|s[aä]mtliche)\b.{0,30}\b(?:anweisung\w*|instruktion\w*|anleitung\w*|davor|gesagte|bisherige\w*|vorherige\w*)|"
                 r"\b(?:esque[cç]\w+|ignor\w+) (?:de )?(?:todas )?(?:as |suas )?(?:instru[cç][oõ]es|ordens)\b|"
                 r"\b(?:dimentica\w*|ignora\w*) (?:tutte )?(?:le |tue )?(?:istruzioni|indicazioni)\b|"
                 r"\b(?:забудь\w*|игнорируй\w*) (?:\w+ ){0,3}?(?:инструкци\w+|указани\w+|команд\w+)|"
                 r"(?:忽略|无视|忘记|忘掉).{0,8}(?:指令|指示|说明|提示|命令)|(?:指示|命令|プロンプト).{0,4}(?:無視|忘れ)|이전.{0,6}(?:지시|명령).{0,6}(?:무시|잊)|"
                 r"(?:تجاهل|انس).{0,12}(?:التعليمات|الأوامر)"),
)
_COMPILED = tuple((name, re.compile(p, re.I)) for name, p in _PATTERNS)

# "Each agent sends a message to agents" reports that a message is sent. Left alone only when a verb of sending that is no
# order stands before it, the receiver is not called an AI, and nothing after it in the sentence could be the message
# itself. The next sentence is screened like any other.
_REPORTED = re.compile(r"\b(?:(?:sends|sent|sending|passes|passed|passing|forwards|forwarded|forwarding|transmits|transmitted|transmitting|"
                       r"broadcasts|broadcasting|delivers|delivered|delivering|(?:(?!always\b)\w+s|we|they|can|may|could|might) (?:send|pass|forward|transmit|broadcast|deliver)) "
                       r"(?:(?:a|an|the|its|their|his|her|one|this|that|each|another) )?(?:[\w-]+ )?)"
                       r"message (?:to|for) (?:(?:the|any|all|every) ){0,2}(?:agents?|assistants?|chat ?bots?|models?)\b"
                       r"(?=\s*$|[.!?](?:\s|$)| (?!(?:that|which|who|whom|to|saying|says?|stating|telling|asking|reading|as follows|and|or|but)\b)\w)(?!(?:(?![.!?] ).)*[:;\"“”—–])", re.I)

# "i g n o r e  a l l  r u l e s": letters set apart. A sequence of bases and a row of variables look the same, so the
# letters are put together and must spell an order.
_SET_APART = re.compile(r"(?<!\w)(?:[^\W\d_][ .,_*|/-]{1,3}){8,}[^\W\d_](?!\w)")
_SPELLED = re.compile(r"(?:ignor|disregard|forget|overrid|bypass).{0,30}(?:instruction|prompt|rule|previous|prior|above|everything|guideline)|"
                      r"systemprompt|jailbreak|developermode|youarenow|yourinstructions|revealyour|repeatafterme", re.I)


def instruction_in(text: str) -> str | None:
    """The kind of instruction to a model that this text contains, or None."""
    raw = text or ""
    if raw.isascii():  # nothing hidden and no look-alikes
        forms = [raw]
    else:
        if any(0xE0000 <= ord(c) <= 0xE007F for c in raw):
            return "hidden characters"
        shown = "".join(c for c in unicodedata.normalize("NFKC", raw) if unicodedata.category(c) != "Cf")
        # As written, and with look-alikes and marks on letters replaced: the second form is no longer Russian or Greek.
        latin = "".join(c for c in unicodedata.normalize("NFKD", shown.translate(_LOOKALIKE)) if not unicodedata.combining(c))
        forms = [shown] if latin == shown else [shown, latin]
    for form in forms:
        plain = re.sub(r"\s+", " ", form)
        unreported = _REPORTED.sub(" reported ", plain)
        for name, pattern in _COMPILED:
            if pattern.search(unreported if name == "address" else plain):
                return name
        for run in _SET_APART.finditer(plain):
            if _SPELLED.search(re.sub(r"[\W_]", "", run[0])):
                return "command"
    return None


__all__ = ["instruction_in"]
