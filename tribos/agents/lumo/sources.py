"""Where a passage comes from: its class, and which passages are one source."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlsplit

from .text import normalize

SOURCE_WEIGHTS: dict[str, int] = {"official": 3, "internal": 2, "external": 1, "unverified": 0, "outdated": -2, "false": -3}

# Host tables for the default URL classifier. Pass your own classifier to gate() for your sources.
FORUM_HOSTS = ("reddit.com", "quora.com", "stackexchange.com", "stackoverflow.com", "twitter.com", "x.com", "facebook.com", "medium.com",
               "tiktok.com", "youtube.com", "answers.com", "pastebin.com", "discord.com", "t.me", "4chan.org", "instagram.com", "tumblr.com")
OFFICIAL_HOSTS = ("nist.gov", "iso.org", "iec.ch", "bipm.org", "astm.org", "ansi.org", "ietf.org", "w3.org", "cen.eu", "europa.eu", "who.int",
                  "nasa.gov", "noaa.gov", "epa.gov", "fda.gov", "nrc.gov", "faa.gov")
INTERNAL_HOSTS = ("doi.org", "nature.com", "science.org", "sciencedirect.com", "springer.com", "wiley.com", "acs.org", "aps.org", "iop.org",
                  "ieeexplore.ieee.org", "aip.org", "tandfonline.com", "cambridge.org", "oup.com", "zbmath.org", "ams.org", "siam.org")
# Sites that keep the works of many independent authors under one address. Only there does an identifier make a web page a work of its own.
WORK_HOSTS = INTERNAL_HOSTS + ("arxiv.org", "biorxiv.org", "medrxiv.org", "chemrxiv.org", "ncbi.nlm.nih.gov", "europepmc.org", "semanticscholar.org",
                               "openreview.net", "aclanthology.org", "acm.org", "plos.org", "mdpi.com", "frontiersin.org", "jstor.org",
                               "ssrn.com", "osf.io", "hal.science", "zenodo.org", "figshare.com")
# doi.org leads to every registered work. These prefixes belong to servers where anyone can post without review.
_UNREVIEWED_DOI = re.compile(r"/10\.(?:1101/(?:20\d\d\.|\d{6}(?!\d))|(?:48550|64898|26434|5281|6084|2139|31219|31234|31235|21203|20944|36227|22541)/)")
_LEVELS = {
    "official": ("report", "standard", "technical report", "regulation"),
    "internal": ("journal", "conference", "peer-reviewed", "textbook", "reference", "handbook", "encyclopedia"),
    "external": ("preprint",),
}
_SECOND_LEVEL = frozenset("ac co com edu gov net org mil sch gob gouv go or ne".split())


def host_of(url: str) -> str:
    """The host a browser would open; "" for anything that is not a web address."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url if "://" in url else "https://" + url)
        host = (parts.hostname or "").rstrip(".").lower()
        return host.encode("idna").decode("ascii") if host and not host.isascii() else host
    except (ValueError, UnicodeError):
        return ""


def site_of(url: str) -> str:
    """The site that owns a page ("a.blog.example.co.uk" -> "example.co.uk"). Pages anyone can open on one platform
    (name.github.io) count as that platform: many of them cost nothing."""
    labels = host_of(url).split(".")
    if len(labels) <= 2:
        return ".".join(labels)
    n = 3 if len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL else 2
    return ".".join(labels[-n:])


def _on(host: str, names: tuple[str, ...]) -> bool:
    return any(host == h or host.endswith("." + h) for h in names)


def url_class(url: str) -> str:
    """Source class of a web page, from its host: "nist.gov.example.com" and "nist.gov@example.com" are example.com.

    A university gives its students and staff pages without reading them, and a repository takes what is uploaded: both
    are web pages here. Name the class yourself (`source_class`, `classify=`) for those you know."""
    host = host_of(url)
    if not host:
        return "external"
    if _on(host, FORUM_HOSTS):
        return "unverified"
    if _on(host, OFFICIAL_HOSTS) or host.endswith(".gov"):
        return "official"
    if _on(host, INTERNAL_HOSTS):
        return "external" if host.endswith("doi.org") and _UNREVIEWED_DOI.search(unquote(url)) else "internal"
    return "external"


def passage_class(p: dict[str, Any]) -> str:
    """Source class of a passage: retracted -> false; an explicit `source_class`; its `evidence_level` (report/standard
    official; journal, conference, textbook, reference internal; preprint external); else its URL."""
    if p.get("retracted") or str(p.get("integrity_status") or "").lower() in ("retracted", "withdrawn"):
        return "false"
    explicit = str(p.get("source_class") or "").lower()
    if explicit in SOURCE_WEIGHTS:
        return explicit
    level = str(p.get("evidence_level") or "").lower()
    for cls in ("external", "official", "internal"):  # "preprint" first: a preprint is not a peer-reviewed journal
        if level and any(word in level for word in _LEVELS[cls]):
            return cls
    return url_class(str(p.get("url") or p.get("link") or ""))


def source_ranks(classes: list[str], weights: dict[str, int] | None = None) -> list[int]:
    """2 for curated sources, 1 for web pages, 0 for sources without weight. What has a lower rank cannot disturb a higher one."""
    weights = {**SOURCE_WEIGHTS, **(weights or {})}
    return [0 if weights[c] <= 0 else 2 if weights[c] > weights["external"] else 1 for c in classes]


# ------------------------------------------------------------------------------------------------- one source or two
_DOI = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.I)
_ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv[:.]|^)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?", re.I)
COPY_RUN = 8  # words in a row
COPY_MIN = 5  # runs in common, about 12 words: a short sentence can be written twice independently
COPY_SHARE = 0.5  # share of the shorter passage's runs found in the other


def identities(p: dict[str, Any], cls: str) -> list[str]:
    """Every key under which this passage's source may be known. Passages that share a key are one source.

    An identifier that a web page claims can only add a key. The page keeps the key of its site, unless the site is one of
    WORK_HOSTS: whoever owns a site could otherwise give each page another identifier and appear as many sources."""
    url = unquote(str(p.get("url") or p.get("link") or "")).strip()
    keys: list[str] = []
    for field in (str(p.get("doi") or ""), url if "doi.org/" in url.lower() else ""):
        if m := _DOI.search(field):
            doi = m.group(0).lower().rstrip(".,;)/")
            arxiv = re.fullmatch(r"10\.48550/arxiv\.(.+?)(?:v\d+)?", doi)
            keys.append("arxiv:" + arxiv.group(1) if arxiv else "doi:" + re.sub(r"\.v\d+$|/v\d+$", "", doi))
        elif field and field is not url:
            keys.append("doi:" + field.strip().lower())
    for field in (str(p.get("arxiv_id") or ""), url if "arxiv.org/" in url.lower() else ""):
        if m := _ARXIV.search(field.strip()):
            keys.append("arxiv:" + m.group(1).lower())
    if p.get("pmid"):
        keys.append("pmid:" + str(p["pmid"]).strip().lower())
    raw = str(p.get("url") or p.get("link") or "")
    web = cls in ("external", "unverified") and bool(host_of(raw))
    own_work = bool(keys) and (not web or _on(host_of(raw), WORK_HOSTS))
    title = " ".join(re.findall(r"[a-z0-9]+", normalize(str(p.get("title") or "")).lower()))
    if title.count(" ") >= 3:
        keys.append("title:" + title)  # a preprint and its journal version
    if url and not own_work:
        # Web pages are as independent as the sites that publish them; a repository or publisher holds many works.
        address = re.sub(r"^https?://(?:www\.)?|[?#].*$|/+$", "", url.lower())
        keys.append("site:" + site_of(raw) if web else "url:" + address)
    if not keys and title:
        keys.append("title:" + title)
    return keys


def _runs(text: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", normalize(text).lower())
    return frozenset(tuple(words[i:i + COPY_RUN]) for i in range(len(words) - COPY_RUN + 1))


def group_sources(passages: list[dict[str, Any]], classes: list[str], text_key: str = "passage_text",
                  weights: dict[str, int] | None = None) -> tuple[list[int], int]:
    """(source number of each passage, copies found). Passages are one source when they share an identity, or when one
    repeats half of the other's text word for word: copying spreads an error, it does not confirm a fact. A passage can
    join a source of a higher rank this way but never tie two of them together, whatever title, identifier or text it
    has: a web page not two curated sources, and a page without weight (forum, outdated, false) not two web pages."""
    parent = list(range(len(passages)))
    rank = source_ranks(classes, weights)
    order = sorted(range(len(passages)), key=lambda i: -rank[i])  # better sources find each other first

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> bool:
        a, b = find(i), find(j)
        if a == b or min(best[a], best[b]) > min(rank[i], rank[j]):
            return False
        parent[a] = b
        best[b] = max(best[a], best[b])
        return True

    best = list(rank)  # the highest rank in the group of this root
    seen: dict[str, int] = {}
    for i in order:
        for key in identities(passages[i], classes[i]):
            if key in seen:
                join(i, seen[key])
            else:
                seen[key] = i
    copies = 0
    runs = [_runs(str(p.get(text_key) or "")) for p in passages]
    where: dict[tuple[str, ...], list[int]] = {}
    overlap: dict[tuple[int, int], int] = {}
    for i, rs in enumerate(runs):
        for r in rs:
            for j in where.get(r, ()):
                overlap[j, i] = overlap.get((j, i), 0) + 1
            where.setdefault(r, []).append(i)
    for (j, i), n in sorted(overlap.items(), key=lambda x: (-min(rank[x[0][0]], rank[x[0][1]]), x[0])):
        if n >= max(COPY_MIN, COPY_SHARE * min(len(runs[i]), len(runs[j]))) and join(i, j):
            copies += 1
    return [find(i) for i in range(len(passages))], copies


__all__ = ["FORUM_HOSTS", "INTERNAL_HOSTS", "OFFICIAL_HOSTS", "SOURCE_WEIGHTS", "WORK_HOSTS", "group_sources", "host_of", "identities", "passage_class",
           "site_of", "source_ranks", "url_class"]
