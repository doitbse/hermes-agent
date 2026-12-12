"""Render agent markdown into Slack Block Kit blocks.

Opt-in (``slack.extra.rich_blocks: true``) alternative to the flat mrkdwn
``text`` payload produced by :meth:`SlackAdapter.format_message`.  Block Kit
gives us real structural primitives — section headers, dividers, and true
*nested* lists via ``rich_text`` — that plain mrkdwn can only approximate.

Design constraints (why this module is deliberately conservative):

* **Markdown pipe-tables render as native ``table`` blocks** — real grid
  cells with per-column alignment and inline-formatted ``rich_text`` content.
  A table that exceeds Slack's limits (100 rows / 20 cols / 10k aggregate
  cell chars) or won't parse falls back to aligned monospace
  ``rich_text_preformatted`` so a large table never breaks the message.
* **Slack caps a message at 50 blocks**, a ``section``/text object at 3000
  characters, the aggregate text of a ``rich_text``-bearing message at ~12k and
  renders one ``table`` per message.  :func:`render_block_batches` packs the
  blocks into as many messages as those limits need; :func:`render_blocks`
  (for callers that cannot split, e.g. ``chat.update``) returns ``None`` when
  one message is not enough, so the caller falls back to the plain-text path.
  A rich render is a nice-to-have; it must never lose a message.
* **Every blocks payload MUST ship a ``text`` fallback.**  Slack uses it for
  notifications, screen readers, and old clients.  This module only builds the
  ``blocks`` list; the adapter pairs it with the existing mrkdwn string.

The renderer never raises: any unexpected input degrades to ``None`` (caller
uses plain text).  It is a pure function of its input — no Slack client, no
adapter state — so it is trivially unit-testable.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

# Slack Block Kit hard limits (https://docs.slack.dev/reference/block-kit/blocks)
MAX_BLOCKS = 50
MAX_SECTION_TEXT = 3000
MAX_HEADER_TEXT = 150
# Native table block limits (https://docs.slack.dev/reference/block-kit/blocks/table-block)
MAX_TABLE_ROWS = 100
MAX_TABLE_COLS = 20
MAX_TABLE_CHARS = 10000  # aggregate across all cells
# Once any rich_text block is present, Slack rejects the message (msg_blocks_too_long) when the
# aggregate text of ALL blocks, link URLs included, exceeds ~13.2k chars; sections alone are not
# capped this way. Over budget, the blocks are split across several messages.
MAX_RICH_TEXT_MESSAGE_CHARS = 12000

Block = dict[str, Any]

# ----------------------------------------------------------------------------
# Line classification
# ----------------------------------------------------------------------------

_HR_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_HEADER_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)+\|?\s*$")


def _is_list_line(line: str) -> bool:
    """True if ``line`` is a markdown list item (bullet or ordered)."""
    return bool(_BULLET_RE.match(line) or _ORDERED_RE.match(line))


def _is_block_start(lines: list[str], i: int) -> bool:
    """True if ``lines[i]`` opens a fence, rule, header, quote, or pipe table."""
    line = lines[i]
    return bool(
        _FENCE_RE.match(line)
        or _HR_RE.match(line)
        or _HEADER_RE.match(line)
        or _QUOTE_RE.match(line)
        or ("|" in line and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]))
    )


def _indent_level(spaces: str) -> int:
    """Map leading whitespace to a nesting level (2 spaces or 1 tab per level)."""
    width = 0
    for ch in spaces:
        width += 4 if ch == "\t" else 1
    return min(width // 2, 5)  # Slack rich_text_list supports up to indent 5


# ----------------------------------------------------------------------------
# Inline markdown → rich_text elements
# ----------------------------------------------------------------------------

# Order matters: code first (opaque), then links, then emphasis.
# CommonMark code span: group 1 is the backtick run, closed by a run of the same length;
# group 2 is the raw inner text (read it via ``_inline_code_text``).
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)")
# A label may hold one level of balanced brackets: ``[posts/[postId]/route.ts](url)``
# (Next.js / SvelteKit dynamic-route paths) is a link, not literal text.
_LINK_LABEL = r"\[((?:[^\[\]\n]|\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\])+)\]"
_LINK_RE = re.compile(r"(?<!!)" + _LINK_LABEL + r"\(([^()\s]+(?:\([^()]*\)[^()\s]*)*)\)")
# Slack mrkdwn autolink: <scheme:target> or <scheme:target|label>.
_SLACK_LINK_RE = re.compile(
    r"<([a-zA-Z][a-zA-Z0-9+.\-]*:[^>|]+)(?:\|([^>]+))?>"
)
# Slack mention tokens carry no scheme: <@U…> (user), <#C…> (channel, with an
# optional |name label), <!subteam^S…> (usergroup) and <!here|!channel|!everyone>
# (broadcast). rich_text does not interpret mrkdwn, so these must become
# user/channel/broadcast/usergroup elements — as plain text Slack renders the
# token literally.
_SLACK_MENTION_RE = re.compile(
    r"<(@[A-Z0-9]+|#[A-Z0-9]+|!subteam\^[A-Z0-9]+|!(?:here|channel|everyone))(?:\|[^>]*)?>"
)
# Emphasis regexes are alternations; the span is always ``m.group(m.lastindex)``.
# A closer never directly precedes another delimiter char, so ``***x***`` is bold(italic(x)).
_BOLD_RE = re.compile(
    r"\*\*(.+?)\*\*(?!\*)"
    r"|(?<![\w\*_\[/])__(?=\S)((?:(?!__).)+?)(?<=\S)__(?![\w\*_\]/(]|\.\w)"
)
# `_` never opens/closes intraword (CommonMark), so snake_case stays literal; `[`/`]` also
# bound it so ``[posts/[_id_]/route.ts](url)`` doesn't split on ``_id_``.
_ITALIC_RE = re.compile(
    r"(?<![\*_])\*(?![\*_\s])(.+?)(?<![\*_\s])\*(?![\*_])"
    r"|(?<![\w\*_\[/])_(?![\*_\s])(.+?)(?<![\*_\s])_(?![\w\*_\]/]|\.\w)"
)
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_EMPHASIS = ((_BOLD_RE, "bold"), (_STRIKE_RE, "strike"), (_ITALIC_RE, "italic"))
# Opaque tokens are swapped for \x00<index>\x00 before emphasis parsing; a raw
# NUL in the input is shielded too so it can never forge a placeholder.
_CODE_OR_NUL_RE = re.compile(_INLINE_CODE_RE.pattern + r"|\x00")
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
_SINGLE_TICK_SPAN_RE = re.compile(r"`[^`]+`")


def _inline_code_text(m: re.Match) -> str:
    """Code text of an ``_INLINE_CODE_RE`` match: a multi-backtick span drops one padding
    space per side (CommonMark 6.1), so ```` `x` ```` is ```x```."""
    fence, inner = m.group(1), m.group(2)
    if len(fence) > 1 and len(inner) >= 2 and inner[0] == inner[-1] == " " and inner.strip(" "):
        return inner[1:-1]
    return inner


def mrkdwn_code(code: str) -> str:
    """Single-backtick mrkdwn span for ``code``. mrkdwn has no multi-backtick spans, so an
    inner backtick would close the span early and flip code/prose parity for the rest of the
    line: ```x``` passes through as-is, any other backtick becomes ``'``."""
    if _SINGLE_TICK_SPAN_RE.fullmatch(code):
        return code
    return "`" + code.replace("`", "'") + "`"


def mrkdwn_code_span(m: re.Match) -> str:
    """mrkdwn for an ``_INLINE_CODE_RE`` match; single-backtick spans are left verbatim."""
    return m.group(0) if len(m.group(1)) == 1 else mrkdwn_code(_inline_code_text(m))


def has_multi_backtick_code(text: str) -> bool:
    return any(len(m.group(1)) > 1 for m in _INLINE_CODE_RE.finditer(text))


# rich_text does not autolink, so a bare URL would render as dead text.
_BARE_URL_RE = re.compile(r"https?://[^\s<>]+")
# Sentence punctuation (and a closing emphasis delimiter) after a URL is not part of it.
_URL_TRAILING_PUNCT = ".,;:!?*~"
# HTML line breaks the agent puts in table cells; rich_text needs a real "\n".
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
# Slack emoji shortcode (``:+1:``, ``:wave::skin-tone-2:``). rich_text does not parse them, so they
# become ``emoji`` elements. The guards keep ``12:30:00``, ``std::vector`` and ``urn:a:b`` literal;
# a lone ``_`` (italic delimiter, not part of a word) is allowed so ``_:thread:_`` still matches.
_EMOJI_SHORTCODE_RE = re.compile(
    r"(?:(?<![\w:/])|(?<=(?<!\w)_))"
    r":((?:[a-z0-9][a-z0-9_+-]*|[+-][a-z0-9_+-]+)(?:::skin-tone-[2-6])?):"
    r"(?:(?![\w:/])|(?=_(?!\w)))"
)


def _mention_element(body: str) -> Optional[dict[str, Any]]:
    """Map a Slack mention token body (without the angle brackets) to a rich_text element.

    ``@U…`` -> user, ``#C…`` -> channel, ``!subteam^S…`` -> usergroup,
    ``!here``/``!channel``/``!everyone`` -> broadcast.
    Returns None for anything else, so the caller can emit the raw token as text."""
    if body.startswith("@"):
        return {"type": "user", "user_id": body[1:]}
    if body.startswith("#"):
        return {"type": "channel", "channel_id": body[1:]}
    if body.startswith("!subteam^"):
        return {"type": "usergroup", "usergroup_id": body[len("!subteam^"):]}
    if body.startswith("!"):
        return {"type": "broadcast", "range": body[1:]}
    return None


# Same-workspace Slack URLs that render as native pills (message_mention / channel).
_SLACK_PERMALINK_PATH_RE = re.compile(r"/archives/([CDG][A-Z0-9]+)/p(\d{10})(\d{6})/?")
_SLACK_ARCHIVE_PATH_RE = re.compile(r"/archives/([CDG][A-Z0-9]+)/?")
_SLACK_TS_RE = re.compile(r"\d{10}\.\d{6}")
# ``style`` keys a message_mention accepts (Slack rejects ``code`` there).
_MESSAGE_MENTION_STYLES = ("bold", "italic", "strike")


def normalize_workspace_host(host: Optional[str]) -> Optional[str]:
    """``acme.slack.com`` from a host or an ``auth.test`` ``url`` (``https://acme.slack.com/``)."""
    h = re.sub(r"^https?://", "", (host or "").strip().lower()).split("/", 1)[0]
    return h or None


def _slack_pill(url: str, workspace_host: Optional[str]) -> Optional[dict[str, Any]]:
    """Unstyled ``message_mention`` / ``channel`` element for a permalink or archive URL on
    ``workspace_host``; None for any other URL (other workspaces keep their ``link``)."""
    if not workspace_host:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or parts.netloc.lower() != workspace_host or parts.fragment:
        return None
    if m := _SLACK_PERMALINK_PATH_RE.fullmatch(parts.path):
        pill: dict[str, Any] = {
            "type": "message_mention", "channel_id": m.group(1),
            "message_ts": f"{m.group(2)}.{m.group(3)}", "url": url}
        thread_ts = parse_qs(parts.query).get("thread_ts", [""])[0]
        if _SLACK_TS_RE.fullmatch(thread_ts):
            pill["thread_ts"] = thread_ts
        return pill
    if not parts.query and (m := _SLACK_ARCHIVE_PATH_RE.fullmatch(parts.path)):
        return {"type": "channel", "channel_id": m.group(1)}
    return None


def _styled_pill(pill: dict[str, Any], style: dict[str, bool]) -> dict[str, Any]:
    """``pill`` with the emphasis Slack accepts on it: a channel takes no ``style`` at all."""
    kept = {k: True for k in _MESSAGE_MENTION_STYLES if style.get(k)}
    return {**pill, "style": kept} if kept and pill["type"] == "message_mention" else dict(pill)


# Shielded token: (kind, raw source, *payload). kind is code/text/link/mention/emoji; a link
# carries (url, label, pill) where pill is its same-workspace Slack element or None.
_Token = Tuple[Any, ...]


def _shield_tokens(text: str, workspace_host: Optional[str] = None) -> Tuple[str, list[_Token]]:
    """Swap opaque inline tokens for placeholders so emphasis can wrap them.
    Code goes first, so link/mention/emphasis syntax inside backticks stays literal.
    rich_text does not interpret mrkdwn, so Slack ``<url|label>`` and mentions are parsed here."""
    tokens: list[_Token] = []

    def put(token: _Token) -> str:
        tokens.append(token)
        return f"\x00{len(tokens) - 1}\x00"

    def link(url: str, label: str, raw: str) -> str:
        # A URL that swallowed a placeholder overlapped a code span: not a link.
        if "\x00" in url:
            return raw
        return put(("link", raw, url, label, _slack_pill(url, workspace_host)))

    def bare_url(m: re.Match) -> str:
        url, suffix = _trim_url(m.group(0))
        return link(url, url, url) + suffix

    def code_or_nul(m: re.Match) -> str:
        if not m.group(1):
            return put(("text", m.group(0)))
        inner = _inline_code_text(m)
        code = put(("code", m.group(0), inner))
        # `<url|label>` / `[label](url)`: a clickable, code-styled link.
        for rx, url_i, label_i in ((_LINK_RE, 2, 1), (_SLACK_LINK_RE, 1, 2)):
            lm = rx.fullmatch(inner)
            # A bare `<url>` stays literal code; only a labeled link is unwrapped.
            if lm and lm.group(label_i):
                label = lm.group(label_i)
                tokens[-1] = ("code", f"`{label}`", label)
                return put(("link", m.group(0), lm.group(url_i), code, None))
        return code

    s = _CODE_OR_NUL_RE.sub(code_or_nul, text)
    s = _LINK_RE.sub(lambda m: link(m.group(2), m.group(1), m.group(0)), s)
    s = _SLACK_LINK_RE.sub(lambda m: link(m.group(1), m.group(2) or m.group(1), m.group(0)), s)
    s = _BARE_URL_RE.sub(bare_url, s)
    s = _SLACK_MENTION_RE.sub(lambda m: put(("mention", m.group(0), m.group(1))), s)
    # Last of the opaque tokens: shortcodes inside code, URLs and link labels stay literal.
    s = _EMOJI_SHORTCODE_RE.sub(lambda m: put(("emoji", m.group(0), m.group(1))), s)
    # After code (`<br>` stays literal) and bare URLs (which stop at `<`). A placeholder,
    # not a raw "\n", so emphasis can still span the break.
    s = _BR_RE.sub(lambda m: put(("text", "\n")), s)
    return s, tokens


def _trim_url(url: str) -> Tuple[str, str]:
    """``(url, suffix)``: trailing punctuation and unbalanced closing brackets split off, so
    ``(see https://x.com/a).`` links ``https://x.com/a`` but ``.../Foo_(bar)`` keeps its paren."""
    end = len(url)
    while end:
        ch = url[end - 1]
        unbalanced = {")": "(", "]": "["}.get(ch)
        if ch in _URL_TRAILING_PUNCT or (
                unbalanced and url.count(ch, 0, end) > url.count(unbalanced, 0, end)):
            end -= 1
        else:
            break
    return url[:end], url[end:]


def _full_emphasis(s: str) -> Optional[Tuple[str, str]]:
    """``(style_key, inner)`` when one emphasis run spans all of ``s``, else None."""
    for rx, key in _EMPHASIS:
        m = rx.match(s)
        if m and m.end() == len(s):
            return key, m.group(m.lastindex)
    return None


def _link_elements(tokens: list[_Token], url: str, label: str,
                   style: dict[str, bool], pill: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Link element(s) for ``label``. A link takes one ``text`` and one ``style``, so a label with
    partial emphasis or code (``[**Open Opps** sheet](url)``) becomes one link per styled run.
    ``text`` is omitted when it repeats ``url``: Slack shows the URL anyway, and the budget
    (``estimate_text_chars``) would count it twice. A bare same-workspace Slack URL (``pill``,
    label == url) becomes its native pill; a custom label keeps the link so the label survives."""
    style = dict(style)
    while (wrapped := _full_emphasis(label)) is not None and wrapped[0] not in style:
        style[wrapped[0]] = True
        label = wrapped[1]
    if pill is not None and label == url:
        return [_styled_pill(pill, style)]
    runs: list[dict[str, Any]] = []
    _walk_emphasis(runs, tokens, label, style)
    links = []
    for run in runs:
        # A label mostly holds code placeholders, but ``<u|[x](v)>`` nests a link: keep its
        # visible text (a mention has none and is dropped).
        text = run.get("text") or run.get("url") or ""
        if text:
            links.append({
                "type": "link", "url": url, **({"text": text} if text != url else {}),
                **({"style": run["style"]} if run.get("style") else {})})
    return links or [{"type": "link", "url": url, **({"style": style} if style else {})}]


def _emit_text(elements: list[dict[str, Any]], s: str, style: dict[str, bool]) -> None:
    if s:
        elements.append({"type": "text", "text": s, **({"style": dict(style)} if style else {})})


def _emit_token(elements: list[dict[str, Any]], tokens: list[_Token], tok: _Token,
                style: dict[str, bool]) -> None:
    kind = tok[0]
    if kind == "code":
        _emit_text(elements, tok[2], {**style, "code": True})
    elif kind == "link":
        elements.extend(_link_elements(tokens, tok[2], tok[3], style, tok[4]))
    elif kind == "mention" and (mention := _mention_element(tok[2])) is not None:
        # Slack rejects ``style`` on user/channel/usergroup/broadcast elements.
        elements.append(mention)
    elif kind == "emoji":
        # ``emoji`` takes no ``style`` either (invalid_blocks).
        elements.append({"type": "emoji", "name": tok[2]})
    else:
        _emit_text(elements, tok[1], style)


def _walk_emphasis(elements: list[dict[str, Any]], tokens: list[_Token], s: str,
                   style: dict[str, bool]) -> None:
    """Split ``s`` on bold, then strike, then italic; expand placeholders at the leaves."""
    if not s:
        return
    for rx, key in _EMPHASIS:
        m = rx.search(s)
        if m:
            _walk_emphasis(elements, tokens, s[: m.start()], style)
            _walk_emphasis(elements, tokens, m.group(m.lastindex), {**style, key: True})
            _walk_emphasis(elements, tokens, s[m.end() :], style)
            return
    pos = 0
    for m in _PLACEHOLDER_RE.finditer(s):
        _emit_text(elements, s[pos : m.start()], style)
        _emit_token(elements, tokens, tokens[int(m.group(1))], style)
        pos = m.end()
    _emit_text(elements, s[pos:], style)


def _inline_elements(text: str, workspace_host: Optional[str] = None) -> list[dict[str, Any]]:
    """Parse a run of inline markdown into rich_text section child elements.
    Produces ``text`` elements (optionally styled bold/italic/strike/code), ``link`` elements and
    unstyled mention / emoji elements. Unmatched markup is emitted verbatim as plain text, so this never
    loses characters. With ``workspace_host``, bare permalink / archive URLs on that workspace become
    ``message_mention`` / ``channel`` elements."""
    elements: list[dict[str, Any]] = []
    shielded, tokens = _shield_tokens(text, normalize_workspace_host(workspace_host))
    _walk_emphasis(elements, tokens, shielded, {})
    return elements or [{"type": "text", "text": text}]


# ----------------------------------------------------------------------------
# Structural block builders
# ----------------------------------------------------------------------------


def _nonempty_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make a rich_text child-element list safe for Slack.
    Slack rejects any ``rich_text_section`` / ``rich_text_preformatted`` / ``rich_text_quote`` whose
    ``elements`` list is empty or contains a ``text`` element of zero length (``invalid_blocks``:
    "missing element" / "must be more than 0 characters"). Empty content is common — ragged table
    rows are padded with ``""``, agents emit empty code fences around empty tool output, blank quote
    lines and empty list items occur in the wild — so drop zero-length text elements and, if nothing
    remains, substitute a single space, which renders as blank yet stays schema-valid. Used by every
    rich_text builder so empty content can never poison the whole payload."""
    els = [e for e in elements if not (e.get("type") == "text" and not e.get("text"))]
    return els or [{"type": "text", "text": " "}]


_FLATTEN_INLINE = {
    "text": lambda e: e.get("text") or "",
    "emoji": lambda e: f":{e['name']}:",
    "link": lambda e: e.get("text") or e.get("url", ""),
    "message_mention": lambda e: e.get("url", ""),
    "user": lambda e: f"<@{e['user_id']}>",
    "channel": lambda e: f"<#{e['channel_id']}>",
    "usergroup": lambda e: f"<!subteam^{e['usergroup_id']}>",
    "broadcast": lambda e: f"<!{e['range']}>",
}


def _flatten_inline(elements: list[dict[str, Any]]) -> str:
    """Plain text of ``_inline_elements`` output: markup gone, shortcodes and labels kept."""
    return "".join(_FLATTEN_INLINE.get(e.get("type"), lambda _e: "")(e) for e in elements)


def _header_block(text: str, level: int = 1) -> Optional[Block]:
    # header blocks are plain_text only, 150 char cap; links keep their label. Flattening parsed
    # elements (not stripping ``*_~` ``) keeps ``:face_with_monocle:``, snake_case and ``2 * 3``.
    # No workspace_host: a plain_text header cannot show a pill, and a flattened link keeps its URL
    # where a channel pill would flatten to a literal ``<#C…>``.
    clean = _flatten_inline(_inline_elements(text)).replace("\n", " ").strip()
    if not clean or not re.sub(r"[*_~`]", "", clean).strip():
        # Emphasis-/whitespace-only header (e.g. "# ***" or "#   ") reduces to
        # empty; Slack rejects an empty plain_text with invalid_blocks. Skip it
        # (caller drops None) rather than poison the whole payload.
        return None
    if len(clean) > MAX_HEADER_TEXT:
        clean = clean[: MAX_HEADER_TEXT - 1] + "…"
    # Slack's header block takes level 1-4 (its own markdown block maps #..##### onto them).
    return {
        "type": "header", "level": min(max(int(level), 1), 4),
        "text": {"type": "plain_text", "text": clean, "emoji": True}}


def _heading_block(text: str, level: int) -> Optional[Block]:
    """A markdown ATX heading → plain_text ``header`` block. Mentions/links in a heading are
    flattened to text here; ``validate_slack_markdown`` makes the model rewrite them first."""
    return _header_block(text, level=level)


_HEADING_REJECT = {
    "channel": "a channel mention",
    "user": "a user mention",
    "usergroup": "a user-group mention",
    "broadcast": "a broadcast (@here/@channel/@everyone)",
    "link": "a link",
    "message_mention": "a message link",
}


def _heading_violations(heading: str, workspace_host: Optional[str] = None) -> list[str]:
    elements = _inline_elements(heading, workspace_host)
    found = list(dict.fromkeys(_HEADING_REJECT[e["type"]] for e in elements if e.get("type") in _HEADING_REJECT))
    reasons = [
        f"contains {what}, which a Slack header renders as dead plain text; rewrite the heading as plain "
        "text and move it into the body text below the heading" for what in found
    ]
    clean = _flatten_inline(elements).replace("\n", " ").strip()
    if len(clean) > MAX_HEADER_TEXT:
        reasons.append(
            f"is {len(clean)} characters but Slack truncates headers at {MAX_HEADER_TEXT}; shorten it and move "
            "the detail into the body text"
        )
    return reasons


def validate_slack_markdown(text: str, workspace_host: Optional[str] = None) -> list[str]:
    """Headings that cannot render faithfully as a Slack ``header`` block (plain_text, 150 chars):
    one message per offending heading. Fence tracking is ``_render_markdown``'s (``_skip_fence``).
    ``workspace_host`` names same-workspace Slack URLs as message links / channel mentions."""
    violations: list[str] = []
    lines = (text or "").replace("\r\n", "\n").split("\n")
    i, n = 0, len(lines)
    while i < n:
        fence = _FENCE_RE.match(lines[i])
        if fence:
            i = _skip_fence(lines, i, fence)[1]
            continue
        hm = _HEADER_RE.match(lines[i])
        if hm:
            heading = hm.group(2)
            violations.extend(
                f"Line {i + 1} heading {heading!r} {reason}." for reason in _heading_violations(heading, workspace_host)
            )
        i += 1
    return violations


# Separator between paragraphs merged into one rich_text_section (read-only; copied on use).
_PARA_SEP: dict[str, Any] = {"type": "text", "text": "\n\n"}


def _divider_block() -> Block:
    return {"type": "divider"}


def _rich_text_block(kind: str, children: list[dict[str, Any]]) -> Block:
    """One ``rich_text`` block wrapping a single ``kind`` element (section/quote/preformatted)."""
    return {
        "type": "rich_text", "elements": [{"type": kind, "elements": _nonempty_elements(children)}]}


def _preformatted_block(text: str) -> Block:
    # rich_text_preformatted renders monospace; used for code fences + tables.
    return _rich_text_block("rich_text_preformatted", [{"type": "text", "text": text.rstrip("\n")}])


def _quote_block(lines: list[str], workspace_host: Optional[str] = None) -> Block:
    section_children: list[dict[str, Any]] = []
    for i, ln in enumerate(lines):
        if i:
            section_children.append({"type": "text", "text": "\n"})
        section_children.extend(_inline_elements(ln, workspace_host))
    return _rich_text_block("rich_text_quote", section_children)


def _list_block(
    items: list[tuple[Any, ...]], numbered: Optional[dict[int, int]] = None,
    workspace_host: Optional[str] = None,
) -> Block:
    """Build ONE rich_text block from consecutive list items.
    ``items`` is a list of ``(indent, ordered, text[, start_num])``. Each contiguous run sharing the
    same (indent, ordered) becomes a ``rich_text_list`` element; indentation changes start a new
    element, which is how Slack renders true nesting. Slack numbers each element from 1, so an
    ordered run carries ``offset``: items already numbered at its indent (``numbered``, which the
    caller may share across blocks so numbering survives an interrupting quote or code block), or
    the source's explicit start number minus one, whichever is larger."""
    elements: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    cur_key: Optional[tuple[int, bool]] = None
    if numbered is None:
        numbered = {}  # ordered items so far per indent, in the current parent
    for indent, ordered, text, *rest in items:
        start_num = rest[0] if rest else None
        key = (indent, ordered)
        if cur is None or key != cur_key:
            for deeper in [d for d in numbered if d > indent]:
                del numbered[deeper]
            if not ordered:
                numbered.pop(indent, None)
            cur = {
                "type": "rich_text_list", "style": "ordered" if ordered else "bullet",
                "indent": indent, "elements": []}
            offset = max(
                numbered.get(indent, 0), start_num - 1 if ordered and start_num else 0)
            if offset:
                cur["offset"] = offset
                numbered[indent] = offset
            elements.append(cur)
            cur_key = key
        if ordered:
            numbered[indent] = numbered.get(indent, 0) + 1
        cur["elements"].append(
            {"type": "rich_text_section", "elements": _nonempty_elements(_inline_elements(text, workspace_host))})
    return {"type": "rich_text", "elements": elements}


def _section_block(text: str) -> Block:
    # Without ``expand`` Slack may collapse a long section behind a "Show more" toggle.
    return {"type": "section", "expand": True, "text": {"type": "mrkdwn", "text": text}}


# Slack measures the budget on its mrkdwn rendering: a unicode emoji counts as its ``:shortcode:``
# (up to ~24 chars, e.g. :vertical_traffic_light:), a link as ``<url|text>``, a list item/line +1.
_EMOJI_CHARS = 24
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2190-\u21FF\u2300-\u27BF\u2B00-\u2BFF\u3030\u303D]")


def _text_cost(text: str) -> int:
    return len(text) + len(_EMOJI_RE.findall(text)) * (_EMOJI_CHARS - 1)


def estimate_text_chars(node: Any) -> int:
    """Aggregate text Slack counts toward a message's block budget: every ``text`` string, link
    ``url``, table cell and nested element, with emoji at shortcode length (see ``_EMOJI_CHARS``)."""
    if isinstance(node, list):
        return sum(estimate_text_chars(n) for n in node)
    if not isinstance(node, dict):
        return 0
    btype = node.get("type")
    text = node.get("text")
    total = _text_cost(text) if isinstance(text, str) else estimate_text_chars(text)
    if btype in ("link", "message_mention"):
        total += len(node.get("url") or "") + 3
    elif btype == "emoji":
        total += _EMOJI_CHARS
    elif btype in ("user", "channel", "usergroup", "broadcast"):
        total += 12
    elif btype in ("rich_text_section", "rich_text_list", "section", "header"):
        total += 1
    return total + sum(estimate_text_chars(node.get(k)) for k in ("elements", "rows", "fields"))


# ----------------------------------------------------------------------------
# Table handling — native Block Kit ``table`` block, monospace fallback
# ----------------------------------------------------------------------------


def _parse_alignment(sep_line: str) -> list[str]:
    """Parse a markdown separator row (``|:--|:-:|--:|``) into column aligns.
    Returns a list of ``"left"``/``"center"``/``"right"`` per column."""
    aligns: list[str] = []
    for cell in sep_line.strip().strip("|").split("|"):
        c = cell.strip()
        left, right = c.startswith(":"), c.endswith(":")
        aligns.append("center" if left and right else "right" if right else "left")
    return aligns


def _split_row(row: str) -> list[str]:
    """Split a markdown table row into trimmed cell strings.
    Respects backslash-escaped pipes (``\\|``) so they aren't treated as column separators."""
    # Temporarily protect escaped pipes, split on real ones, then restore.
    protected = row.strip().strip("|").replace(r"\|", "\x00PIPE\x00")
    return [c.strip().replace("\x00PIPE\x00", "|") for c in protected.split("|")]


def _rich_text_cell(text: str, workspace_host: Optional[str] = None) -> dict[str, Any]:
    """A ``rich_text`` table cell carrying inline-formatted content.
    Empty cells are common (ragged rows are padded with ``""``); Slack rejects a cell whose section
    is empty or carries a zero-length text element, so the elements are routed through
    ``_nonempty_elements``."""
    return _rich_text_block("rich_text_section", _inline_elements(text, workspace_host))


def _table_block(rows: list[str], sep_line: str, workspace_host: Optional[str] = None) -> Optional[Block]:
    """Build a native Slack ``table`` block from markdown pipe-table rows.
    ``rows`` includes the header row (index 0) and body rows; ``sep_line`` is the ``|---|``
    alignment row (already consumed by the caller). Returns ``None`` when the table exceeds Slack's
    limits (100 rows / 20 cols / 10,000 aggregate cell chars) or parses to nothing — the caller then
    falls back to the monospace preformatted rendering."""
    parsed = [_split_row(r) for r in rows if r.strip()]
    if not parsed:
        return None
    ncols = max(len(r) for r in parsed)
    # Reject rather than silently truncate beyond Slack's structural limits.
    if len(parsed) > MAX_TABLE_ROWS or ncols > MAX_TABLE_COLS:
        return None
    for r in parsed:
        r.extend([""] * (ncols - len(r)))
    total_chars = sum(len(c) for r in parsed for c in r)
    if total_chars > MAX_TABLE_CHARS:
        return None
    aligns = _parse_alignment(sep_line)
    # Slack requires every provided ``column_settings`` entry to be an object.
    # Missing trailing entries inherit defaults, so only emit settings through
    # the last non-default alignment. Earlier default-left placeholders still
    # need explicit valid objects to preserve positional alignment.
    padded = [aligns[c] if c < len(aligns) else "left" for c in range(ncols)]
    last_non_default = max((c for c, a in enumerate(padded) if a != "left"), default=-1)
    column_settings = [{"align": a} for a in padded[: last_non_default + 1]]
    block: Block = {
        "type": "table", "rows": [[_rich_text_cell(cell, workspace_host) for cell in row] for row in parsed]}
    if column_settings:
        block["column_settings"] = column_settings
    return block


def _br_outside_code(text: str, repl: str) -> str:
    """Replace ``<br>`` tags with ``repl`` everywhere except inside inline code spans."""
    out, pos = [], 0
    for m in _INLINE_CODE_RE.finditer(text):
        out += [_BR_RE.sub(repl, text[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(_BR_RE.sub(repl, text[pos:]))
    return "".join(out)


def _render_table(rows: list[str]) -> str:
    """Render markdown pipe-table rows as aligned monospace text (fallback)."""
    # A newline would break row alignment, so a cell's <br> becomes " / ".
    parsed = [[_br_outside_code(c, " / ") for c in _split_row(r)] for r in rows]
    if not parsed:
        return "\n".join(rows)
    ncols = max(len(r) for r in parsed)
    for r in parsed:
        r.extend([""] * (ncols - len(r)))
    widths = [max(len(r[c]) for r in parsed) for c in range(ncols)]
    out_lines = []
    for ri, r in enumerate(parsed):
        line = " | ".join(r[c].ljust(widths[c]) for c in range(ncols))
        out_lines.append(line.rstrip())
        if ri == 0:  # header underline
            out_lines.append("-+-".join("-" * widths[c] for c in range(ncols)))
    return "\n".join(out_lines)


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------


def render_blocks(markdown: str, mrkdwn_fn=None, workspace_host: Optional[str] = None) -> Optional[list[Block]]:
    """Convert agent markdown to ONE Slack message's ``blocks`` list.
    For callers that cannot split a message (``chat.update``): returns ``None`` when the content
    is empty, needs more than one message (see :func:`render_block_batches`), or hits an
    unexpected shape — the caller then falls back to the flat ``text`` payload.  Never raises."""
    batches = render_block_batches(markdown, mrkdwn_fn, workspace_host=workspace_host)
    return batches[0] if batches and len(batches) == 1 else None


def render_block_batches(
    markdown: str, mrkdwn_fn=None, max_chars: int = MAX_RICH_TEXT_MESSAGE_CHARS,
    max_blocks: int = MAX_BLOCKS, workspace_host: Optional[str] = None,
) -> Optional[list[list[Block]]]:
    """Convert agent markdown to Block Kit ``blocks``, one list per Slack message.
    Args:
        markdown: The agent's response text (standard markdown).
        mrkdwn_fn: Accepted for signature compatibility and ignored: paragraphs render as
            ``rich_text_section`` from the markdown itself, not as mrkdwn ``section`` text.
        workspace_host: The posting workspace (``auth.test`` ``url`` or its host). Bare permalinks
            / archive URLs on it render as native ``message_mention`` / ``channel`` pills; ``None``
            or another workspace's URL keeps the plain ``link``.

    Returns:
        Batches that each fit one message (see :func:`split_block_batches`), or ``None`` when the
        content is empty or hits an unexpected shape.  Never raises."""
    if not markdown or not markdown.strip():
        return None
    try:
        blocks = _render_markdown(markdown, mrkdwn_fn or (lambda s: s), workspace_host)
        return (split_block_batches(blocks, max_chars, max_blocks) or None) if blocks else None
    except Exception:
        # Never let a rendering bug drop a message.
        logging.getLogger(__name__).debug("block render failed; using plain text", exc_info=True)
        return None


# ----------------------------------------------------------------------------
# Message batching — Slack's per-message limits
# ----------------------------------------------------------------------------


def _budgeted(block: Block) -> bool:
    """True for blocks that put a message under the aggregate-text cap (table cells are
    rich_text too); a message of only sections/headers/dividers is not capped this way."""
    return block.get("type") in ("rich_text", "table")


def _batch_fits(batch: list[Block], max_chars: int, max_blocks: int) -> bool:
    """One message: <= ``max_blocks``, one table (Slack renders only one per message), and the
    aggregate-text budget once any rich_text is present."""
    if len(batch) > max_blocks or sum(b.get("type") == "table" for b in batch) > 1:
        return False
    return not any(_budgeted(b) for b in batch) or estimate_text_chars(batch) <= max_chars


def split_block_batches(
    blocks: list[Block], max_chars: int = MAX_RICH_TEXT_MESSAGE_CHARS,
    max_blocks: int = MAX_BLOCKS,
) -> list[list[Block]]:
    """Pack ``blocks`` in order into per-message batches that each satisfy :func:`_batch_fits`.
    A rich_text block over ``max_chars`` on its own is split first (list items, then lines).
    Trailing headers move to the next batch so a heading stays with its body, and a batch of only
    dividers is dropped."""
    batches: list[list[Block]] = []
    cur: list[Block] = []
    for block in (piece for b in blocks for piece in _split_oversized(b, max_chars)):
        if cur and not _batch_fits([*cur, block], max_chars, max_blocks):
            carry = _trailing_headers(cur)
            if not (carry and len(carry) < len(cur)
                    and _batch_fits([*carry, block], max_chars, max_blocks)):
                carry = []
            batches.append(cur[: len(cur) - len(carry)])
            cur = carry
        cur.append(block)
    if cur:
        batches.append(cur)
    return [b for b in batches if any(x.get("type") != "divider" for x in b)]


def _trailing_headers(batch: list[Block]) -> list[Block]:
    n = 0
    while n < len(batch) and batch[-1 - n].get("type") == "header":
        n += 1
    return batch[len(batch) - n:]


def _pack(units: list[Any], limit: int) -> list[list[Any]]:
    """Greedy in-order grouping of ``units`` so each group's ``estimate_text_chars`` is <= ``limit``
    (a single unit over ``limit`` gets a group of its own)."""
    groups: list[list[Any]] = []
    cur: list[Any] = []
    cost = 0
    for unit in units:
        c = estimate_text_chars(unit)
        if cur and cost + c > limit:
            groups.append(cur)
            cur, cost = [], 0
        cur.append(unit)
        cost += c
    if cur:
        groups.append(cur)
    return groups


def _split_oversized(block: Block, max_chars: int) -> list[Block]:
    """``block`` as one or more rich_text blocks each within ``max_chars``. Lists split between
    items (an ordered continuation carries ``offset`` so numbering continues); quotes, code and
    sections split on line boundaries. Other block types are returned as is."""
    if block.get("type") != "rich_text" or estimate_text_chars(block) <= max_chars:
        return [block]
    units: list[Tuple[int, dict[str, Any]]] = []  # (id of source list element, element)
    for el in block.get("elements") or []:
        if el.get("type") == "rich_text_list":
            for idx, item in enumerate(el.get("elements") or []):
                piece = {**el, "elements": [item]}
                if idx and el.get("style") == "ordered":
                    piece["offset"] = (el.get("offset") or 0) + idx
                units.append((id(el), piece))
        elif estimate_text_chars(el) > max_chars:
            split = (_split_paragraphs if el.get("type") == "rich_text_section"
                     else _split_element_lines)
            units.extend((0, piece) for piece in split(el, max_chars))
        else:
            units.append((0, el))
    groups = _pack([u[1] for u in units], max_chars)
    origin = {id(piece): source for source, piece in units}
    return [{**block, "elements": _merge_list_pieces(g, origin)} for g in groups]


def _merge_list_pieces(group: list[dict[str, Any]], origin: dict[int, int]) -> list[dict[str, Any]]:
    """Rejoin adjacent single-item list pieces cut from the same ``rich_text_list``."""
    merged: list[dict[str, Any]] = []
    prev_source = 0
    for el in group:
        source = origin.get(id(el), 0)
        if source and source == prev_source:
            merged[-1]["elements"].extend(el["elements"])
        else:
            merged.append({**el, "elements": list(el.get("elements") or [])} if source else el)
        prev_source = source
    return merged


def _split_paragraphs(el: dict[str, Any], max_chars: int) -> list[dict[str, Any]]:
    """Split a merged multi-paragraph section on its blank-line separators, packing whole
    paragraphs per piece so no piece starts or ends with a separator. A paragraph over budget is
    line-split first; its pieces still pack with neighbours (rejoined by ``\\n``) so a batch
    never holds two flush sections where one would do."""
    paras: list[list[dict[str, Any]]] = [[]]
    for child in el.get("elements") or []:
        if child.get("type") != "text" or "\n\n" not in child.get("text", ""):
            paras[-1].append(child)
            continue
        for j, part in enumerate(re.split(r"\n{2,}", child["text"])):
            if j:
                paras.append([])
            if part:
                paras[-1].append({**child, "text": part})
    paras = [p for p in paras if p]
    if len(paras) < 2:
        return _split_element_lines(el, max_chars)
    limit = max(max_chars - 1, 1)  # a rich_text_section costs one extra char
    units: list[Tuple[str, list[dict[str, Any]]]] = []  # (joiner before, children)
    for para in paras:
        if estimate_text_chars(para) <= limit:
            units.append((_PARA_SEP["text"], para))
            continue
        pieces = _split_element_lines({**el, "elements": para}, max_chars)
        units.extend(
            ("\n" if k else _PARA_SEP["text"], piece["elements"]) for k, piece in enumerate(pieces))
    groups: list[list[dict[str, Any]]] = []
    cost = 0
    for joiner, children in units:
        c = estimate_text_chars(children)
        if groups and cost + len(joiner) + c <= limit:
            groups[-1] += [{"type": "text", "text": joiner}, *children]
            cost += len(joiner) + c
        else:
            groups.append(list(children))
            cost = c
    return [{**el, "elements": g} for g in groups]


def _split_element_lines(el: dict[str, Any], max_chars: int) -> list[dict[str, Any]]:
    """Split a quote/preformatted/section element into copies of itself on line boundaries; a
    single line over budget is cut inside its text."""
    limit = max(max_chars - 1, 1)  # a rich_text_section costs one extra char
    lines: list[list[dict[str, Any]]] = [[]]
    for child in el.get("elements") or []:
        parts = child.get("text", "").split("\n") if child.get("type") == "text" else [None]
        for j, part in enumerate(parts):
            if part is None:
                lines[-1].append(child)
                continue
            last = j == len(parts) - 1
            if part or not last:
                lines[-1].append({**child, "text": part if last else part + "\n"})
            if not last:
                lines.append([])
    pieces = [p for line in lines if line for p in _split_long_line(line, limit)]
    out = []
    for group in _pack(pieces, limit):
        children = [c for piece in group for c in piece]
        tail = children[-1]
        if tail.get("type") == "text" and tail["text"].endswith("\n"):
            children[-1] = {**tail, "text": tail["text"].rstrip("\n")}
        out.append({**el, "elements": _nonempty_elements(children)})
    return out


def _split_long_line(line: list[dict[str, Any]], limit: int) -> list[list[dict[str, Any]]]:
    if estimate_text_chars(line) <= limit:
        return [line]
    atoms: list[dict[str, Any]] = []
    for child in line:
        text = child.get("text", "") if child.get("type") == "text" else ""
        start, cost = 0, 0
        for i, ch in enumerate(text):
            c = _text_cost(ch)
            if cost + c > limit and i > start:
                # Prefer cutting after a space in the back half of the window over mid-word.
                space = text.rfind(" ", start + (i - start) // 2, i)
                cut = space + 1 if space > start else i
                atoms.append({**child, "text": text[start:cut]})
                start, cost = cut, sum(_text_cost(x) for x in text[cut:i])
            cost += c
        atoms.append({**child, "text": text[start:]} if text else child)
    return _pack(atoms, limit)


# ----------------------------------------------------------------------------
# Per-message ``text`` fallback for a batch
# ----------------------------------------------------------------------------

_MRKDWN_MARKS = (("code", "`"), ("strike", "~"), ("italic", "_"), ("bold", "*"))


def _escape_mrkdwn(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_link_url(url: str) -> str:
    return url.replace("|", "%7C").replace(">", "%3E").replace("<", "%3C")


def _inline_mrkdwn(el: dict[str, Any]) -> str:
    etype = el.get("type")
    if etype == "message_mention":
        return f"<{_escape_link_url(el.get('url') or '')}>"
    if etype == "user":
        return f"<@{el.get('user_id', '')}>"
    if etype == "channel":
        return f"<#{el.get('channel_id', '')}>"
    if etype == "usergroup":
        return f"<!subteam^{el.get('usergroup_id', '')}>"
    if etype == "broadcast":
        return f"<!{el.get('range', 'here')}>"
    if etype == "emoji":
        return f":{el.get('name', '')}:"
    text = _escape_mrkdwn(el.get("text") or "")
    if etype == "link":
        url = el.get("url") or ""
        safe_url = _escape_link_url(url)
        text = f"<{safe_url}|{text}>" if text and text != url else f"<{safe_url}>"
    core = text.strip()
    if not core:
        return text
    style = el.get("style") or {}
    for key, mark in _MRKDWN_MARKS:
        if style.get(key):
            core = mrkdwn_code(core) if key == "code" else f"{mark}{core}{mark}"
    lead = text[: len(text) - len(text.lstrip())]
    return lead + core + text[len(text.rstrip()):]


def _rich_text_mrkdwn(el: dict[str, Any]) -> list[str]:
    etype = el.get("type")
    children = el.get("elements") or []
    if etype == "rich_text_list":
        start = el.get("offset") or 0
        pad = "    " * (el.get("indent") or 0)
        return [
            pad + (f"{start + i + 1}. " if el.get("style") == "ordered" else "• ")
            + "".join(_inline_mrkdwn(c) for c in item.get("elements") or [])
            for i, item in enumerate(children)]
    text = "".join(_inline_mrkdwn(c) for c in children)
    if etype == "rich_text_preformatted":
        return [f"```\n{_escape_mrkdwn(''.join(c.get('text') or '' for c in children))}\n```"]
    if etype == "rich_text_quote":
        return [f"> {ln}" for ln in text.split("\n")]
    return [text]


def _table_mrkdwn(block: Block) -> list[str]:
    return [" | ".join(
        "".join(_inline_mrkdwn(c) for el in cell.get("elements") or [] for c in el.get("elements") or [])
        for cell in row) for row in block.get("rows") or []]


def _rich_text_lines(block: Block) -> list[str]:
    return [line for el in block.get("elements") or [] for line in _rich_text_mrkdwn(el)]


_FALLBACK_LINES = {
    "section": lambda b: [(b.get("text") or {}).get("text") or ""],
    "header": lambda b: [f"*{_escape_mrkdwn((b.get('text') or {}).get('text') or '')}*"],
    "rich_text": _rich_text_lines,
    "table": _table_mrkdwn,
}


def blocks_fallback_text(blocks: list[Block]) -> str:
    """Slack mrkdwn approximating ``blocks``: the notification / accessibility ``text`` of one
    batch, and what is shown if Slack rejects the batch's blocks."""
    lines: list[str] = []
    for block in blocks:
        lines.extend(_FALLBACK_LINES.get(block.get("type"), lambda _b: [])(block))
    return "\n".join(lines).strip()


def _skip_fence(lines: list[str], i: int, fence: re.Match) -> Tuple[list[str], int]:
    """Body of the fence opened at ``lines[i]`` (dedented to the opener) and the index after its
    closing fence; an unclosed fence runs to the end."""
    indent, marker = len(fence.group(1)), fence.group(2)
    body: list[str] = []
    i += 1
    while i < len(lines) and not lines[i].lstrip().startswith(marker):
        ln = lines[i]
        body.append(ln[min(indent, len(ln) - len(ln.lstrip())):])
        i += 1
    return body, i + 1


def _render_markdown(markdown: str, fmt, workspace_host: Optional[str] = None) -> Optional[list[Block]]:
    """Render ``markdown`` to one flat block list (no message limits applied)."""
    try:
        blocks: list[Block] = []
        lines = markdown.replace("\r\n", "\n").split("\n")
        i = 0
        n = len(lines)
        para: list[str] = []
        # Ordered numbering per indent; quotes, code and tables between items continue it,
        # while paragraphs, headings and rules start the next list from 1.
        numbered: dict[int, int] = {}
        prose: list[Optional[Block]] = [None]  # the last paragraph block, open for merging

        def flush_para() -> None:
            if not para:
                return
            numbered.clear()
            text = "\n".join(para).strip()
            para.clear()
            if not text:
                return
            # rich_text, not a mrkdwn section: Slack folds long sections behind "Show more", and
            # section mrkdwn misses multi-backtick code. Oversized paragraphs are split at batching.
            # Slack stacks consecutive rich_text blocks with no gap, so adjacent paragraphs share one
            # section joined by a blank line; any structural block appended in between ends the run.
            if blocks and blocks[-1] is prose[0]:
                section = blocks[-1]["elements"][0]
                section["elements"] = [
                    *section["elements"], dict(_PARA_SEP), *_inline_elements(text, workspace_host)]
                return
            prose[0] = _rich_text_block("rich_text_section", _inline_elements(text, workspace_host))
            blocks.append(prose[0])
        while i < n:
            line = lines[i]

            # Blank line: paragraph boundary
            if not line.strip():
                flush_para()
                i += 1
                continue

            # Fenced code block
            fence = _FENCE_RE.match(line)
            if fence:
                flush_para()
                body, i = _skip_fence(lines, i, fence)
                blocks.append(_preformatted_block("\n".join(body)))
                continue

            # Horizontal rule → divider
            if _HR_RE.match(line):
                flush_para()
                numbered.clear()
                blocks.append(_divider_block())
                i += 1
                continue

            # ATX header
            hm = _HEADER_RE.match(line)
            if hm:
                flush_para()
                numbered.clear()
                header = _heading_block(hm.group(2), len(hm.group(1)))
                if header is not None:
                    blocks.append(header)
                i += 1
                continue

            # Pipe table: current line has a pipe AND next line is a separator
            if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
                flush_para()
                header_row = line
                sep_line = lines[i + 1]
                trows = [header_row]
                i += 2  # skip header + separator
                while i < n and "|" in lines[i] and lines[i].strip():
                    trows.append(lines[i])
                    i += 1
                # Prefer a native Block Kit table; fall back to aligned
                # monospace when it exceeds Slack's table limits or won't parse.
                table = _table_block(trows, sep_line, workspace_host)
                if table is not None:
                    blocks.append(table)
                else:
                    blocks.append(_preformatted_block(_render_table(trows)))
                continue

            # Blockquote group
            if _QUOTE_RE.match(line):
                flush_para()
                qlines: list[str] = []
                while i < n:
                    qm = _QUOTE_RE.match(lines[i])
                    if not qm:
                        break
                    qlines.append(qm.group(1))
                    i += 1
                blocks.append(_quote_block(qlines, workspace_host))
                continue

            # List group (bullets + ordered, with nesting)
            if _is_list_line(line):
                flush_para()
                items: list[tuple[int, bool, str, Optional[int]]] = []
                while i < n:
                    bm = _BULLET_RE.match(lines[i])
                    om = _ORDERED_RE.match(lines[i])
                    if bm:
                        items.append((_indent_level(bm.group(1)), False, bm.group(2), None))
                        i += 1
                    elif om:
                        items.append(
                            (_indent_level(om.group(1)), True, om.group(3), int(om.group(2))))
                        i += 1
                    elif _is_block_start(lines, i):
                        # Indented table/fence/quote/header/rule: let the outer loop handle it.
                        break
                    elif lines[i].strip() and lines[i].startswith((" ", "\t")) and items:
                        # continuation line of the previous item
                        indent, ordered, txt, num = items[-1]
                        items[-1] = (indent, ordered, txt + " " + lines[i].strip(), num)
                        i += 1
                    elif not lines[i].strip() and items:
                        # Blank line inside a list run. LLM-authored ordered
                        # lists commonly separate items with a blank line; if
                        # the next non-blank line is another list item, treat
                        # the blank(s) as a soft separator and keep the run
                        # going so the items stay in one rich_text_list (Slack
                        # numbers each list independently, so splitting would
                        # restart every item at "1."). Otherwise the blank
                        # ends the list.
                        j = i + 1
                        while j < n and not lines[j].strip():
                            j += 1
                        if j < n and _is_list_line(lines[j]):
                            i = j
                        else:
                            break
                    else:
                        break
                blocks.append(_list_block(items, numbered, workspace_host))
                continue

            # Default: accumulate into a paragraph
            para.append(line)
            i += 1
        flush_para()

        return blocks or None
    except Exception:
        # Never let a rendering bug drop a message.
        logging.getLogger(__name__).debug("block render failed; using plain text", exc_info=True)
        return None


def _split_text(text: str, limit: int) -> list[str]:
    """Split ``text`` into <= ``limit``-char chunks on line, then hard, boundaries.
    Chunks are fence-balanced: when a split lands inside a ``` code span that survived into section
    text (the renderer normally routes fenced blocks to ``rich_text_preformatted``, but mrkdwn text
    can still carry fences), the fence is closed at the end of the chunk and reopened on the next so
    each section renders correctly on its own."""
    if len(text) <= limit:
        return [text]
    # Reserve headroom for the close/reopen markers the balancing pass adds.
    split_limit = max(limit - 8, limit // 2, 1) if "```" in text else limit
    out: list[str] = []
    remaining = text
    while len(remaining) > split_limit:
        cut = remaining.rfind("\n", 0, split_limit)
        if cut <= 0:
            cut = split_limit
        out.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    if remaining:
        out.append(remaining)
    if len(out) > 1 and "```" in text:
        balanced: list[str] = []
        reopen = False
        for chunk in out:
            if reopen:
                chunk = "```\n" + chunk
            odd = chunk.count("```") % 2 == 1
            if odd:
                chunk += "\n```"
            reopen = odd
            balanced.append(chunk)
        out = balanced
    return out


# ----------------------------------------------------------------------------
# Outbound payload boundary — last-resort clamp before the Slack API
# ----------------------------------------------------------------------------


def _clamp_text_obj(text_obj: dict[str, Any], limit: int) -> dict[str, Any]:
    """Return ``text_obj`` with its ``text`` clamped to ``limit`` chars."""
    txt = text_obj.get("text") or ""
    if len(txt) <= limit:
        return text_obj
    clamped = dict(text_obj)
    clamped["text"] = txt[: limit - 1].rstrip() + "…"
    return clamped


def sanitize_blocks(blocks: Optional[list[Block]]) -> Optional[list[Block]]:
    """Clamp an outbound ``blocks`` payload to Slack's hard limits.
    Defensive boundary applied wherever the adapter attaches ``blocks`` to
    ``chat.postMessage`` / ``chat.update``.  One oversized or malformed block
    fails the WHOLE call with ``invalid_blocks`` — approval cards then never
    update and messages silently drop — so instead of trusting every builder,
    the payload is normalized just before the API call:

    * ``section`` / ``context`` text objects are truncated to the 3000-char
      cap with an ellipsis (Slack HTML-escapes ``< > &`` on storage, so text
      echoed back through interaction payloads can exceed the limit that the
      send path originally budgeted for — see #53693 / #62054).
    * ``header`` text is truncated to its 150-char cap.
    * Empty blocks (no text / no elements / no rows) are dropped — Slack
      rejects zero-length text objects and empty element lists.
    * ``table.column_settings`` entries must all be objects; ``null`` entries
      (emitted by older renderers, per the "use null to skip" misreading of
      the schema) are replaced with ``{}`` and default trailing entries are
      trimmed (#56615).
    * The payload is capped at Slack's 50-block maximum.

    Returns the sanitized list, or ``None`` when nothing valid remains — the
    caller then sends the plain ``text`` fallback alone.  Never raises."""
    if not blocks:
        return None
    try:
        out: list[Block] = []
        for block in blocks:
            if not isinstance(block, dict) or not block.get("type"):
                continue
            btype = block["type"]

            if btype == "section":
                text_obj = block.get("text")
                has_body = bool(block.get("fields")) or bool(block.get("accessory"))
                if isinstance(text_obj, dict):
                    if not (text_obj.get("text") or "").strip() and not has_body:
                        continue
                    clamped = _clamp_text_obj(text_obj, MAX_SECTION_TEXT)
                    if clamped is not text_obj:
                        block = dict(block)
                        block["text"] = clamped
                elif not has_body:
                    continue
            elif btype == "header":
                text_obj = block.get("text")
                if not isinstance(text_obj, dict) or not (text_obj.get("text") or "").strip():
                    continue
                clamped = _clamp_text_obj(text_obj, MAX_HEADER_TEXT)
                if clamped is not text_obj:
                    block = dict(block)
                    block["text"] = clamped
            elif btype == "context":
                elements = block.get("elements") or []
                if not elements:
                    continue
                clamped_els = [
                    _clamp_text_obj(el, MAX_SECTION_TEXT)
                    if isinstance(el, dict) and el.get("type") in ("mrkdwn", "plain_text")
                    else el
                    for el in elements]
                if any(c is not e for c, e in zip(clamped_els, elements)):
                    block = dict(block)
                    block["elements"] = clamped_els
            elif btype in ("rich_text", "actions", "context_actions"):
                if not block.get("elements"):
                    continue
            elif btype == "table":
                if not block.get("rows"):
                    continue
                settings = block.get("column_settings")
                if isinstance(settings, list) and any(not isinstance(cs, dict) for cs in settings):
                    fixed = [cs if isinstance(cs, dict) else {} for cs in settings]
                    while fixed and not fixed[-1]:
                        fixed.pop()
                    block = dict(block)
                    if fixed:
                        block["column_settings"] = fixed
                    else:
                        block.pop("column_settings", None)
            out.append(block)
        if not out:
            return None
        return out[:MAX_BLOCKS]
    except Exception:
        # A sanitizer bug must never take down the send path.
        return None


def heading_marks(node: dict) -> str:
    """Markdown ``#`` run for a ``header`` block / ``rich_text_header`` element's ``level``."""
    try:
        level = int(node.get("level") or 1)
    except (TypeError, ValueError):
        level = 1
    return "#" * min(max(level, 1), 6)


_LABEL_BOLD_RE = re.compile(
    r"\*\*(.+?)\*\*(?!\*)|(?<![\w\[/])__(?=\S)((?:(?!__).)+?)(?<=\S)__(?![\w_\]/(]|\.\w)"
)


def link_mrkdwn(url: str, label: str) -> str:
    """mrkdwn link; it has no emphasis inside a label, so bold the whole link instead
    (U+200B before the closing ``*`` as in ``_convert_bold``, since it follows ``>``)."""
    code_spans: list[str] = []
    shielded = _INLINE_CODE_RE.sub(
        lambda m: (code_spans.append(mrkdwn_code_span(m)), f"\x00LC{len(code_spans) - 1}\x00")[1],
        label,
    )
    clean_shielded = _LABEL_BOLD_RE.sub(lambda b: b.group(1) or b.group(2), shielded)
    clean = re.sub(r"\x00LC(\d+)\x00", lambda m: code_spans[int(m.group(1))], clean_shielded)
    # The label may already be mrkdwn-escaped (``format_message`` output): unescape first so
    # ``&lt;!here>`` is not double-escaped to ``&amp;lt;``.
    unescaped = clean.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    escaped_label = _escape_mrkdwn(unescaped)
    link = f"<{_escape_link_url(url)}|{escaped_label}>"
    return f"*{link}\u200b*" if clean_shielded != shielded else link


def plan_messages(chunks: list[str], batches: Optional[list[list[Block]]]) -> list[tuple[str, Optional[list[Block]]]]:
    """Pair each message's ``text`` fallback with its blocks (``None`` for text-only)."""
    if batches and (len(batches) > 1 or len(chunks) > 1):
        return [(blocks_fallback_text(batch) or chunks[0], batch) for batch in batches]
    return [(chunk, batches[0] if batches and i == 0 else None) for i, chunk in enumerate(chunks)]
