"""Model-family independence guard, at the level of the maker.

A language-model judge should come from a different maker than the model whose
output it judges: a judge tends to score output it recognizes as its own more
favorably (self-preference bias, see the README for the sources).
:func:`assert_independent` is the mechanical check that a call site runs before
every critic call.

The check works on names, so it is a heuristic, and it fails closed:

* A name is mapped to a family label by an ordered table of name prefixes
  (:func:`model_family`). **One label per maker**: ``openai`` covers the GPT
  models, the ``o``-series reasoning models and ``gpt-oss``; ``google`` covers
  Gemini and Gemma; ``meta`` covers Llama and Code Llama; ``alibaba`` covers Qwen
  and QwQ; ``mistral`` covers Mixtral, Devstral, Codestral and the rest. A
  maker's separate model lines share a label on purpose, because they share a
  maker. The older word for a line (``qwen``, ``gemma``, ``llama``, ``claude``,
  ``gpt-oss``) is still accepted as a declared label and maps through the same
  table, so ``assert_independent("qwen", ...)`` and a lineage value such as
  ``"gemma"`` keep working. :data:`KNOWN_FAMILIES` lists the labels.
* A name the table does not know, for example a fine-tune with a private tag,
  has no verifiable family. :func:`assert_independent` raises
  :class:`UnknownFamilyError` for it instead of treating "cannot tell" as
  "independent". You declare what such a name was tuned from through a lineage
  mapping (fine-tune tag to base model id), passed per call or registered once
  with :func:`register_lineage`.
* A name that itself mentions two different makers, in the name or in its
  ``:tag`` (``deepseek-r1-distill-qwen-7b``, ``llama-3.1-nemotron-70b-instruct``,
  ``deepseek-r1:7b-qwen-distill-q4_K_M``), is also unknown until you declare its
  lineage, because the name alone cannot say which lineage the model's output
  would be recognized by. A name that mentions only one maker is taken at its
  word; a distill whose name and tag hide the other maker (``deepseek-r1:7b``)
  cannot be caught.

No file is read and no network is used: the lineage is whatever you pass in.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import re
import unicodedata

__all__ = [
    "KNOWN_FAMILIES",
    "FamilyIndependenceError",
    "SameFamilyError",
    "UnknownFamilyError",
    "assert_independent",
    "clear_registered_lineage",
    "model_family",
    "register_lineage",
    "resolve_base_model",
]

#: Ordered ``(name prefix, maker label)`` table over the normalized model name
#: (the ``org/`` path and the ``:tag`` suffix removed, lowercase). The first match
#: wins, so a more specific prefix goes before a shorter one that would also
#: match it.
#:
#: A prefix matches only at a name boundary: the character after it must not be
#: a letter. ``qwen2.5``, ``qwen-vl``, ``phi-4`` and ``llama3`` match; ``phish``
#: and ``llamafile`` do not. A name that matches nothing is unknown, which the
#: guard refuses: a missed variant costs one lineage entry, while a wrong match
#: would let a same-maker pair pass.
#:
#: Labels are makers, not model lines, and they follow the lineage a name states,
#: not the account that published it: a quantization of a Qwen model published by
#: another company is still Qwen. Every entry was checked against a page of the
#: maker or of its model project (see the README). Names whose maker could not be
#: confirmed that way are left out, so they are unknown rather than guessed.
_FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("gpt-oss", "openai"),
    ("gpt-audio", "openai"),
    # Added in 0.1.1, each on OpenAI's own model pages (developers.openai.com/api/docs/models/all
    # and /models/<id>; text-davinci-003 on /api/docs/deprecations), checked 2026-12-10.
    ("gpt-image", "openai"),
    ("gpt-realtime", "openai"),
    ("codex-mini", "openai"),
    ("text-embedding-3", "openai"),
    ("whisper-1", "openai"),
    ("davinci-002", "openai"),
    ("babbage-002", "openai"),
    ("text-davinci-003", "openai"),
    ("qwq", "alibaba"),
    ("qwen", "alibaba"),
    ("qvq", "alibaba"),
    ("embeddinggemma", "google"),
    ("paligemma", "google"),
    ("shieldgemma", "google"),
    ("functiongemma", "google"),
    ("cellgemma", "google"),
    ("dolphingemma", "google"),
    ("translategemma", "google"),
    ("t5gemma", "google"),
    # Added in 0.1.1: deepmind.google/models/gemma/{codegemma,medgemma,txgemma}/ (checked 2026-12-10).
    ("codegemma", "google"),
    ("medgemma", "google"),
    ("txgemma", "google"),
    ("gemma", "google"),
    ("gemini", "google"),
    ("codellama", "meta"),
    ("meta-llama", "meta"),
    ("llama", "meta"),
    ("deepseek", "deepseek"),
    ("nvidia-nemotron", "nvidia"),
    ("nemotron", "nvidia"),
    ("chatglm", "zhipu"),
    ("glm", "zhipu"),
    # Added in 0.1.1: the ids on docs.mistral.ai/models (checked 2026-12-10).
    ("open-mistral-7b", "mistral"),
    ("open-mistral-nemo", "mistral"),
    ("open-mixtral-8x7b", "mistral"),
    ("open-mixtral-8x22b", "mistral"),
    ("open-codestral-mamba", "mistral"),
    ("mathstral", "mistral"),
    ("mixtral", "mistral"),
    ("ministral", "mistral"),
    ("devstral", "mistral"),
    ("codestral", "mistral"),
    ("magistral", "mistral"),
    ("pixtral", "mistral"),
    ("voxtral", "mistral"),
    ("mistral", "mistral"),
    ("phi", "microsoft"),
    ("granite", "ibm"),
    ("olmo", "ai2"),
    ("molmo", "ai2"),
    ("c4ai-command-r", "cohere"),
    # Added in 0.1.1: the Hugging Face page CohereLabs/c4ai-command-a-03-2025 ("built by Cohere")
    # and docs.cohere.com/docs/models, which lists command, command-light and command-nightly
    # (checked 2026-12-10).
    ("c4ai-command-a", "cohere"),
    ("aya", "cohere"),
    ("claude", "anthropic"),
    ("kimi", "moonshot"),
    # Added in 0.1.1: platform.kimi.ai/docs/models.md lists moonshot-v1-8k and the other
    # moonshot-v1 ids (checked 2026-12-10).
    ("moonshot-v1", "moonshot"),
)

#: The maker labels themselves, accepted as a declared family (a whole name, not
#: a prefix: ``meta`` is the label, ``meta-foo`` is not).
_MAKER_LABELS: tuple[str, ...] = (
    "openai",
    "google",
    "anthropic",
    "meta",
    "alibaba",
    "nvidia",
    "zhipu",
    "microsoft",
    "ibm",
    "ai2",
    "cohere",
    "moonshot",
)

#: Names where a plain prefix would be wrong. Each regex is matched against the
#: start of the normalized name.
#:
#: * ``gpt``: the old family word itself, or OpenAI's own naming, ``gpt-`` plus a
#:   version number, optionally a trailing ``o`` (``gpt-4``, ``gpt-4o``,
#:   ``gpt-4.1``, ``gpt-5-mini``, ``gpt-6.2-sol``, ``chatgpt-4o-latest``).
#:   Community models that merely start with the letters stay unknown:
#:   ``gpt4-x-alpaca``, ``gpt2-mini``, ``gpt4all`` (no hyphen after ``gpt``),
#:   ``gpt-4chan`` (letters after the number), ``gpt-j`` and ``gpt-neox``. GPT-2
#:   is OpenAI's, but written ``gpt2`` it is unknown too: it is not a judge
#:   anyone uses, and unknown is the safe answer.
#: * ``o`` series: OpenAI's hosted reasoning models ``o1``, ``o3``, ``o4-mini``
#:   and so on. The pattern covers the whole leading token: a digit or a letter
#:   right after ``o<n>`` (``o365``, ``o3d``) does not match, and a short prefix
#:   such as ``o3`` is never tested with ``startswith``.
#: * ``command``: Cohere's ``command-r`` and ``command-a`` models, and (added in
#:   0.1.1) the whole names ``command``, ``command-light``, ``command-nightly`` and
#:   ``command-light-nightly`` listed on docs.cohere.com/docs/models (checked
#:   2026-12-10). The ``^`` matters: ``command`` is also an ordinary word, so it counts
#:   only as the whole name, never in the middle of one.
_EXACT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:chat)?gpt$", "openai"),
    (r"(?:chat)?gpt-[0-9]+o?(?![^\W_])", "openai"),
    (r"o[1-9][0-9]?(?![^\W_])", "openai"),
    (r"command-[ar](?![^\W\d_])", "cohere"),
    (r"^command(?:-light)?(?:-nightly)?$", "cohere"),
    *((re.escape(label) + "$", label) for label in _MAKER_LABELS),
)

#: ``(?![^\W\d_])`` is "the next character is not a letter" (any script), so a
#: prefix ends at a digit, a separator or the end of the name, and a look-alike
#: letter (a Cyrillic ``e`` after ``qwen``) does not extend it.
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    *((re.compile(re.escape(prefix) + r"(?![^\W\d_])"), family) for prefix, family in _FAMILY_PREFIXES),
    *((re.compile(pattern), family) for pattern, family in _EXACT_PATTERNS),
)

#: Every family (maker) label the table can return. A label outside this set is unknown.
KNOWN_FAMILIES: frozenset[str] = frozenset(family for _, family in _PATTERNS)

#: Patterns that only ever *add a maker to the second-maker check*; they never
#: place a name. They catch a maker the table cannot place by name:
#:
#: * a token that ends in ``gemma`` (``codegemma``, ``t5gemma``, any Gemma
#:   variant, including ones the table leaves out): Google;
#: * a maker label as a token anywhere in the name (``qwen3-openai-tune``).
#:
#: A name that *begins* with such a token is still unknown (``acmegemma:7b``,
#: ``meta-foo``); a name that begins with a known family and also contains one is
#: refused as mentioning two makers. A word such as ``dolphin`` (which contains
#: ``phi``) is not a mention: only a whole token counts.
_MENTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[^\W_]*gemma(?![^\W\d_])"), "google"),
    (re.compile(r"chatgpt(?![^\W\d_])"), "openai"),
    (re.compile(r"gpt[0-9]+o?(?![^\W_])"), "openai"),
    (re.compile(r"gpt(?![^\W_])"), "openai"),
    *((re.compile(re.escape(label) + r"(?![^\W\d_])"), label) for label in _MAKER_LABELS),
)

_MAX_LINEAGE_HOPS = 8

_registered: Mapping[str, str] = {}


class FamilyIndependenceError(RuntimeError):
    """Raised when a critic is not verifiably from a different family than the proposer."""


class UnknownFamilyError(FamilyIndependenceError):
    """Raised when the family of the proposer or the critic cannot be determined."""


class SameFamilyError(FamilyIndependenceError):
    """Raised when the proposer and the critic resolve to the same family."""


#: Longest model name (or lineage key or base) accepted, in characters. A real name is
#: well under 200; the cap keeps the per-character scans cheap and is refused with a
#: ``ValueError`` rather than truncated, because a truncated name could hide a maker.
_MAX_NAME_LENGTH = 512

#: How many camel-case boundaries after a token start the camel scan may skip over to
#: end a maker word at a boundary (``DeepSeek`` has one inside it, so it needs two).
_CAMEL_REACH = 4


def _check_name(model: str) -> None:
    """Raise unless ``model`` is a string of at most ``_MAX_NAME_LENGTH`` characters."""
    if not isinstance(model, str):
        raise TypeError(f"model name must be a string, got {type(model).__name__}")
    if len(model) > _MAX_NAME_LENGTH:
        raise ValueError(
            f"model name is {len(model)} characters long; names longer than {_MAX_NAME_LENGTH} are refused "
            "(a real model name is far shorter, and a cut-down name could hide a maker)"
        )


def _fold(model: str, invisible: str = "") -> str:
    """Lowercase ``_clean(model, invisible)``, cleaned again because ``lower()`` can create a combining mark.

    A dotted capital I (U+0130) lowercases to ``i`` plus a combining dot above,
    so the second cleaning is what keeps ``GEM`` + that letter + ``N`` +
    that letter a ``gemini``.
    """
    return _clean(_clean(model, invisible).lower(), invisible)


def _split_tag(model: str) -> tuple[str, str]:
    """``(key, tag)``: lowercase; the key keeps the ``org/`` path, the tag is what follows ``:``.

    Only the last path segment is split, so a registry host with a port
    (``localhost:5000/library/qwen3:8b``) keeps its path.
    """
    _check_name(model)
    head, slash, last = _fold(model).strip().rpartition("/")
    name, _, tag = last.partition(":")
    return f"{head}{slash}{name}", tag


def _clean(model: str, invisible: str = "") -> str:
    """NFKC-normalize ``model``; drop combining marks; drop invisible characters or read them as ``invisible``.

    Full-width and mathematical-alphabet letters become ASCII, and a zero-width
    space, a soft hyphen or a bidi mark inside a word no longer hides it. A
    symbol that NFKC would spell out as several characters (a trademark sign
    becomes ``TM``, a numero sign ``No``) is a separator, not part of the name; a
    symbol that NFKC turns into one letter or digit (a circled ``Q``) is that
    letter. Look-alike letters from another script (Cyrillic or Greek) are not
    touched. ``invisible`` is what a format character (Unicode ``Cf``) becomes:
    the empty string deletes it, a space makes it a separator.
    """
    if not model.isascii():
        model = "".join(" " if _is_spelled_out_symbol(c) else c for c in model)
    out: list[str] = []
    for char in unicodedata.normalize("NFKC", model):
        category = unicodedata.category(char)
        if category == "Cf":
            out.append(invisible)
        elif category not in ("Mn", "Me"):
            out.append(char)
    return "".join(out)


def _is_spelled_out_symbol(char: str) -> bool:
    """``True`` for an ``So``/``Sc`` symbol whose NFKC form is not one letter or digit.

    The trademark sign, the numero sign and the degree-Celsius sign are such symbols.
    """
    if unicodedata.category(char) not in ("So", "Sc"):
        return False
    spelled = unicodedata.normalize("NFKC", char)
    return not (len(spelled) == 1 and spelled.isalnum())


def _lower_with_cuts(cased: str, invisible: str) -> tuple[str, list[int]]:
    """``(lowercase form of cased, camel-case boundary offsets in it)``.

    A boundary is a lowercase ASCII letter or a digit directly followed by an
    uppercase ASCII letter (``DistillQwen``, ``R1Qwen``, ``DistillQWEN``).
    """
    out: list[str] = []
    cuts: list[int] = []
    length = 0
    previous = ""
    for char in cased:
        if "A" <= char <= "Z" and ("a" <= previous <= "z" or "0" <= previous <= "9"):
            cuts.append(length)
        piece = _clean(char.lower(), invisible)
        out.append(piece)
        length += len(piece)
        previous = char
    return "".join(out), cuts


def _lineage_key(model: str) -> str:
    """Lowercase with the ``:tag`` removed from the last path segment; the ``org/`` path is kept."""
    return _split_tag(model)[0]


def _normalize(model: str) -> str:
    """``Org/Name:tag`` to ``name``: lowercase, tag and organization path removed."""
    return _lineage_key(model).rsplit("/", 1)[-1]


def _validated_lineage(lineage: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(lineage, Mapping):
        raise TypeError(f"lineage must be a mapping of tag to base model id, got {type(lineage).__name__}")
    out: dict[str, str] = {}
    declared_as: dict[str, str] = {}
    for tag, base in lineage.items():
        if not isinstance(base, str) or not base.strip():
            raise ValueError(f"lineage[{tag!r}] must be a non-empty string naming a base model, got {base!r}")
        key = _lineage_key(tag)
        if not key:
            raise ValueError("lineage keys must be non-empty model tags")
        _check_name(base)
        if key in out:
            raise ValueError(
                f"lineage keys {declared_as[key]!r} and {tag!r} name the same model (both read as {key!r}); "
                "declare each model once"
            )
        out[key] = base.strip()
        declared_as[key] = tag
    return out


def register_lineage(lineage: Mapping[str, str]) -> None:
    """Remember ``{fine-tune tag: base model id}`` for every later call in this process.

    Entries are merged into the module-level registry and are used by every
    function in this module. A later registration replaces an earlier one for the
    same key, and a mapping passed to a single call replaces the registry's entry
    for the same key. The mapping is validated before anything is stored, so a
    bad entry leaves the registry unchanged. Two keys that read as the same model
    once cleaned (``Tune`` and ``tune:v2``) raise ``ValueError``. The registry is process-global
    state; libraries that call this module should take a ``lineage`` argument
    instead of registering.
    """
    global _registered
    _registered = {**_registered, **_validated_lineage(lineage)}


def clear_registered_lineage() -> None:
    """Forget everything stored by :func:`register_lineage`."""
    global _registered
    _registered = {}


def _declared_base(model: str, merged: Mapping[str, str]) -> str | None:
    """The declared base of ``model``: the full tag first, then the name without its ``org/`` path."""
    for key in (_lineage_key(model), _normalize(model)):
        base = merged.get(key)
        if base is not None:
            return base
    return None


def _merged(lineage: Mapping[str, str] | None) -> dict[str, str]:
    merged = dict(_registered)
    if lineage:
        merged.update(_validated_lineage(lineage))
    return merged


def _prefix_family(name: str, start: int = 0) -> str | None:
    """Family of the token that begins at ``start`` in ``name`` (``match`` at an offset copies nothing)."""
    return next((family for pattern, family in _PATTERNS if pattern.match(name, start)), None)


def _mention_family(name: str, start: int) -> str | None:
    """Maker mentioned by the token at ``start`` through a mention-only pattern, or ``None``."""
    return next((maker for pattern, maker in _MENTION_PATTERNS if pattern.match(name, start)), None)


def _token_starts(name: str) -> Iterator[int]:
    """Offsets at which a token of ``name`` begins: 0, and the character after any non-alphanumeric one.

    Any character that is not a letter or a digit in any script ends a token:
    ``-``, ``_``, ``.``, a space, a tab, ``+``, ``,``, ``:``, parentheses, a
    non-breaking hyphen, an en dash and so on.
    """
    yield 0
    for index, char in enumerate(name):
        if not char.isalnum() and index + 1 < len(name):
            yield index + 1


def _name_makers(name: str) -> tuple[str | None, tuple[str, ...]]:
    """``(family the name begins with, every distinct maker the name mentions)``.

    The name table is applied at the start of every token, so ``distill-qwen``
    mentions ``alibaba`` while ``qwenlike`` does not (a prefix must end at a
    name boundary), and ``gemma-gemini-x`` mentions only ``google``. A token
    that the table cannot place may still mention a maker through a
    mention-only pattern (``codegemma``, a maker label); that adds to the
    makers but never to the leading family.
    """
    leading: str | None = None
    makers: list[str] = []
    for start in _token_starts(name):
        maker = _prefix_family(name, start)
        if start == 0:
            leading = maker
        if maker is None:
            maker = _mention_family(name, start)
        if maker is not None and maker not in makers:
            makers.append(maker)
    return leading, tuple(makers)


def _split_at(text: str, cuts: list[int]) -> list[str]:
    """``text`` cut at the (ascending) offsets in ``cuts``."""
    bounds = [0, *cuts, len(text)]
    return [text[low:high] for low, high in zip(bounds, bounds[1:])]


def _camel_makers(name: str, cuts: list[int]) -> tuple[str, ...]:
    """Makers mentioned by words that a camel-case boundary starts or ends (``DistillQwen``, ``DeepSeekV3``).

    ``cuts`` are the boundary offsets in the lowercase ``name``. Lowercasing
    glues ``DistillQwen`` into one word, so a token is also read from every
    boundary, and every token is also read as if it ended at each of the next
    ``_CAMEL_REACH`` boundaries: ``DeepSeekV3`` has a boundary inside ``DeepSeek``,
    so the word is read as ending at the one after it. This scan adds mentions;
    it never places a name.
    """
    boundaries = set(cuts)
    makers: list[str] = []
    for start in sorted(boundaries.union(_token_starts(name))):
        ends = [cut for cut in cuts if cut > start][:_CAMEL_REACH]
        views = [name[:end] for end in ends]
        if start in boundaries:
            views.append(name)
        for view in views:
            maker = _prefix_family(view, start) or _mention_family(view, start)
            if maker is not None and maker not in makers:
                makers.append(maker)
    return tuple(makers)


def _name_mentions(model: str, invisible: str) -> tuple[str | None, tuple[str, ...]]:
    """``(family the name begins with, makers the name, its camel-case words and its tag mention)``.

    ``invisible`` is what an invisible (``Cf``) character becomes, see ``_clean``.
    """
    cased = _clean(model, invisible).strip().rpartition("/")[2]
    lowered, cuts = _lower_with_cuts(cased, invisible)
    name, _, tag = lowered.partition(":")
    leading, makers = _name_makers(name)
    if cuts:
        # Two camel-case readings, both only adding mentions: every boundary written as a
        # hyphen (CommandR is command-r), and words that may end at a later boundary
        # (DeepSeekV3: the word DeepSeek has a boundary inside it).
        hyphenated = "-".join(_split_at(lowered, cuts))
        makers = tuple(dict.fromkeys((*makers, *_name_makers(hyphenated)[1], *_camel_makers(lowered, cuts))))
    if tag:
        makers = tuple(dict.fromkeys((*makers, *_name_makers(tag)[1])))
    return leading, makers


def _resolve(model: str, merged: Mapping[str, str]) -> tuple[str | None, tuple[str, ...]]:
    """``(family or None, makers the final name mentions)`` for ``model``.

    A declared lineage entry is followed first (a fine-tune of a fine-tune is
    followed, up to ``_MAX_LINEAGE_HOPS`` declared hops); otherwise the name
    table decides. A declared base wins over the name because it is explicit
    knowledge about this particular model, while the name is a guess. The family
    comes from the name; the makers mentioned come from the name **and** the
    ``:tag`` (``deepseek-r1:7b-qwen-distill-q4_K_M`` says two makers in its tag).
    A name that begins with a known family but also mentions a different maker
    resolves to ``None`` (ambiguous), and the second element lists the makers it
    mentions. A lineage that loops back on itself, or is longer than the hop
    limit, is a configuration error and raises ``ValueError`` (not a
    :class:`FamilyIndependenceError`) rather than resolving to anything.
    """
    seen = {_lineage_key(model)}
    current = model
    for _ in range(_MAX_LINEAGE_HOPS + 1):  # N declared hops need N + 1 lookups: the last finds no entry
        base = _declared_base(current, merged)
        if base is None:
            leading, makers = _name_mentions(current, "")
            if _clean(current, " ") != _clean(current, ""):
                # An invisible character may stand where a person would put a separator
                # (llama3 + zero-width space + qwen3), or sit inside a word (qw + zero-width
                # space + en). The first scan deleted it; read it also as a separator, and
                # keep every maker either reading finds. Only the first reading places a name.
                makers = tuple(dict.fromkeys((*makers, *_name_mentions(current, " ")[1])))
            return (leading if len(makers) == 1 else None), makers
        key = _lineage_key(base)
        if key in seen:
            raise ValueError(f"lineage for {model!r} loops back to {base!r}")
        seen.add(key)
        current = base
    raise ValueError(f"lineage for {model!r} is longer than {_MAX_LINEAGE_HOPS} hops")


def resolve_base_model(model: str, *, lineage: Mapping[str, str] | None = None) -> str | None:
    """The base model id declared for ``model`` (one hop), or ``None``.

    Looks in ``lineage`` and in the registry. The ``:tag`` part of ``model`` is
    ignored, and so is any ``org/`` path when no entry is keyed with it.
    """
    return _declared_base(model, _merged(lineage))


def model_family(model: str, *, lineage: Mapping[str, str] | None = None) -> str:
    """Family label (the maker) of a tag, a hub repository id, a family label or a declared fine-tune.

    ``qwen3:8b``, ``qwen3-coder:30b``, ``qwq:32b`` and ``Qwen/Qwen2.5-7B-Instruct``
    give ``alibaba``; ``gemma3:27b`` and ``gemini-2.5-pro`` give ``google``;
    ``gpt-oss:120b``, ``gpt-4o`` and ``o3-mini`` give ``openai``; ``llama3.1:70b``
    gives ``meta``. The maker labels themselves and the older line words
    (``qwen``, ``gemma``, ``llama``, ``claude``) are accepted as declared
    labels. A name in ``lineage`` (or in the registry) resolves through its
    declared base model. Anything the table cannot place, including a name that
    mentions two different makers, is returned as its normalized name, which is
    not a member of :data:`KNOWN_FAMILIES`; :func:`assert_independent` treats
    that as unknown. When the normalized name of such a model is itself a family
    label (``mistral:7b-llama2`` normalizes to ``mistral``), it is returned with
    ``unknown:`` in front, so an unplaced name never reads as a known family.
    A name longer than 512 characters raises ``ValueError``.
    """
    family, _ = _resolve(model, _merged(lineage))
    if family is not None:
        return family
    name = _normalize(model)
    return f"unknown:{name}" if name in KNOWN_FAMILIES else name


def assert_independent(proposer: str, critic: str, *, lineage: Mapping[str, str] | None = None) -> None:
    """Raise unless ``critic`` is verifiably from a different maker than ``proposer``.

    Raises :class:`UnknownFamilyError` when either family cannot be determined
    ("cannot tell" never passes as "independent"; declare the base model in
    ``lineage`` or pass a maker label such as ``"alibaba"``), including when a
    name mentions more than one maker, and :class:`SameFamilyError` when both
    resolve to the same family. Both are subclasses of
    :class:`FamilyIndependenceError`. A model name (or a lineage key or base)
    longer than 512 characters raises ``ValueError``; the critic is not called
    either way. Call it before the critic sees the draft.
    """
    merged = _merged(lineage)
    resolved = [(role, name, *_resolve(name, merged)) for role, name in (("proposer", proposer), ("critic", critic))]
    problems: list[str] = []
    ambiguous = False
    for role, name, family, makers in resolved:
        if family is not None:
            continue
        if len(makers) > 1:
            ambiguous = True
            problems.append(f"{role} {name!r} (the name mentions more than one maker: {' and '.join(makers)})")
        else:
            problems.append(f"{role} {name!r}")
    if problems:
        hint = (
            " A name that carries more than one maker's lineage is refused until its lineage is declared."
            if ambiguous
            else ""
        )
        raise UnknownFamilyError(
            f"cannot verify model-family independence: unknown model family for {', '.join(problems)} "
            "(not in the family table and no declared lineage)."
            f"{hint} Declare the base model with lineage={{'<tag>': '<base model id>'}} or "
            "register_lineage(...), or pass the maker label."
        )
    proposer_family = resolved[0][2]
    critic_family = resolved[1][2]
    if proposer_family == critic_family:
        raise SameFamilyError(
            f"critic {critic!r} (family {critic_family!r}) shares the proposer family of "
            f"{proposer!r} (family {proposer_family!r}); a judge from the same maker as the model it judges is "
            "prone to self-preference bias. Use a critic from a different maker."
        )
