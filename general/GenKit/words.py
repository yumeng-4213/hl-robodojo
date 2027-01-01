"""Reads an instruction into a short program of general actions. Ordinary English only: nothing here names a task.

read("Stack the red cup on the blue box") -> [Act("stack", things=[NP(cup, red)], on=NP(box, blue))]
"""
import re
from dataclasses import dataclass, field, replace

from .lexicon import SIZES

COLORS = {w: c for c, ws in {"red": "red crimson scarlet", "orange": "orange", "yellow": "yellow golden gold", "green": "green lime", "cyan": "cyan turquoise teal",
          "blue": "blue navy", "purple": "purple violet", "pink": "pink magenta", "white": "white", "black": "black", "gray": "gray grey silver", "brown": "brown wooden beige"}.items() for w in ws.split()}
ADVERBS = {"once": 1, "twice": 2, "thrice": 3}
NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())} | {"both": 2, "pair": 2, "single": 1}
# verb -> general action
VERBS = {w: a for a, ws in {
    "stack": "stack pile nest build", "swap": "swap exchange switch interchange", "cover": "cover hide", "uncover": "uncover reveal unveil",
    "press": "press tap click hit", "arrange": "arrange sort order rank line", "align": "align straighten", "push": "push slide shove nudge", "sweep": "sweep brush_into",
    "place": "put place move set insert drop bring transfer deposit store pack throw toss plug fit load return_to hang", "pick": "pick grab lift take grasp raise", "pour": "pour empty_into tip", "open": "open", "close": "close shut",
    "solve": "complete solve calculate", "turn": "turn rotate twist tighten screw_in", "fold": "fold", "wait": "wait", "claim": "declare claim announce meld", "strike": "strike beat knock",
    "reset": "reset return", "remember": "remember memorize note observe recall", "use": "use"}.items() for w in ws.split()}
IRREGULAR = {"placing": "place", "putting": "put", "using": "use", "tapping": "tap", "swapping": "swap", "aligned": "align", "moving": "move", "sliding": "slide", "returning": "return", "uses": "use",
             "boxes": "box", "knives": "knife", "shelves": "shelf", "dishes": "dish", "glasses": "glass", "matches": "match"}
# noun -> what kind of thing it is, as far as the hands care
NOUNS = {w: k for k, ws in {
    "block": "block cube brick box piece", "vessel": "bowl cup mug glass pot basin", "button": "button switch key", "pad": "mat pad coaster plate tray", "sign": "card label sign note",
    "tool": "square ruler stick rod bar tool", "figure": "doll figure toy statue figurine", "ball": "ball marble sphere", "thing": "object item thing", "sum": "equation formula calculation", "arm": "arm robot gripper hand position"}.items() for w in ws.split()}
PROPERTIES = set("color size shape position orientation direction number order row line straight time left right middle center place texture way time times".split())   # words about things, not things
SMALL = set("the a an all of its their his her to and or then by with on in into onto from up down as is are be it them each every after before until while at for that which first last second third fourth fifth".split())
SIDES = {"left": ("x", -1), "right": ("x", 1), "bottom": ("z", -1), "top": ("z", 1), "front": ("y", -1), "back": ("y", 1), "smallest": ("size", -1), "largest": ("size", 1), "biggest": ("size", 1),
         "shortest": ("height", -1), "tallest": ("height", 1), "small": ("size", -1), "large": ("size", 1), "big": ("size", 1), "short": ("height", -1), "tall": ("height", 1), "darkest": ("light", -1), "lightest": ("light", 1)}
KNOWN = set(COLORS) | set(NUMBERS) | set(VERBS) | set(NOUNS) | SMALL | set(SIDES) | set(IRREGULAR) | {"order", "row", "times", "number", "empty", "size"}


COMPOUND = {("set", "square"), ("press", "button"), ("push", "button"), ("number", "card")}


@dataclass
class NP:
    noun: str = None           # the word
    kind: str = None           # its class in NOUNS, None for an unknown word
    count: int = None
    color: str = None
    words: tuple = ()          # every other describing word ("empty", "t-shaped", "different")
    ref: bool = False          # "it", "them": the things of an earlier action
    many: bool = field(default=False, repr=False)    # "all the eggs", "each cup"


@dataclass
class Act:
    do: str
    things: list = field(default_factory=list)
    order: tuple = None        # (axis, direction) for "from left to right", or a list of colours
    sort: tuple = None         # a second "from .. to .." : the property that must grow along `order`
    tool: NP = None            # "with/using X"
    on: NP = None              # "on/into/to X"
    times: object = None       # a number, or an NP to read it from
    toward: tuple = None       # "to the left": (axis, direction)
    each: str = None           # "after each move" -> repeat this act after every step of the others
    confirm: bool = False      # "to confirm"
    keep_pose: bool = False    # "with the correct orientations"
    source: NP = field(default=None, repr=False)     # "from X", where X is a thing
    far: float = field(default=None, repr=False)     # "by 10 cm", in metres
    hand: str = field(default=None, repr=False)      # "hand it over to the right hand": the hand that goes on with it
    extreme: str = field(default=None, repr=False)   # "the largest possible number"


def stem(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w in KNOWN:
        return w
    for end, new in (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e")):
        if w.endswith(end) and w[:-len(end)] + new in KNOWN:
            return w[:-len(end)] + new
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def unglue(w):
    """'ofred' -> 'of red': a missing space between two known words."""
    if stem(w) in KNOWN or "-" in w:
        return [w]
    for i in range(2, len(w) - 1):
        if w[:i] in SMALL and stem(w[i:]) in KNOWN - SMALL:
            return [w[:i], w[i:]]
    return [w]


UNITS = {"cm": .01, "centimeter": .01, "centimeters": .01, "centimetre": .01, "centimetres": .01, "mm": .001, "m": 1.}


def distance(text):
    """'by 10 cm' -> (.10, the text without it)."""
    m = re.search(r"\b(?:by|about)?\s*(\d+(?:\.\d+)?)\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")\b", text.lower())
    return (float(m[1]) * UNITS[m[2]], text[:m.start()] + " " + text[m.end():]) if m else (None, text)


def tokens(text):
    out = []
    text = re.sub(r"\b([a-z]+)-(?:handled|capped|tipped|trimmed|striped|dotted|rimmed|lidded)\b", r"\1handled", text.lower())         # the colour of a part, not of the whole
    text = re.sub(r"\b([a-z]+ [a-z]+) with (?:an? )?([a-z]+) (?:stripes?|dots?|spots?|handles?|lids?|caps?|trims?|rims?|patterns?)\b", lambda m: f"{m[2]}handled {m[1]}" if m[2] in COLORS else m[0], text)          # the colour of a part, said afterwards
    text = re.sub(r"\b([a-z]+)-and-([a-z]+)\b", r"\1twotone\2", text)
    for w in re.findall(r"[a-z]+(?:-[a-z]+)*|\d+|[,.;:]", text.lower()):
        out += unglue(w)
    return out


def phrases(tk):
    """Noun phrases in a token list, with their (start, end)."""
    out, i = [], 0
    while i < len(tk):
        if tk[i] in ("it", "them", "they"):
            out.append((i, i + 1, NP(ref=True)))
            i += 1
            continue
        j, np_, desc = i, NP(), []
        while j < len(tk):
            w, s = tk[j], stem(tk[j])
            if w in ("the", "a", "an", "all", "its", "their", "each", "every", "other", "of", "first", "second", "third", "fourth", "fifth") and np_.noun is None and (w != "of" or np_.count):
                pass
            elif s in NUMBERS or w.isdigit():
                np_.count = int(w) if w.isdigit() else NUMBERS[s]
            elif s in COLORS and np_.noun is None:
                np_.color = COLORS[s]
            elif j + 1 < len(tk) and (s, stem(tk[j + 1])) in COMPOUND and s not in NOUNS:
                desc.append(s)
            elif s in NOUNS and not (s in VERBS and j == i):
                np_.noun, np_.kind = s, NOUNS[s]        # the last noun wins: "nesting dolls", "number cards"
                x = tk[j + 1] if j + 1 < len(tk) else ""
                if stem(x) in SIZES and stem(x) not in NOUNS and stem(x) not in VERBS and stem(x) not in PROPERTIES and w not in ("it", "them"):       # "hand bell", "box cutter": the last word names it
                    desc.append(s)
                    np_.noun, np_.kind = stem(x), None
                    j += 2
                    break
                if x.isalpha() and i > 0 and tk[i - 1] in ("on", "onto", "into", "in", "from") and stem(x) not in KNOWN and x not in KNOWN and not x.endswith(("ly", "ing", "ed")) and (j + 2 >= len(tk) or not tk[j + 2].isalpha() or tk[j + 2] in SMALL):
                    desc.append(s)                      # "the mug rack" is a rack
                    np_.noun, np_.kind = stem(x), None
                    j += 2
                    break
                if stem(x) not in NOUNS:
                    j += 1
                    break
                desc.append(s)
            elif w.endswith("ly") and desc:
                break
            elif w.endswith("handled") or "twotone" in w:
                desc.append(w)
            elif w.isalpha() or "-" in w:
                if (s in VERBS and not (w.endswith(("ing", "ed")) and j > i)) or w in SMALL or (s in SIDES and np_.noun is None and j + 1 < len(tk) and tk[j + 1] in ("to", ",", ".")):
                    break
                desc.append(w)
            else:
                break
            j += 1
        after = stem(tk[j]) if j < len(tk) else ""
        if np_.noun is None and tk[max(i, j - 1)] == "numbers":          # "the numbers" are things, "the number" is a property
            np_.noun, np_.kind = "number", "sign"
        if np_.noun is None and desc and (tk[i] in ("the", "a", "an", "all", "its", "their", "each", "every") or np_.count) and stem(desc[-1]) not in PROPERTIES and after not in PROPERTIES:
            np_.noun = stem(desc.pop())          # an unknown word in a noun's place
        if np_.noun:
            np_.words = tuple(d for d in desc if d != np_.noun)
            np_.many = any(w in ("all", "each", "every") for w in tk[i:j]) or tk[j - 1].endswith("s") and not tk[j - 1].endswith("ss")
            out.append((i, j, np_))
            i = j
        else:
            i += 1
    return out


def ranges(tk):
    """All 'from A to B' with A, B in SIDES -> [(axis, direction of B)]."""
    out = []
    for i, w in enumerate(tk):
        if w == "from" and "to" in tk[i:i + 4]:
            j = tk.index("to", i)
            a, b = (next((SIDES[x] for x in part if x in SIDES), None) for part in (tk[i + 1:j], tk[j + 1:j + 3]))
            if a and b and a[0] == b[0]:
                out.append(b)
    return out


def clauses(tk):
    """Cut at punctuation and 'and/then' when a verb follows; a leading 'use X to', 'using X' stays with its verb."""
    cut, cur = [], []
    starts = lambda w: stem(w) in VERBS and not w.endswith("ed")
    for i, w in enumerate(tk):
        nxt = [x for x in tk[i + 1:i + 5] if x not in ("and", "then", "the", ",")][:1]
        verb = bool(nxt) and starts(nxt[0])
        if w == ":":
            continue
        if w in ".;" or (w in (",", "and", "then") and verb and not (w == "and" and len(cur) == 1 and starts(cur[0]))):
            cut.append(cur)
            cur = []
        elif w != "then":
            cur.append(w)
    return [c for c in cut + [cur] if c]


def shares(c):
    """'pour X from A into B, from C into D and from E into F' -> three clauses with the verb of the first; 'put A into B, C into D' likewise. Every part must say where to."""
    st = [stem(w) for w in c]
    v = next((i for i, s in enumerate(st) if s in VERBS), None)
    if v is None:
        return [c]
    goal = [i for i, w in enumerate(c) if w in ("into", "onto", "in", "on") and i > v]
    if len(goal) < 2:
        return [c]
    parts, cur = [], []
    for i, w in enumerate(c):
        if w in (",", "and") and any(g < i for g in goal) and any(x in ("into", "onto", "in", "on") for x in cur) and (i + 1 < len(c)):
            parts.append(cur)
            cur = []
        elif not (w in (",", "and") and not cur):
            cur.append(w)
    parts.append(cur)
    if len(parts) < 2 or not all(any(x in ("into", "onto", "in", "on") for x in p[1:]) and len(phrases(p)) > 1 for p in parts):
        return [c]
    lead = parts[0]
    head = lead[:v + 1]                                                 # "put"
    what = lead[:lead.index("from")] if "from" in lead else head        # "pour the liquid"
    return [lead] + [(what if p[0] == "from" else head) + p for p in parts[1:]]


def read(text):
    acts, seen, held, first = [], [], None, []
    far, text = distance(text)
    made = re.search(r"\b(?:build|make|construct|assemble) (?:a|an|the) (?:\w+ )?(?:tower|house|castle|bridge|structure|building|pyramid)\b,? (?:by )?(?:using|with|from|out of|of) (.*)", text, re.I)
    if made and re.search(r"\b(?:and|boards?|planks?|parts|pieces)\b", made.group(1), re.I):            # several sorts of parts: think out what carries what
        return [Act("build", [p for _, _, p in phrases(tokens(made.group(1)))])]
    if re.search(r"\bplay\b", text, re.I):                                # a game with known rules
        from .game import GAMES
        game = next((g for g in GAMES if g in re.sub(r"[^a-z]", "", text.lower())), None)
        if game:
            one = Act("play")
            one.game, one.second = game, bool(re.search(r"\bsecond\b|\b(?:let|after) (?:the|your) opponent\b|\bopponent (?:goes|plays|moves|starts) first\b", text, re.I))
            one.full = bool(re.search(r"\b(?:fill|full)\b", text, re.I))          # to the last cell, whoever wins
            return [one]
    shown = re.search(r"\b(?:observe|watch|remember|memori[sz]e|look at|see|recall|imitate|mimic|copy|repeat)\b", text, re.I) and \
        re.search(r"\b(?:same|shown|demonstrated|observed) (?:\w+ )?(?:order|sequence|way|steps)\b|\b(?:imitate|mimic|repeat)\b", text, re.I)
    for c in [p for c in clauses(tokens(text)) for p in shares(c)]:
        st = [stem(w) for w in c]
        P = phrases(c)
        tool, end = None, 0
        # "use X to VERB ..." / "... using X" / "... with X"
        if "use" in st:
            u = st.index("use")
            tool, end = next(((p, b) for a, b, p in P if a > u), (None, 0))
            P = [q for q in P if q[2] is not tool]
        u0 = "use" in st and st.index("use") == 0
        v = next((i for i, s in enumerate(st) if s in VERBS and s != "use" and not (u0 and i < end) and not any(a <= i < b for a, b, _ in P)), None)
        if v is None:
            held = tool or held             # "Using the stick, ..." belongs to the next clause
            continue
        tool, held = tool or held, None
        a = Act(VERBS[st[v]], tool=tool)
        R = ranges(c)
        a.toward = next((SIDES[st[i + 2]] for i in range(len(st) - 2) if st[i] in ("to", "toward") and st[i + 1] == "the" and st[i + 2] in SIDES), None) if not R else None
        a.order, a.sort = (R + [None, None])[:2]
        # "in the order (of|:) red, green and blue"
        named = {i for x, y, _ in P for i in range(x, y)}
        loose = [i for i, s in enumerate(st) if s in COLORS and i not in named]
        if len(loose) > 1:
            cols = [COLORS[st[i]] for i in loose]
            if True:
                a.sort, a.order = (a.order if a.order else None), cols
        for i, j, p in P:
            before = st[max(0, i - 2):i]
            if before[-1:] == ["from"] and i > v and a.things:         # where they are now
                a.source = p
                continue
            if p.kind == "arm":
                continue
            if before[-1:] == ["with"] and a.tool is None and p.kind in ("tool", "vessel", "thing"):
                a.tool = p
            elif "accord" in " ".join(st[max(0, i - 3):i]) or "show" in st[j:j + 2]:
                a.times = p
            elif before[-1:] and before[-1] in ("on", "onto", "into", "in", "to") and i > v:
                a.on = p
            else:
                a.things.append(p)
        n = next((ADVERBS[s] for s in st if s in ADVERBS), None)
        for i, s in enumerate(st[1:], 1):       # "three times"
            if s in ("time", "times") and (st[i - 1] in NUMBERS or st[i - 1].isdigit()):
                n = NUMBERS.get(st[i - 1]) or int(st[i - 1])
        a.times = a.times or n
        if a.times in a.things:
            a.things.remove(a.times)
        if "after" in st and ("each" in st or "every" in st):
            a.each = "after"
        a.confirm = "confirm" in st
        if st[v] == "line" and not a.sort:
            a.do = "align"
        a.keep_pose = any(w.startswith("orientation") or w.startswith("direction") for w in c)
        if a.do in ("align", "push") and any(w in ("row", "line", "aligned", "straight") for w in c):
            a.do = "align"
        if a.do == "remember" or (a.do in ("pick",) and len(clauses(tokens(text))) > 1):
            first += a.things
            seen = [p for p in a.things if not p.ref] or seen      # looking and lifting are part of every action
            continue
        real = [p for p in a.things if not p.ref]
        if real:
            a.things = real
            seen = seen if a.each or a.confirm else real
        elif a.do != "reset":
            a.things = seen or [NP("object", "thing")]                  # it does not say what: anything that is not the goal
        a.extreme = next(({"smallest": "smallest", "lowest": "smallest"}.get(st[i], "largest") for i in range(len(st)) if c[i] in ("largest", "biggest", "highest", "greatest", "smallest", "lowest") and any(w in ("number", "value") for w in st[i + 1:i + 3])), None)
        if a.do == "place" and acts and (acts[-1].do == "solve" or acts[-1].extreme):           # "... and place them on the pad": that is how it is written down
            acts[-1].on = acts[-1].on or a.on
            continue
        if a.do == "place" and acts and acts[-1].do == "swap":       # "... and place them back with the correct orientations"
            acts[-1].keep_pose |= a.keep_pose
            continue
        a.far = far
        if a.do == "strike" and a.tool is None and first:
            a.tool = first[-1]
        given = re.search(r"\b(?:hand|pass|give|transfer|move)\b[^,.;]*? to (?:the |your )?(left|right) (?:hand|arm|gripper)\b", text, re.I)
        a.hand = given and given.group(1).lower()
        if a.do == "sweep":                                     # what it is done with may have been named earlier: "pick up the broom, then ..."
            a.source = a.source or next((p for p in first if p.noun not in [t.noun for t in a.things]), None)
        both = [VERBS[s] for i, s in enumerate(st[:v + 3]) if i > v and s in VERBS and st[i - 1] == "and"]
        if both and both[0] != a.do and real:                   # "insert and tighten each screw into ...": two actions on the same things
            acts.append(a)
            a = replace(a, do=both[0])
        if shown and a.do in ("place", "arrange"):              # somebody shows it first
            a.do = "repeat"
        acts.append(a)
    return acts


ACROSS = {"left": 0., "leftmost": 0., "middle": .5, "center": .5, "central": .5, "right": 1., "rightmost": 1., "first": 0., "second": .5, "third": 1., "last": 1.}


def named(acts):
    """'put A things into the left box, B things into the middle box and C things into the right box' -> one sorting, with the names of the kinds and the side each goes to."""
    P = [a for a in acts if a.do == "place" and len(a.things) == 1 and a.on is not None and any(w in ACROSS for w in a.on.words)]
    if len(P) < 2 or len({a.on.noun for a in P}) > 1 or len({next(w for w in a.on.words if w in ACROSS) for a in P}) < len(P) or any(a.things[0].count == 1 for a in P):
        return acts
    names = []
    for a in P:
        n = a.things[0]
        if n.noun in ("object", "item", "thing", "product", "one", "stuff") and n.words:            # "watch objects" are watches
            n = replace(n, noun=n.words[-1], words=n.words[:-1], kind=NOUNS.get(n.words[-1]))
        names.append((n, ACROSS[next(w for w in a.on.words if w in ACROSS)]))
    one = Act("arrange", [NP("object", "thing")], on=replace(P[0].on, words=tuple(w for w in P[0].on.words if w not in ACROSS), count=len(P)))
    one.names = names
    out = []
    for a in acts:
        if a is P[0]:
            out.append(one)
        elif not any(a is p for p in P):
            out.append(a)
    return out
