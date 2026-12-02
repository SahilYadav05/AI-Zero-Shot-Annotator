"""Natural-language annotation prompt parser.

Turns text such as "two white fish and one yellow fish" or "annotate the
leftmost red car please" into structured :class:`Query` requests.  The same
parser is used for typed prompts and speech transcripts.
"""
from dataclasses import dataclass, field
import re

COLORS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown',
          'black', 'white', 'gray', 'silver', 'gold', 'dark']
COLOR_ALIASES = {
    'grey': 'gray', 'golden': 'gold', 'violet': 'purple', 'cyan': 'blue', 'navy': 'blue',
    'teal': 'green', 'maroon': 'red', 'crimson': 'red', 'scarlet': 'red', 'beige': 'white',
    'cream': 'white', 'ivory': 'white', 'silvery': 'silver', 'tan': 'brown', 'pale': 'white',
    'whitish': 'white', 'reddish': 'red', 'yellowish': 'yellow', 'bluish': 'blue', 'greenish': 'green',
    'blackish': 'black', 'orangish': 'orange', 'brownish': 'brown', 'pinkish': 'pink',
}
NUMBERS = {
    'a': 1, 'an': 1, 'one': 1, 'single': 1, 'two': 2, 'pair': 2, 'couple': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12,
    'dozen': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
    'eighteen': 18, 'nineteen': 19, 'twenty': 20, 'both': 2,
}
# Whisper hears "to fish"/"too cars" for "two"; only accepted directly before a noun phrase.
SOUND_ALIKE_NUMBERS = {'to': 2, 'too': 2, 'for': 4, 'won': 1}
SELECTIONS = {
    'leftmost': 'leftmost', 'left': 'leftmost', 'rightmost': 'rightmost', 'right': 'rightmost',
    'topmost': 'topmost', 'top': 'topmost', 'upper': 'topmost', 'uppermost': 'topmost',
    'bottommost': 'bottommost', 'bottom': 'bottommost', 'lower': 'bottommost', 'lowest': 'bottommost',
    'largest': 'largest', 'biggest': 'largest', 'smallest': 'smallest', 'tiniest': 'smallest',
    'nearest': 'largest', 'closest': 'largest', 'center': 'center', 'centre': 'center',
    'middle': 'center', 'central': 'center', 'confident': 'confidence', 'clearest': 'confidence',
}
LEADING_FILLER = [
    'can you please', 'could you please', 'can you', 'could you', 'would you', 'i want you to',
    'i want to', 'i would like to', "i'd like to", 'please', 'kindly', 'hey', 'ok', 'okay',
    'annotate', 'segment', 'detect', 'find', 'mark', 'label', 'highlight', 'select', 'track',
    'show me', 'show', 'get', 'outline', 'mask', 'identify', 'locate', 'count', 'give me',
]
FILLER_WORDS = {'the', 'all', 'every', 'each', 'any', 'of', 'only', 'just', 'please', 'some',
                'colored', 'coloured', 'color', 'colour', 'object', 'objects', 'thing', 'things',
                'most', 'one', 'ones', 'there', 'here', 'visible', 'kind', 'type', 'that', 'are', 'is',
                'which', 'with', 'in', 'those', 'these', 'them', 'me', 'out', 'up', 'very', 'bright',
                'light', 'deep', 'uh', 'um', 'umm', 'er', 'erm', 'ah', 'hmm', 'like', 'so', 'well', 'now',
                'then', 'also', 'actually', 'basically', 'okay', 'ok', 'right'}
SUFFIX_PATTERN = re.compile(
    r'\b(?:in|on|from|inside|within|across|throughout)\s+(?:the|this|that|my|our|a)?\s*'
    r'(?:image|picture|photo|photograph|frame|frames|video|clip|scene|footage|movie|shot)s?\b.*$')
CONTEXT_WORDS = re.compile(r'\b(?:image|picture|photo|photograph|video|clip|scene|footage)s?\b')
NEGATION = re.compile(r"\b(?:except|excluding|exclude|but not|not|no|without|other than|apart from|don't|dont)\b")
IRREGULAR = {
    'fishes': 'fish', 'fish': 'fish', 'people': 'person', 'persons': 'person', 'men': 'man',
    'women': 'woman', 'children': 'child', 'mice': 'mouse', 'geese': 'goose', 'teeth': 'tooth',
    'feet': 'foot', 'sheep': 'sheep', 'deer': 'deer', 'hippopotami': 'hippopotamus',
    'hippos': 'hippopotamus', 'hippo': 'hippopotamus', 'octopi': 'octopus', 'cacti': 'cactus',
    'leaves': 'leaf', 'knives': 'knife', 'wolves': 'wolf', 'shelves': 'shelf', 'calves': 'calf',
    'buses': 'bus', 'glasses': 'glasses', 'species': 'species', 'series': 'series', 'jellyfish': 'jellyfish',
    'corals': 'coral', 'anemones': 'anemone', 'goldfishes': 'goldfish', 'koi': 'koi', 'salmon': 'salmon',
    'trout': 'trout', 'tuna': 'tuna', 'shrimp': 'shrimp', 'squid': 'squid', 'aircraft': 'aircraft',
}
# Whisper often merges "<color> fish" into one word ("Redfish", "Whitefish").
MERGED_COLOR_NOUN = re.compile(r'\b(' + '|'.join([c for c in COLORS if c != 'dark'] + ['grey']) + r')(fish|fishes|car|cars)\b')
SPEECH_FIXES = [(re.compile(r'\b(?:pieces|peaces|fees|fist|fits|fiche|phish|fush)\b'), 'fish')]
# Object names whose first word would otherwise be read as a colour, position or filler word
# ("top hat" is not the topmost hat, "red panda" is not a red panda-bear). Kept as one token while parsing.
COMPOUND_NOUNS = [
    'top hat', 'tank top', 'spinning top', 'table top', 'traffic light', 'street light', 'light bulb',
    'light switch', 'ceiling light', 'light pole', 'left hand', 'right hand', 'left shoe', 'right shoe',
    'red panda', 'blue jay', 'blue whale', 'black widow', 'green bean', 'black bear', 'brown bear',
    'white board', 'great white shark', 'white shark', 'red cross', 'orange juice',
    'center console', 'middle finger', 'dark chocolate',
]
COMPOUND_PATTERNS = [(re.compile(r'\b' + name.replace(' ', r'\s+') + r'(s|es)?\b'), name.replace(' ', '_'))
                     for name in sorted(COMPOUND_NOUNS, key=len, reverse=True)]
# Filler words that are a real part of an object name once the name has started ("porch light").
NOUN_TAIL_WORDS = {'light', 'well', 'top'}


@dataclass
class Query:
    raw: str
    label: str
    object_name: str
    quantity: int | None = None
    colors: list = field(default_factory=list)
    color_mode: str = 'any'          # any: one listed color is enough; all: every color required
    selection: str = 'confidence'    # how to choose when a quantity is requested

    @property
    def detector_phrase(self):
        """Phrase used for Grounding DINO. The colour is checked separately by CLIP + HSV."""
        return self.object_name


def normalize_color(word):
    word = word.lower()
    return word if word in COLORS else COLOR_ALIASES.get(word)


def singular(word):
    if word in IRREGULAR:
        return IRREGULAR[word]
    if len(word) <= 3 or word.endswith(('ss', 'us', 'is', 'ics')):
        return word
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'xes', 'zes', 'sses', 'oes')):
        return word[:-2]
    if word.endswith('s'):
        return word[:-1]
    return word


def singular_phrase(phrase):
    words = phrase.split()
    if words:
        words[-1] = singular(words[-1])
    return ' '.join(words)


def clean_text(text):
    text = text.lower().replace('’', "'")
    text = re.sub(r'[^a-z0-9\s,&+\'-]', ' ', text)
    text = text.replace('&', ' and ').replace('+', ' and ').replace('-', ' ')
    text = MERGED_COLOR_NOUN.sub(r'\1 \2', text)
    for pattern, replacement in SPEECH_FIXES:
        text = pattern.sub(replacement, text)
    text = re.sub(r'\bgrey\b', 'gray', text)
    text = re.sub(r'\ba (?:couple|pair) of\b', 'two', text)
    text = re.sub(r'\ba dozen\b', 'twelve', text)
    text = re.sub(r'\b(?:on|to|at|towards?) the (left|right|top|bottom)(?: side)?\b', r'\1', text)
    text = re.sub(r'\b(left|right|top|bottom) most\b', r'\1most', text)
    for pattern, joined in COMPOUND_PATTERNS:
        text = pattern.sub(lambda m, joined=joined: joined + (m.group(1) or ''), text)
    text = re.sub(r'\b(?:black|white) and (?:white|black)\b',
                  lambda m: '__bw__' if m.group(0) in ('black and white', 'white and black') else m.group(0), text)
    text = re.sub(r'\s+', ' ', text).strip(' ,')
    for _ in range(3):
        for filler in sorted(LEADING_FILLER, key=len, reverse=True):
            text = re.sub(r'^' + re.escape(filler) + r'\b\s*', '', text)
    text = SUFFIX_PATTERN.sub('', text).strip()
    text = re.sub(r'\s+(?:please|thanks|thank you)$', '', text).strip(' ,')
    return text


def _number(token, next_token=None):
    if token.isdigit():
        return int(token)
    if token in NUMBERS:
        return NUMBERS[token]
    if token in SOUND_ALIKE_NUMBERS and next_token and next_token not in ('the',):
        return SOUND_ALIKE_NUMBERS[token]
    return None


def _parse_fragment(fragment, raw):
    """Parse '<qty> <selection> <colors> <noun> [with both X and Y]'."""
    words = fragment.split()
    quantity, selection, colors, both, noun = None, 'confidence', [], False, []
    with_both = re.search(r'\b(?:with|having|has)\s+(both\s+)?(.+)$', fragment)
    if with_both:
        tail_colors = [normalize_color(w) for w in re.split(r'\s+|,', with_both.group(2)) if normalize_color(w)]
        if tail_colors:
            colors.extend(tail_colors)
            both = bool(with_both.group(1)) or len(tail_colors) > 1 and ' and ' in with_both.group(2)
            words = fragment[:with_both.start()].split()
    for index, word in enumerate(words):
        nxt = words[index + 1] if index + 1 < len(words) else None
        if word == '__bw__':
            colors.extend(['black', 'white'])
            both = True
            continue
        value = _number(word, nxt)
        if value is not None and not noun and quantity is None and not colors:
            quantity = value
            continue
        if value is not None and not noun and word in ('a', 'an'):
            continue
        if word in SELECTIONS and (not noun or nxt is None or nxt == 'side'):
            selection = SELECTIONS[word]
            continue
        if word == 'side' and noun and selection != 'confidence':
            continue
        color = normalize_color(word)
        if color and not noun:
            colors.append(color)
            continue
        if word in ('and', 'or', 'both', 'either'):
            if word == 'both' and not noun:
                both = True
            continue
        if word in FILLER_WORDS and not noun:
            continue
        if value is not None and noun:
            raise ValueError(f'Could not understand the count "{word}" in "{raw}". '
                             'Separate requests with "and", e.g. "two cars and one fish".')
        if word in FILLER_WORDS and not (noun and word in NOUN_TAIL_WORDS):
            continue
        noun.append(word)
    if not noun:
        return None, quantity, colors, both, selection
    phrase = singular_phrase(' '.join(noun)).replace('_', ' ')
    if phrase in ('', 'thing', 'object'):
        return None, quantity, colors, both, selection
    deduped = []
    for color in colors:
        if color not in deduped:
            deduped.append(color)
    return phrase, quantity, deduped, both, selection


def _label(colors, mode, noun):
    if not colors:
        return noun
    if len(colors) == 1:
        return f'{colors[0]} {noun}'
    return f'{" and ".join(colors)} {noun}' if mode == 'all' else f'{" or ".join(colors)} {noun}'


def _split_counted(text):
    """Split 'one orange fish one yellow fish two white car' at count words that start a new phrase."""
    tokens = text.split()
    parts, current, has_content = [], [], False
    for token in tokens:
        is_count = token.isdigit() or (token in NUMBERS and token not in ('a', 'an', 'both'))
        if is_count and current and has_content:
            parts.append(' '.join(current))
            current, has_content = [], False
        current.append(token)
        if not (token in SELECTIONS or token in FILLER_WORDS or token in ('and', 'or', 'a', 'an')):
            has_content = True
    if current:
        parts.append(' '.join(current))
    return [re.sub(r'\s+(?:and|or)$', '', part) for part in parts]


def parse_commands(text):
    """Return a list of :class:`Query` objects. Raises ValueError for unusable prompts."""
    if text is None or not str(text).strip():
        raise ValueError('The prompt is empty. Say or type what to annotate, e.g. "two white fish".')
    raw = str(text).strip()
    cleaned = clean_text(raw)
    if NEGATION.search(cleaned):
        raise ValueError('Exclusions ("except", "not", "without") are not supported. '
                         'Ask for what you want included, e.g. "orange fish and yellow fish".')
    cleaned = CONTEXT_WORDS.sub(' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if not cleaned:
        raise ValueError(f'No object found in "{raw}". Try e.g. "white fish" or "two cars".')
    # Split into top-level requests at commas / "and" / "or" that are followed by a new count or noun.
    chunks = [c.strip() for c in re.split(r'\s*[,;]\s*|\s+(?:and also|as well as|plus|along with|together with)\s+',
                                          cleaned) if c.strip()]
    pieces = []
    for chunk in chunks:
        pieces.extend(_split_conjunctions(chunk))
    queries = []
    pending = []   # colour/count groups waiting for a shared noun: "one orange and two yellow fish"
    for piece in pieces:
        for sub in _split_counted(piece):
            noun, quantity, colors, both, selection = _parse_fragment(sub, raw)
            if noun is None:
                if quantity is None and not colors and selection == 'confidence':
                    continue
                pending.append((quantity, colors, both, selection))
                continue
            for p_quantity, p_colors, p_both, p_selection in pending:
                if p_quantity is None and not p_colors:
                    # "the largest, white fish" - a selection word separated from its noun by a comma
                    if p_selection != 'confidence' and selection == 'confidence':
                        selection, quantity = p_selection, quantity or 1
                    continue
                if not p_colors and quantity is None:
                    quantity = p_quantity      # "two, white fish"
                    if p_selection != 'confidence':
                        selection = p_selection
                    continue
                if p_quantity is None and quantity is None:
                    colors = p_colors + [c for c in colors if c not in p_colors]
                    continue
                mode = 'all' if p_both else 'any'
                queries.append(Query(raw, _label(p_colors, mode, noun), noun, p_quantity, p_colors, mode, p_selection))
            pending = []
            if selection != 'confidence' and quantity is None:
                quantity = 1   # "the leftmost fish", "largest car" -> one object
            mode = 'all' if both else 'any'
            queries.append(Query(raw, _label(colors, mode, noun), noun, quantity, colors, mode, selection))
    if pending:
        raise ValueError(f'"{raw}" has a colour or count without an object name. Try "white fish" or "two cars".')
    if not queries:
        raise ValueError(f'No object found in "{raw}". Try e.g. "white fish" or "two cars".')
    return _merge_duplicates(queries)


def _split_conjunctions(chunk):
    """Split at 'and'/'or' only when both sides contain a noun (so "orange and yellow fish" stays together)."""
    words = chunk.split()
    result, current = [], []
    for index, word in enumerate(words):
        if word in ('and', 'or') and current and _has_noun(current) and index + 1 < len(words) \
                and not any(w in ('with', 'having', 'has') for w in current):
            result.append(' '.join(current))
            current = []
            continue
        current.append(word)
    if current:
        result.append(' '.join(current))
    return result


def _has_noun(words):
    for word in words:
        if word.isdigit() or word in NUMBERS or normalize_color(word) or word in SELECTIONS \
                or word in FILLER_WORDS or word in ('and', 'or', '__bw__', 'with', 'having', 'both'):
            continue
        return True
    return False


def _merge_duplicates(queries):
    seen, result = set(), []
    for query in queries:
        key = (query.object_name, tuple(query.colors), query.color_mode, query.quantity, query.selection)
        if key not in seen:
            seen.add(key)
            result.append(query)
    return result


def describe(queries):
    lines = []
    for query in queries:
        colors = (' + ' if query.color_mode == 'all' else ' / ').join(query.colors) or 'any colour'
        lines.append(f'{query.object_name} | colour: {colors} | quantity: {query.quantity or "all"} | '
                     f'selection: {query.selection}')
    return lines
