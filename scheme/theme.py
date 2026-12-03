"""Colours shared by every chart of the application.

``COLORS`` are the brand tones used for surfaces, text and single-series
marks. ``SERIES_COLORS`` is the categorical palette that distinguishes labels:
it opens with the brand's navy and terracotta hues and was checked (lightness
band, chroma, >= 3:1 contrast on the ivory and white chart surfaces, and
separation under simulated protanopia/deuteranopia) so that neighbouring series
stay distinguishable. The order is fixed: a label keeps its colour in every
chart of an experiment.
"""
from typing import Dict, Iterable, List

COLORS: Dict[str, str] = {
    'primary': '#374B5D',     # Muted Navy
    'secondary': '#935F4C',   # Tan
    'background': '#FFFAE5',  # Ivory
    'text': '#1B1821',        # Black
    'accent': '#E0D7C7',      # Khaki
    'highlight': '#F1E2AD',   # Yellow
    'icon': '#56382D',        # Dark Brown
}

SERIES_COLORS: List[str] = [
    '#185A95',  # navy blue
    '#9C4621',  # terracotta
    '#06999A',  # teal
    '#91343D',  # brick
    '#B88923',  # ochre
    '#6952A2',  # violet
    '#4F6F28',  # olive
    '#C474A2',  # plum
]

# Beyond eight series the hues repeat, so a hatch pattern keeps them distinct.
SERIES_PATTERNS: List[str] = ['', '/', 'x', '.']

FONT_FAMILY = 'Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif'


def series_color(index: int) -> str:
    """Colour of the series at ``index`` (repeats after the palette is exhausted)."""
    return SERIES_COLORS[index % len(SERIES_COLORS)]


def series_pattern(index: int) -> str:
    """Hatch pattern of the series at ``index`` ("" for the first eight)."""
    return SERIES_PATTERNS[(index // len(SERIES_COLORS)) % len(SERIES_PATTERNS)]


def label_color_map(labels: Iterable) -> Dict[str, str]:
    """Assign each label its colour, in the order given (keys are strings)."""
    return {str(label): series_color(index) for index, label in enumerate(labels)}


def hex_to_rgba(color: str, alpha: float) -> str:
    """``'#RRGGBB'`` -> ``'rgba(r, g, b, alpha)'``."""
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f'rgba({red}, {green}, {blue}, {alpha})'
