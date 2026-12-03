"""Text preprocessing shared by dataset analysis, model training and inference.

The module is deliberately free of Streamlit calls so it can be used (and
tested) outside the app. NLTK resources are loaded once per process and reused
for every document.
"""
import html
import re
import threading
import unicodedata
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Bump when the output of ``preprocess_text`` changes: the value is stored with
# every trained model so a model is never served with a different preprocessing
# than the one it was trained with.
PREPROCESSING_VERSION = 2

# Languages whose stop words are removed (NLTK names keyed by ISO code).
LANGUAGES: Dict[str, str] = {
    'en': 'english',
    'it': 'italian',
    'es': 'spanish',
    'pt': 'portuguese',
    'fr': 'french',
}

# Negation words flip the meaning of a sentence ("not good"). NLTK lists them as
# stop words, but removing them hurts tasks such as sentiment analysis, so they
# are always kept.
NEGATIONS: FrozenSet[str] = frozenset({
    'not', 'no', 'nor', 'never', 'cannot',      # English
    'não', 'nao', 'nem', 'nunca', 'jamais',     # Portuguese / French
    'jamás', 'jamas',                           # Spanish
    'pas', 'non', 'mai',                        # French / Italian
})

# Tokens shorter than this are dropped (unless they are negations).
MIN_TOKEN_LENGTH = 3

_NLTK_RESOURCES: Dict[str, str] = {
    'stopwords': 'corpora/stopwords',
    'wordnet': 'corpora/wordnet',
    'punkt': 'tokenizers/punkt',
    'punkt_tab': 'tokenizers/punkt_tab',
}
# Only these are needed: tokenisation is done with a Unicode-aware regular
# expression, so no Punkt model has to be downloaded.
REQUIRED_RESOURCES: Tuple[str, ...] = ('stopwords', 'wordnet')

_URL = re.compile(r'(?:https?://|www\.)\S+')
_HTML_TAG = re.compile(r'</?[a-z][^<>]{0,200}>')
_NEGATIVE_CONTRACTION = re.compile(r"n['’]t\b")
_WORD = re.compile(r'[^\W\d_]+')  # runs of letters in any script

_load_lock = threading.Lock()
_components: Optional[Tuple[WordNetLemmatizer, Dict[str, FrozenSet[str]]]] = None


class NLTKResourceError(RuntimeError):
    """Raised when a required NLTK resource is missing and cannot be downloaded."""


def is_nltk_resource_downloaded(resource: str) -> bool:
    """Check if an NLTK resource is already available locally.

    Some packages (WordNet, for instance) are kept as a zip archive after the
    download, so both the unpacked folder and the archive are accepted.
    """
    path = _NLTK_RESOURCES.get(resource, f'tokenizers/{resource}')
    for candidate in (path, f'{path}.zip'):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources(resources: Iterable[str] = REQUIRED_RESOURCES) -> None:
    """Download the given NLTK resources if they are not available yet.

    Raises:
        NLTKResourceError: if a resource is still missing after the download
            attempt (for example when the machine is offline).
    """
    for resource in resources:
        if is_nltk_resource_downloaded(resource):
            continue
        try:
            nltk.download(resource, quiet=True)
        except Exception as error:  # network or filesystem failure
            raise NLTKResourceError(
                f"Could not download the NLTK resource '{resource}': {error}"
            ) from error
        if not is_nltk_resource_downloaded(resource):
            raise NLTKResourceError(
                f"The NLTK resource '{resource}' is missing and could not be downloaded. "
                f"Check your internet connection or run: python -m nltk.downloader {resource}"
            )


def load_nltk_components() -> Tuple[WordNetLemmatizer, Dict[str, FrozenSet[str]]]:
    """Load the lemmatizer and the per-language stop words (once per process).

    Returns:
        tuple: (WordNetLemmatizer, dict of language codes to stop-word sets)
    """
    global _components
    if _components is not None:
        return _components
    with _load_lock:
        if _components is not None:
            return _components
        ensure_nltk_resources()
        stopwords_dict: Dict[str, FrozenSet[str]] = {}
        for lang_code, lang_name in LANGUAGES.items():
            try:
                stopwords_dict[lang_code] = frozenset(stopwords.words(lang_name))
            except (OSError, ValueError):
                stopwords_dict[lang_code] = frozenset()  # language not shipped with NLTK
        lemmatizer = WordNetLemmatizer()
        # NLTK loads corpora lazily and that first load is not thread-safe; do it
        # here, under the lock, before any Streamlit session can race on it.
        lemmatizer.lemmatize('words')
        _components = (lemmatizer, stopwords_dict)
    return _components


def combine_stopwords(stopwords_dict: Dict[str, Iterable[str]]) -> FrozenSet[str]:
    """Merge the per-language stop words into one set."""
    combined = set()
    for words in stopwords_dict.values():
        combined.update(words)
    return frozenset(combined)


@lru_cache(maxsize=1)
def _default_stop_words() -> FrozenSet[str]:
    return combine_stopwords(load_nltk_components()[1])


@lru_cache(maxsize=200_000)
def _default_lemma(word: str) -> str:
    return load_nltk_components()[0].lemmatize(word)


def preprocess_text(text, lemmatizer=None, stopwords_dict=None) -> str:
    """Normalise a document into a space-separated string of content words.

    Steps: HTML-entity decoding, Unicode normalisation and lower-casing,
    removal of URLs and HTML tags, expansion of negative contractions ("didn't" -> "did not"),
    tokenisation into words of any script (accented letters are preserved),
    removal of short tokens and of stop words for all supported languages
    (negations are kept), and lemmatisation.

    Args:
        text (str): Input text to preprocess
        lemmatizer: Optional object with a ``lemmatize(word)`` method. Defaults
            to a cached NLTK WordNet lemmatizer.
        stopwords_dict: Optional dictionary of language codes to stop-word
            collections. Defaults to the cached NLTK stop words.

    Returns:
        str: Preprocessed text ("" for empty or non-string input)
    """
    if not text or not isinstance(text, str):
        return ""

    if stopwords_dict is None:
        stop_words = _default_stop_words()
    else:
        stop_words = combine_stopwords(stopwords_dict)
    lemmatize = _default_lemma if lemmatizer is None else lemmatizer.lemmatize

    text = unicodedata.normalize('NFKC', html.unescape(text)).lower()
    text = _URL.sub(' ', text)
    text = _HTML_TAG.sub(' ', text)
    text = _NEGATIVE_CONTRACTION.sub(' not', text)

    processed_words: List[str] = []
    for word in _WORD.findall(text):
        if word in NEGATIONS:
            processed_words.append(word)
        elif len(word) >= MIN_TOKEN_LENGTH and word not in stop_words:
            processed_words.append(lemmatize(word))

    return ' '.join(processed_words)


def preprocess_texts(texts: Iterable) -> List[str]:
    """Preprocess a collection of documents with the default components."""
    load_nltk_components()
    return [preprocess_text(text) for text in texts]
