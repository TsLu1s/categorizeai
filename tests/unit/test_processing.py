"""Text preprocessing: the cleaning rules and the one-time loading of NLTK resources."""
import threading

import nltk
import pytest

import scheme.processing as pr

pytestmark = pytest.mark.usefixtures("nltk_ready")


@pytest.mark.parametrize("value", ["", None, 42, 3.14, ["a", "list"]])
def test_empty_or_non_string_input_gives_empty_string(value):
    assert pr.preprocess_text(value) == ""


def test_lowercases_and_drops_punctuation_digits_and_short_tokens():
    assert pr.preprocess_text("Markets ROSE 12% in 2024 -- an OK day, by any measure!") == "market rose day measure"


def test_removes_english_stop_words_and_lemmatizes_plurals():
    assert pr.preprocess_text("The quick brown foxes were jumping over the lazy dogs") == "quick brown fox jumping lazy dog"


def test_negations_are_kept_and_contractions_expanded():
    result = pr.preprocess_text("This movie was not good, I didn't like it. No way I would never recommend it.")
    assert result == "movie not good not like no way would never recommend"


@pytest.mark.parametrize("text, expected", [
    ("A classificação automática de texto não é difícil, também é útil.", "classificação automática texto não difícil útil"),
    ("La clasificación automática no es difícil; el año pasado fue rápida.", "clasificación automática no difícil año pasado rápida"),
    ("Le modèle a été entraîné sur des données françaises.", "modèle entraîné données françaises"),
])
def test_accented_words_survive_and_their_stop_words_are_removed(text, expected):
    """The original implementation deleted every non-ASCII character ("classifica autom tica")."""
    assert pr.preprocess_text(text) == expected


def test_urls_html_tags_and_entities_are_removed():
    text = "Great phone!<br />See https://example.com/a?b=1 or www.shop.example for <b>details</b> &amp; reviews."
    assert pr.preprocess_text(text) == "great phone see detail review"


def test_comparison_operators_are_not_mistaken_for_html_tags():
    assert "revenue" in pr.preprocess_text("costs < revenue and margins > forecasts")


def test_non_latin_scripts_are_tokenised_as_words():
    assert pr.preprocess_text("Москва столица России") == "москва столица россии"


def test_custom_lemmatizer_and_stopwords_are_honoured():
    class Shouting:
        def lemmatize(self, word):
            return word.upper()

    result = pr.preprocess_text("alpha beta gamma", lemmatizer=Shouting(), stopwords_dict={"xx": {"beta"}})
    assert result == "ALPHA GAMMA"


def test_custom_stopwords_never_remove_negations():
    assert pr.preprocess_text("not bad", stopwords_dict={"en": {"not"}}) == "not bad"


def test_preprocess_texts_keeps_order_and_length():
    texts = ["Dogs bark loudly", "", None, "Cats purr softly"]
    assert pr.preprocess_texts(texts) == ["dog bark loudly", "", "", "cat purr softly"]


def test_components_are_loaded_once_and_reused():
    first = pr.load_nltk_components()
    assert pr.load_nltk_components() is first
    lemmatizer, stopwords_dict = first
    assert set(stopwords_dict) == set(pr.LANGUAGES)
    assert "the" in stopwords_dict["en"] and "também" in stopwords_dict["pt"]
    assert lemmatizer.lemmatize("cars") == "car"


def test_no_download_is_attempted_once_resources_exist(monkeypatch):
    """Regression: the original code called ``nltk.download('wordnet')`` for every single document."""
    def forbidden(*args, **kwargs):
        raise AssertionError("nltk.download must not be called when the resources are present")

    monkeypatch.setattr(nltk, "download", forbidden)
    pr.ensure_nltk_resources()
    for _ in range(25):
        assert pr.preprocess_text("Some text about economic growth") == "text economic growth"


def test_zipped_resources_count_as_downloaded():
    """Regression: WordNet stays zipped after download and was never recognised as present."""
    for resource in pr.REQUIRED_RESOURCES:
        assert pr.is_nltk_resource_downloaded(resource)
    assert not pr.is_nltk_resource_downloaded("definitely_not_a_resource")


def test_punkt_tokenizer_models_are_not_required():
    """Regression: NLTK >= 3.9 needs 'punkt_tab', which the original code never downloaded."""
    assert "punkt" not in pr.REQUIRED_RESOURCES and "punkt_tab" not in pr.REQUIRED_RESOURCES


def test_missing_resource_that_cannot_be_downloaded_raises_a_clear_error(monkeypatch):
    monkeypatch.setattr(pr, "is_nltk_resource_downloaded", lambda resource: False)
    monkeypatch.setattr(nltk, "download", lambda *args, **kwargs: False)
    with pytest.raises(pr.NLTKResourceError, match="stopwords"):
        pr.ensure_nltk_resources()


def test_download_failure_is_reported_as_resource_error(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("network unreachable")

    monkeypatch.setattr(pr, "is_nltk_resource_downloaded", lambda resource: False)
    monkeypatch.setattr(nltk, "download", offline)
    with pytest.raises(pr.NLTKResourceError, match="network unreachable"):
        pr.ensure_nltk_resources(["wordnet"])


def test_preprocessing_is_safe_from_several_threads():
    errors, results = [], []

    def work():
        try:
            results.append(pr.preprocess_text("The striker scored two goals in the final match"))
        except Exception as error:  # pragma: no cover - only reached on failure
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert set(results) == {"striker scored two goal final match"}


def test_a_language_missing_from_the_stop_word_corpus_is_skipped(monkeypatch):
    """An older NLTK data package may lack a language; the others must still load."""
    words = pr.stopwords.words

    def without_italian(language):
        if language == "italian":
            raise OSError("No such file or directory: 'corpora/stopwords/italian'")
        return words(language)

    monkeypatch.setattr(pr, "_components", None)
    monkeypatch.setattr(pr.stopwords, "words", without_italian)
    _, stopwords_dict = pr.load_nltk_components()
    assert stopwords_dict["it"] == frozenset() and "the" in stopwords_dict["en"]
