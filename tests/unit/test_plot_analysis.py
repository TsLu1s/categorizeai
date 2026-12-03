"""Charts: every label keeps one colour, nothing is silently dropped, no figure leaks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from scheme import plot_analysis as pa
from scheme import theme


@pytest.fixture
def labelled():
    return pd.DataFrame({
        "text": ["goal match referee", "goal league", "album guitar", "bank market shares", "bank bond"],
        "label": ["sports", "sports", "music", "finance", "finance"],
    })


# ----------------------------------------------------------------------------- theme
def test_series_palette_is_distinct_and_cycles_with_a_pattern():
    assert len(set(theme.SERIES_COLORS)) == len(theme.SERIES_COLORS) == 8
    assert theme.series_color(0) == theme.SERIES_COLORS[0] and theme.series_color(8) == theme.SERIES_COLORS[0]
    assert theme.series_pattern(0) == "" and theme.series_pattern(7) == ""
    assert theme.series_pattern(8) != "" and theme.series_pattern(8) != theme.series_pattern(16)


def test_label_color_map_is_stable_for_a_given_order():
    first = theme.label_color_map(["a", "b", "c"])
    assert first == theme.label_color_map(["a", "b", "c"])
    assert first == {"a": theme.SERIES_COLORS[0], "b": theme.SERIES_COLORS[1], "c": theme.SERIES_COLORS[2]}
    assert theme.label_color_map([1, 2]) == {"1": theme.SERIES_COLORS[0], "2": theme.SERIES_COLORS[1]}


def test_hex_to_rgba():
    assert theme.hex_to_rgba("#374B5D", 0.1) == "rgba(55, 75, 93, 0.1)"


# ----------------------------------------------------------------------------- dataset analysis
def test_each_label_has_the_same_colour_in_every_dataset_chart(labelled):
    """Regression: the donut coloured labels by frequency rank and the histogram by name,
    so one label had different colours in adjacent charts."""
    analyzer = pa.DataAnalyzer()
    colors = theme.label_color_map(sorted(labelled["label"].unique()))

    donut = analyzer.plot_label_distribution(labelled, "label", colors).data[0]
    assert dict(zip(donut.labels, donut.marker.colors, strict=True)) == colors

    histogram = analyzer.plot_text_length_distribution(labelled, "text", "label", colors)
    assert {trace.name: trace.marker.color for trace in histogram.data} == colors
    assert sorted(histogram.data[0].x) == sorted(labelled.loc[labelled.label == "finance", "text"].str.len())

    for label in colors:
        bars = analyzer.plot_common_words(labelled, label, "text", "label", colors)
        assert bars.data[0].marker.color == colors[label]


def test_a_few_very_long_documents_do_not_flatten_the_length_histogram():
    """Found by looking at the rendered page: one 60k-character post squeezed every bar into the first bin."""
    lengths = [100 + 5 * i for i in range(195)] + [20_000, 30_000, 40_000, 50_000, 60_000]
    df = pd.DataFrame({"text": ["x" * n for n in lengths], "label": ["a", "b"] * 100})
    figure = pa.DataAnalyzer().plot_text_length_distribution(df, "text", "label")

    longest_shown = max(max(trace.x) for trace in figure.data)
    assert longest_shown < 2_000 and "longest 5%" in figure.layout.xaxis.title.text
    assert sum(len(trace.x) for trace in figure.data) == 200            # no document is dropped
    assert len({(trace.xbins.start, trace.xbins.size) for trace in figure.data}) == 1  # labels share their bins


def test_common_words_are_counted_per_label(labelled):
    figure = pa.DataAnalyzer().plot_common_words(labelled, "sports", "text", "label", n=2)
    assert list(figure.data[0].x) == ["goal", "match"] and list(figure.data[0].y) == [2, 1]


def test_common_words_can_leave_out_words_that_say_nothing_about_the_label():
    df = pd.DataFrame({"text": ["not good not bad", "not great goal"], "label": ["sports", "sports"]})
    analyzer = pa.DataAnalyzer()
    assert list(analyzer.plot_common_words(df, "sports", "text", "label", n=1).data[0].x) == ["not"]
    without = analyzer.plot_common_words(df, "sports", "text", "label", exclude={"not"})
    assert "not" not in without.data[0].x and set(without.data[0].x) == {"good", "bad", "great", "goal"}
    assert analyzer.plot_common_words(df, "sports", "text", "label", exclude={"not", "good", "bad", "great", "goal"}) is None


def test_charts_for_a_label_without_words_are_skipped(labelled):
    analyzer = pa.DataAnalyzer()
    empty = pd.DataFrame({"text": ["", "  "], "label": ["quiet", "quiet"]})
    assert analyzer.plot_common_words(empty, "quiet", "text", "label") is None
    assert analyzer.generate_wordcloud(empty, "quiet", "text", "label") is None
    assert analyzer.plot_common_words(labelled, "absent", "text", "label") is None
    assert analyzer.generate_wordcloud(labelled, "absent", "text", "label") is None


def test_wordcloud_does_not_leak_pyplot_figures(labelled):
    """Regression: every word cloud left an open pyplot figure behind (unbounded memory growth)."""
    plt.close("all")
    analyzer = pa.DataAnalyzer()
    figures = [analyzer.generate_wordcloud(labelled, label, "text", "label") for label in ("sports", "music", "finance")]
    assert all(isinstance(figure, Figure) for figure in figures)
    assert plt.get_fignums() == []


def test_label_with_nothing_but_negations_has_no_word_cloud():
    """Negations are kept by the preprocessing but are stop words for the word cloud itself."""
    df = pd.DataFrame({"text": ["not no", "no not not"], "label": ["denial", "denial"]})
    analyzer = pa.DataAnalyzer()
    assert analyzer.generate_wordcloud(df, "denial", "text", "label") is None
    assert analyzer.wordcloud_png(df, "denial", "text", "label") is None


def test_wordcloud_png_is_an_image_or_nothing(labelled):
    analyzer = pa.DataAnalyzer()
    png = analyzer.wordcloud_png(labelled, "sports", "text", "label")
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 1000
    assert analyzer.wordcloud_png(labelled, "absent", "text", "label") is None
    assert plt.get_fignums() == []


def test_numeric_labels_are_supported():
    df = pd.DataFrame({"text": ["aaa bbb", "ccc ddd", "eee fff"], "label": [0, 1, 1]})
    analyzer = pa.DataAnalyzer()
    assert [trace.name for trace in analyzer.plot_text_length_distribution(df, "text", "label").data] == ["0", "1"]
    assert list(analyzer.plot_label_distribution(df, "label").data[0].labels) == ["1", "0"]
    assert analyzer.plot_common_words(df, 1, "text", "label") is not None


# ----------------------------------------------------------------------------- model evaluation
METRICS = {"accuracy": 0.9, "precision_weighted": 0.91, "recall_weighted": 0.9, "f1_weighted": 0.89,
           "f1_macro": 0.85, "majority_baseline_accuracy": 0.6}


def test_classification_report_shows_the_measured_metrics():
    figure = pa.ModelVisualization().plot_classification_report(METRICS, 400)
    bars = figure.data[0]
    assert list(bars.x) == ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1"]
    assert list(bars.y) == [0.9, 0.91, 0.9, 0.89, 0.85]
    note = figure.layout.annotations[0].text
    assert "400" in note and "0.600" in note


def test_confusion_matrix_axes_and_values():
    matrix = np.array([[5, 1], [2, 7]])
    heatmap = pa.ModelVisualization().plot_confusion_matrix(matrix, ["ham", "spam"]).data[0]
    assert list(heatmap.x) == ["ham", "spam"] and list(heatmap.y) == ["ham", "spam"]
    assert np.array_equal(heatmap.z, matrix)


def test_roc_and_precision_recall_curves():
    y_true = np.array(["ham", "ham", "spam", "spam"], dtype=object)
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    viz = pa.ModelVisualization()
    roc = viz.plot_roc_curve(y_true, scores, "spam")
    assert roc.data[0].name == "ROC (AUC = 0.750)" and roc.data[1].name == "Random"
    assert "Positive class: spam" in roc.layout.title.text
    pr_curve = viz.plot_precision_recall_curve(y_true, scores, "spam")
    assert pr_curve.data[0].name.startswith("PR (AP = 0.83")


def test_feature_importance_puts_the_most_important_feature_on_top():
    features = pd.DataFrame({"feature": ["goal", "bank", "album"], "importance": [3.0, 9.0, 1.0]})
    bars = pa.ModelVisualization().plot_feature_importance(features).data[0]
    assert list(bars.y) == ["album", "goal", "bank"]  # plotly draws the last bar at the top
    assert pa.ModelVisualization().plot_feature_importance(pd.DataFrame(columns=["feature", "importance"])) is None


# ----------------------------------------------------------------------------- predictions
def test_gauge_shows_confidence_in_percent():
    assert pa.plot_confidence_gauge(0.876).data[0].value == pytest.approx(87.6)


def test_probability_distribution_has_one_bar_per_class():
    bars = pa.plot_probability_distribution(["a", "b", "c"], [0.2, 0.5, 0.3]).data[0]
    assert list(bars.x) == ["a", "b", "c"] and list(bars.y) == [0.2, 0.5, 0.3]
    assert list(bars.marker.color) == theme.SERIES_COLORS[:3]


def batch_results(n_labels, n_files=3):
    data = {"filename": [f"file{i}.txt" for i in range(n_files)], "prediction": ["l0"] * n_files}
    for index in range(n_labels):
        data[f"l{index}_probability"] = [1.0 / n_labels] * n_files
    return pd.DataFrame(data)


def test_probability_columns_keep_their_order():
    assert pa.probability_columns(batch_results(3)) == ["l0_probability", "l1_probability", "l2_probability"]


def test_predictions_chart_has_one_series_per_label_in_palette_order():
    figure = pa.plot_predictions_by_file(batch_results(3))
    assert [trace.name for trace in figure.data] == ["l0", "l1", "l2"]
    assert [trace.marker.color for trace in figure.data] == theme.SERIES_COLORS[:3]
    assert list(figure.data[0].x) == ["file0.txt", "file1.txt", "file2.txt"]


def test_no_label_is_dropped_when_there_are_more_labels_than_colours():
    """Regression: the original zipped labels with ten colours, silently hiding any further label."""
    figure = pa.plot_predictions_by_file(batch_results(12))
    assert len(figure.data) == 12
    styles = {(trace.marker.color, trace.marker.pattern.shape) for trace in figure.data}
    assert len(styles) == 12  # colour plus hatch pattern identify every series


def test_chart_cost_does_not_grow_with_the_number_of_files():
    """Regression: one vertical separator shape was added per file (slow for large batches)."""
    figure = pa.plot_predictions_by_file(batch_results(2, n_files=400))
    assert len(figure.layout.shapes) == 1
