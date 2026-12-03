import pandas as pd
import streamlit as st
from typing import Dict, List, Optional, Tuple

import scheme.experiments as experiments
import scheme.processing as pr
from scheme.plot_analysis import DataAnalyzer
from scheme.text_io import (case_variant_labels, labelled_frame_from_table, labelled_frame_from_uploads,
                            read_table, validate_labels)
from scheme.theme import label_color_map
from scheme.ui import label_inputs, select_experiment, show_load_report

UPLOAD_FILES = "📤 Upload New Files"
UPLOAD_TABLE = "📑 Upload CSV Dataset"
SAVED_EXPERIMENTS = "💾 Saved Experiments"

# Dataset whose analysis is currently displayed: (mode, experiment, dataset)
SHOWN_KEY = "da_shown"
# Word clouds and word-frequency charts are drawn for at most this many labels.
MAX_LABELS_WORD_ANALYSIS = 10
# Column names that usually hold the text / the label in public datasets.
TEXT_COLUMN_HINTS = ('text', 'review', 'message', 'content', 'sentence', 'document', 'body', 'title')
LABEL_COLUMN_HINTS = ('label', 'category', 'class', 'sentiment', 'target', 'topic', 'type')


# Identifies one version of a saved dataset: (file path, modification time, preprocessing version).
DatasetVersion = Tuple[str, int, int]


def dataset_version(ref: experiments.ExperimentRef) -> DatasetVersion:
    """Cache key that changes whenever the dataset file or the preprocessing changes."""
    return (str(ref.dataset_path), ref.dataset_path.stat().st_mtime_ns, pr.PREPROCESSING_VERSION)


# Streamlit reruns the page on every interaction. Without these caches each
# rerun would preprocess the whole dataset and lay out every word cloud again
# (several seconds for a few thousand documents). Arguments starting with an
# underscore are not part of the cache key: the dataset version identifies them.
@st.cache_data(show_spinner=False, max_entries=4)
def _cached_processed_texts(version: DatasetVersion, input_col: str, _texts: List[str]) -> List[str]:
    return pr.preprocess_texts(_texts)


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_wordcloud_png(version: DatasetVersion, label: str, input_col: str, target_col: str,
                          _analyzer: DataAnalyzer, _processed_df: pd.DataFrame) -> Optional[bytes]:
    return _analyzer.wordcloud_png(_processed_df, label, input_col, target_col)


class TextAnalysis:
    """
    Text analysis class that supports dynamic label configuration through Streamlit.
    """
    def __init__(self, input_col: str = 'text', target_col: str = 'label'):
        self.analyzer = DataAnalyzer()
        self.input_col = input_col
        self.target_col = target_col

    def _process_data(self, df: pd.DataFrame, version: DatasetVersion) -> pd.DataFrame:
        """Return a copy of the dataset with preprocessed text."""
        processed = df.copy()
        processed[self.input_col] = _cached_processed_texts(version, self.input_col, df[self.input_col].tolist())
        return processed

    def analyze_dataset(self, df: pd.DataFrame, version: DatasetVersion,
                        labels: Optional[List[str]] = None) -> None:
        """Perform and display comprehensive dataset analysis.

        ``version`` identifies the saved dataset ``df`` was read from: the
        preprocessed texts and the word clouds are kept per version and reused
        across reruns instead of being computed again.
        """
        try:
            present = set(df[self.target_col].astype(str))
            ordered = [label for label in (labels or []) if label in present]
            ordered += sorted(present - set(ordered))
            # Colours follow the sorted label names so a label looks the same on every page.
            color_scheme = label_color_map(sorted(present))

            st.markdown('---')

            # Dataset overview
            st.markdown("### Dataset Overview")
            st.dataframe(df.head(15), hide_index=True, width="stretch")
            st.caption(f"{len(df):,} documents · {len(present)} labels")

            # Distribution analysis
            st.markdown("### Label Distribution")
            dist_fig = self.analyzer.plot_label_distribution(df, self.target_col, color_scheme)
            st.plotly_chart(dist_fig, width="stretch")

            # Text length analysis
            st.markdown("### Text Length Analysis")
            length_fig = self.analyzer.plot_text_length_distribution(
                df, self.input_col, self.target_col, color_scheme
            )
            st.plotly_chart(length_fig, width="stretch")

            # Word frequency analysis
            st.markdown("### Word Frequency Analysis")
            processed_df = self._process_data(df, version)
            if len(ordered) > MAX_LABELS_WORD_ANALYSIS:
                st.info(f"Showing the first {MAX_LABELS_WORD_ANALYSIS} of {len(ordered)} labels.")

            for label in ordered[:MAX_LABELS_WORD_ANALYSIS]:
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"#### Word Cloud - {label}")
                    wordcloud_png = _cached_wordcloud_png(
                        version, label, self.input_col, self.target_col, self.analyzer, processed_df
                    )
                    if wordcloud_png:
                        st.image(wordcloud_png, width="stretch")
                    else:
                        st.info("No words left for this label after preprocessing.")

                with col2:
                    st.markdown(f"#### Common Words - {label}")
                    words_fig = self.analyzer.plot_common_words(
                        processed_df, label, self.input_col,
                        self.target_col, color_scheme,
                        20, exclude=pr.NEGATIONS
                    )
                    if words_fig:
                        st.plotly_chart(words_fig, width="stretch", key=f"da_common_words_{label}")

                st.markdown("---")

        except pr.NLTKResourceError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Error in dataset analysis: {str(e)}")

    def _save_and_show(self, df: pd.DataFrame, config: Dict, mode: str) -> None:
        """Save the dataset as an experiment and mark it as the one to analyse."""
        try:
            ref = experiments.save_dataset(df, config['experiment_name'], config['context'])
        except (OSError, ValueError) as e:
            st.error(f"Error saving dataset: {str(e)}")
            return
        st.session_state[SHOWN_KEY] = (mode, ref.experiment, ref.dataset)

    def _show_selected_analysis(self, mode: str, labels: Optional[List[str]] = None) -> None:
        """Display the analysis of the dataset that was saved or loaded in this mode."""
        shown = st.session_state.get(SHOWN_KEY)
        if not shown or shown[0] != mode:
            return
        ref = experiments.ExperimentRef(shown[1], shown[2])
        try:
            df = experiments.load_dataset(ref, self.input_col, self.target_col)
            version = dataset_version(ref)
        except (OSError, ValueError) as e:
            st.error(f"Error loading dataset: {str(e)}")
            return
        if df.empty:
            st.error("The selected dataset contains no labelled documents.")
            return
        if mode != SAVED_EXPERIMENTS:
            st.success(f"Experiment saved as: {ref.display_name}")
        else:
            st.caption(f"Showing: {ref.display_name}")
        with st.spinner('Processing and analyzing experiment...'):
            self.analyze_dataset(df, version, labels)

    def _handle_file_upload(self, config: Dict) -> None:
        """Handle upload of text files, one group of files per label."""
        st.header("Upload your Files:")

        files_by_label = {}
        for i, label in enumerate(config['labels']):
            files_by_label[label] = st.file_uploader(
                f"Upload {label} Files",
                accept_multiple_files=True,
                type="txt",
                help=f"Select one or more text files containing {label.lower()} content",
                key=f"da_files_{i}"
            )

        if sum(1 for files in files_by_label.values() if files) < 2:
            st.write("Please upload files for at least two categories to continue.")
            return

        df, report = labelled_frame_from_uploads(files_by_label, self.input_col, self.target_col)
        show_load_report(report)
        if df[self.target_col].nunique() < 2:
            st.error("At least two categories need files that contain text.")
            return

        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        if st.button("Save and Analyze Experiment", key="da_save_files"):
            self._save_and_show(df, config, UPLOAD_FILES)

    def _handle_table_upload(self, config: Dict) -> None:
        """Handle upload of one delimited file holding a text column and a label column."""
        st.header("Upload your Dataset:")
        file = st.file_uploader(
            "Upload a CSV or TSV file",
            type=["csv", "tsv"],
            help="One row per document, with one column for the text and one for the label",
            key="da_table_file"
        )
        if file is None:
            st.write("Please upload a CSV or TSV file to continue.")
            return

        try:
            table = read_table(file)
        except ValueError as e:
            st.error(str(e))
            return
        if len(table.columns) < 2:
            st.error("The file needs at least two columns: one with the text and one with the label.")
            return

        columns = list(table.columns)
        col1, col2 = st.columns(2)
        with col1:
            text_column = st.selectbox("Text column", columns, index=_guess_column(columns, TEXT_COLUMN_HINTS, 0),
                                       key="da_table_text_column")
        with col2:
            label_column = st.selectbox("Label column", columns, index=_guess_column(columns, LABEL_COLUMN_HINTS, 1),
                                        key="da_table_label_column")

        try:
            df = labelled_frame_from_table(table, text_column, label_column, self.input_col, self.target_col)
        except ValueError as e:
            st.warning(str(e))
            return

        counts = df[self.target_col].value_counts()
        dropped = len(table) - len(df)
        st.caption(
            f"{len(df):,} labelled documents · {len(counts)} labels"
            + (f" · {dropped:,} rows without text or label ignored" if dropped else "")
        )
        if len(counts) < 2:
            st.error("The label column needs at least two different values.")
            return
        for warning in _label_column_warnings(counts):
            st.warning(warning)

        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        if st.button("Save and Analyze Experiment", key="da_save_table"):
            self._save_and_show(df, config, UPLOAD_TABLE)

    def _handle_saved_experiments(self) -> None:
        """Handle loading and analysis of saved experiments."""
        refs = experiments.list_datasets()

        if not refs:
            st.error("No experiments found. Please create a new experiment by selecting 'Upload New Files' and configuring your analysis.")
            return

        selected = select_experiment(refs, key="da_saved_experiment")

        if st.button("Load Selected Experiment", key="da_load_saved"):
            st.session_state[SHOWN_KEY] = (SAVED_EXPERIMENTS, selected.experiment, selected.dataset)

        self._show_selected_analysis(SAVED_EXPERIMENTS)

    def _configure_experiment(self, with_labels: bool) -> Optional[Dict]:
        """Configure settings for a new experiment (``None`` until the form is complete)."""
        st.markdown("### Configure Experiment:")

        col1, _ = st.columns(2)
        with col1:
            experiment_name = st.text_input(
                "Enter experiment name",
                placeholder="e.g., news classification v1",
                key="da_experiment_name"
            ).strip()

            context = st.text_input(
                "Enter context for classification",
                placeholder="e.g., fake news detection, topic classification, sentiment analysis",
                key="da_context"
            ).strip()

        labels: List[str] = []
        problems: List[str] = []
        if with_labels:
            col_label, _ = st.columns([1,4])
            with col_label:
                num_labels = st.number_input(
                    "Number of labels",
                    min_value=2,
                    max_value=10,
                    value=2,
                    help="Select how many labels you want to classify",
                    key="da_num_labels"
                )

            col1, _ = st.columns(2)
            with col1:
                st.markdown("##### Label Names")
                labels = label_inputs(num_labels, "da")
            problems = validate_labels(labels)

        name_problems = _name_problems(experiment_name, context)
        for problem in name_problems:
            st.warning(problem)

        if not experiment_name or not context or problems or name_problems:
            st.warning("Please complete all configuration fields with unique labels." if with_labels
                       else "Please complete all configuration fields.")
            return None

        return {
            'experiment_name': experiment_name,
            'context': context,
            'labels': labels,
        }

    def run(self):
        """Run the text analysis application."""
        st.markdown('<h1 class="main-header">Supervised Classification - Experiments Analysis</h1>',
                   unsafe_allow_html=True)
        st.markdown("---")

        # Navigation options first
        st.markdown("### Select Option:")
        option = st.radio(
            label="Select Option",
            options=[UPLOAD_FILES, UPLOAD_TABLE, SAVED_EXPERIMENTS],
            label_visibility="collapsed",
            help="Choose whether to upload new files, upload a CSV dataset or analyze existing experiments",
            key="da_option"
        )

        if option == UPLOAD_FILES:
            config = self._configure_experiment(with_labels=True)
            if config:
                self._handle_file_upload(config)
                self._show_selected_analysis(UPLOAD_FILES, config['labels'])
        elif option == UPLOAD_TABLE:
            config = self._configure_experiment(with_labels=False)
            if config:
                self._handle_table_upload(config)
                self._show_selected_analysis(UPLOAD_TABLE)
        else:
            self._handle_saved_experiments()


def _name_problems(experiment_name: str, context: str) -> List[str]:
    """Both names become file names, so each needs at least one letter or digit."""
    return [
        f"The {name} must contain at least one letter or digit."
        for name, value in (("experiment name", experiment_name), ("context", context))
        if value and not any(c.isalnum() for c in value)
    ]


def _label_column_warnings(counts: pd.Series) -> List[str]:
    """Signs that the chosen label column may not be what the user means (``counts``: documents per label)."""
    warnings = []
    if len(counts) > 50:
        warnings.append(f"The label column has {len(counts)} different values. Is it really the label?")
    variants = case_variant_labels(counts.index)
    if variants:
        warnings.append(
            "Some labels differ only by upper/lower case or spacing and will be trained as separate classes: "
            + "; ".join(" / ".join(f"'{label}'" for label in group) for group in variants[:5])
            + ("; ..." if len(variants) > 5 else "")
            + ". Fix them in the file if they mean the same category."
        )
    return warnings


def _guess_column(columns: List[str], hints, fallback: int) -> int:
    """Index of the first column whose name matches one of the hints."""
    lowered = [str(column).strip().lower() for column in columns]
    for hint in hints:
        if hint in lowered:
            return lowered.index(hint)
    return min(fallback, len(columns) - 1)


def run():
    """Run the dataset exploration interface."""
    analyzer = TextAnalysis()
    analyzer.run()
