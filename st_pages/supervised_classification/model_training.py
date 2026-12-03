import streamlit as st
import pandas as pd
from typing import Optional

import scheme.experiments as experiments
import scheme.processing as pr
import scheme.training as training
from scheme.plot_analysis import ModelVisualization
from scheme.ui import select_experiment

# Session state of this page. Everything that depends on the loaded dataset is
# cleared when another dataset is loaded, so a model can never be trained on
# one experiment's data and saved under another experiment's name.
DATASET_KEY = "mt_dataset"       # ExperimentRef of the loaded dataset
DATAFRAME_KEY = "mt_dataframe"   # its DataFrame
PREPARED_KEY = "mt_prepared"     # training.PreparedData for the loaded dataset
RESULTS_KEY = "mt_results"       # training.TrainingRun of the last trained model


class ModelTraining:
    """Model training interface with flexible experiment handling."""

    def __init__(
        self,
        input_col: str = 'text',
        target_col: str = 'label',
    ):
        """Initialize the model training interface."""
        self.input_col = input_col
        self.target_col = target_col
        self.viz = ModelVisualization()

    def load_experiment_data(self, ref: experiments.ExperimentRef) -> pd.DataFrame:
        """Load experiment data from CSV and reset everything derived from the previous dataset."""
        for key in (DATASET_KEY, DATAFRAME_KEY, PREPARED_KEY, RESULTS_KEY):
            st.session_state.pop(key, None)
        try:
            df = experiments.load_dataset(ref, self.input_col, self.target_col)
        except (OSError, ValueError) as e:
            st.error(f"Error loading dataset: {str(e)}")
            return pd.DataFrame()
        if df.empty:
            st.error("The selected dataset contains no labelled documents.")
            return df
        st.session_state[DATASET_KEY] = ref
        st.session_state[DATAFRAME_KEY] = df
        return df

    def _display_dataset_info(self) -> None:
        """Display dataset information."""
        df = st.session_state[DATAFRAME_KEY]
        ref = st.session_state[DATASET_KEY]
        st.markdown(f"#### Loaded: {ref.display_name}")
        st.dataframe(df[[self.input_col, self.target_col]].head(20), hide_index=True, width="stretch")
        counts = df[self.target_col].value_counts()
        st.caption(f"{len(df):,} documents · " + " · ".join(f"{label}: {count:,}" for label, count in counts.items()))

    def _display_split_info(self, prepared: training.PreparedData) -> None:
        """Display data split information."""
        st.markdown("#### Data Split Information")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Set Size", f"{prepared.n_train:,}")
        with col2:
            st.metric("Test Set Size", f"{prepared.n_test:,}")
        if prepared.duplicates_removed:
            st.caption(f"{prepared.duplicates_removed:,} duplicated document(s) were removed before splitting, "
                       "so the same text cannot appear in both sets.")
        if prepared.empty_after_preprocessing:
            st.caption(f"{prepared.empty_after_preprocessing:,} document(s) have no words left after preprocessing.")

    def preprocess_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Optional[training.PreparedData]:
        """Preprocess text data and split it; problems are reported instead of raised."""
        st.session_state.pop(PREPARED_KEY, None)
        st.session_state.pop(RESULTS_KEY, None)
        try:
            prepared = training.prepare_data(df, test_size, self.input_col, self.target_col)
        except (training.DatasetError, pr.NLTKResourceError) as e:
            st.error(str(e))
            return None
        st.session_state[PREPARED_KEY] = prepared
        return prepared

    def train(self, prepared: training.PreparedData, algorithm: str) -> None:
        """Train, evaluate and save a model for the loaded dataset."""
        st.session_state.pop(RESULTS_KEY, None)
        try:
            run = training.run_training(prepared, algorithm)
        except training.DatasetError as e:
            st.error(str(e))
            return
        except Exception as e:
            st.error(f"Error training model: {str(e)}")
            return

        ref = st.session_state[DATASET_KEY]
        try:
            experiments.save_model_bundle(ref, run.classifier, run.vectorizer, {
                'experiment': ref.experiment,
                'dataset': ref.dataset,
                **run.metadata,
            })
        except Exception as e:
            st.error(f"Error saving model artifacts: {str(e)}")
            return
        st.session_state[RESULTS_KEY] = run

    def _display_results(self, run: training.TrainingRun) -> None:
        """Display model performance results and visualizations."""
        evaluation = run.evaluation
        st.markdown("----")
        st.success(
            f"{training.ALGORITHMS[run.algorithm].name} model trained in "
            f"{run.metadata['model']['training_seconds']:.1f}s and saved. "
            "It is now available in Real-Time Prediction and Batch Prediction."
        )

        # Classification report
        report_fig = self.viz.plot_classification_report(evaluation.metrics, len(evaluation.y_true))
        st.plotly_chart(report_fig, width="stretch")

        st.markdown("#### Metrics per Label")
        per_class = pd.DataFrame(evaluation.per_class).rename(columns={
            'label': 'Label', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1-Score', 'support': 'Test Samples'
        })
        st.dataframe(
            per_class.style.format({'Precision': '{:.3f}', 'Recall': '{:.3f}', 'F1-Score': '{:.3f}'}),
            hide_index=True
        )

        # Confusion matrix and feature importance
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(self.viz.plot_confusion_matrix(evaluation.confusion, evaluation.labels))

        with col2:
            feature_importance_fig = self.viz.plot_feature_importance(run.top_features)
            if feature_importance_fig:
                st.plotly_chart(feature_importance_fig)

        # Binary classification metrics
        if evaluation.is_binary and len(set(evaluation.y_true)) == 2:
            positive_scores = evaluation.y_proba[:, 1]
            col3, col4 = st.columns(2)
            with col3:
                st.plotly_chart(self.viz.plot_roc_curve(evaluation.y_true, positive_scores, evaluation.positive_label))
            with col4:
                st.plotly_chart(self.viz.plot_precision_recall_curve(evaluation.y_true, positive_scores, evaluation.positive_label))

    def run(self):
        """Run the model training interface."""
        st.markdown('<h1 class="main-header">Supervised Classification - Model Training</h1>',
                   unsafe_allow_html=True)
        st.markdown("---")

        # Get available experiments
        refs = experiments.list_datasets()
        if not refs:
            st.error("No experiments found. Please first create and save an experiment using the Experiments Analysis section.")
            return

        selected = select_experiment(refs, key="mt_experiment")

        if st.button("Load Data", key="mt_load"):
            with st.spinner("Loading dataset..."):
                self.load_experiment_data(selected)

        st.markdown("----")

        if DATAFRAME_KEY not in st.session_state:
            st.info("Please load a dataset to proceed.")
            return

        loaded = st.session_state[DATASET_KEY]
        self._display_dataset_info()
        if selected != loaded:
            st.info(f"'{selected.display_name}' is selected but not loaded. Click Load Data to switch to it.")

        col1, _ = st.columns([1, 2])
        with col1:
            test_size = st.slider("Test Set Size", 0.05, 0.35, 0.2, 0.01, key="mt_test_size")

        if st.button("Start Preprocessing", key="mt_preprocess"):
            with st.spinner("Preprocessing Text..."):
                self.preprocess_data(st.session_state[DATAFRAME_KEY], test_size)

        prepared = st.session_state.get(PREPARED_KEY)
        if prepared is None:
            return

        self._display_split_info(prepared)
        if abs(prepared.test_size - test_size) > 1e-9:
            st.info("The test set size was changed. Run the preprocessing again to apply it.")
            return

        col1, _ = st.columns([1, 2])
        with col1:
            algorithm = st.selectbox(
                "Algorithm",
                list(training.ALGORITHMS),
                index=list(training.ALGORITHMS).index(training.DEFAULT_ALGORITHM),
                format_func=lambda key: training.ALGORITHMS[key].name,
                help="\n\n".join(f"**{a.name}**: {a.description}" for a in training.ALGORITHMS.values()),
                key="mt_algorithm"
            )

        if st.button("Train Model", key="mt_train"):
            with st.spinner("Training model..."):
                self.train(prepared, algorithm)

        results = st.session_state.get(RESULTS_KEY)
        if results is not None:
            self._display_results(results)

def run():
    """Run the model training interface."""
    trainer = ModelTraining()
    trainer.run()
