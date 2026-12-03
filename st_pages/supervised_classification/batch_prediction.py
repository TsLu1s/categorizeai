import streamlit as st
from typing import List

import scheme.experiments as experiments
import scheme.processing as pr
from scheme.inference import predict_texts, predictions_frame
from scheme.text_io import documents_from_uploads
from scheme.ui import get_model_bundle, render_batch_results, select_experiment, show_load_report

# (ExperimentRef, results DataFrame) of the last batch that was classified
RESULTS_KEY = "bp_results"


class BatchPrediction:
    """Batch prediction interface for processing multiple text files simultaneously."""

    def __init__(self, input_col: str = 'text'):
        """Initialize the batch prediction interface."""
        self.input_col = input_col

    def process_batch(self, bundle: experiments.ModelBundle, files: List) -> None:
        """Classify the uploaded files and keep the results in the session."""
        st.session_state.pop(RESULTS_KEY, None)
        documents, report = documents_from_uploads(files, input_col=self.input_col)
        show_load_report(report)
        if documents.empty:
            st.error("None of the uploaded files contains text.")
            return

        try:
            result = predict_texts(bundle, documents[self.input_col].tolist())
        except pr.NLTKResourceError as e:
            st.error(str(e))
            return
        except Exception as e:
            st.error(f"Error processing batch: {str(e)}")
            return

        st.session_state[RESULTS_KEY] = (bundle.ref, predictions_frame(documents, result, self.input_col))

    def run(self):
        """Run the batch prediction interface."""
        st.markdown('<h1 class="main-header">Supervised Classification - Batch Prediction</h1>',
                   unsafe_allow_html=True)
        st.markdown("---")

        # Get available experiments
        refs = experiments.list_models()
        if not refs:
            st.error("No trained models found. Please first create an experiment and train a model using the Model Training section.")
            return

        selected = select_experiment(refs, key="bp_experiment")

        bundle = get_model_bundle(selected)
        if bundle is None:
            return

        # File Upload Interface
        st.markdown("### Upload Files for Prediction")
        uploaded_files = st.file_uploader(
            "Upload text files for batch prediction:",
            accept_multiple_files=True,
            type=["txt"],
            help="Select multiple .txt files for batch prediction",
            key="bp_files"
        )

        if uploaded_files:
            col1, col2 = st.columns([1, 9])
            with col1:
                process_button = st.button(
                    "Run Classification",
                    type="primary",
                    width="stretch",
                    key="bp_run"
                )

            if process_button:
                with st.spinner("Processing batch..."):
                    self.process_batch(bundle, uploaded_files)

        # Results stay on screen across reruns, as long as the same model is selected
        stored = st.session_state.get(RESULTS_KEY)
        if stored is not None and stored[0] == selected:
            results_df = stored[1]
            unknown = int((results_df['matched_terms'] == 0).sum())
            if unknown:
                st.warning(
                    f"{unknown} file(s) share no words with the training data (matched_terms = 0); "
                    "their predictions only reflect how frequent each class was."
                )
            render_batch_results(
                results_df,
                file_name=f"{selected.dataset}_batch_predictions.csv",
                key="bp_results_view"
            )

def run():
    """Run the batch prediction interface."""
    batch_predictor = BatchPrediction()
    batch_predictor.run()
