import streamlit as st
from typing import List

import scheme.zero_shot as zs
from scheme.hypothesis_template import FlexibleHypothesis
from scheme.text_io import documents_from_uploads, validate_labels
from scheme.ui import label_inputs, render_batch_results, show_load_report

RESULTS_KEY = "zs_results"


@st.cache_resource(show_spinner=False, max_entries=1)
def get_classifier(model_path: str):
    """Load a zero-shot model once and reuse it across reruns and sessions.

    Only one model is kept in memory: these models weigh from several hundred
    megabytes to a few gigabytes.
    """
    return zs.load_classifier(model_path)


class ZeroShotBatchPrediction:
    def __init__(
        self,
        batch_size: int = 8,
        max_inputs: int = 50,
    ):
        """Initialize the zero-shot batch prediction interface."""
        self.batch_size = batch_size
        self.max_inputs = max_inputs

        # Load available models
        self.available_models = zs.load_model_catalog()

        # Initialize the hypothesis template manager
        self.template_manager = FlexibleHypothesis()

    def classify(self, files: List, model_key: str, labels: List[str], hypothesis: str) -> None:
        """Classify the uploaded files and keep the results in the session."""
        # Results of an earlier run must not stay on screen under a failed one.
        st.session_state.pop(RESULTS_KEY, None)
        documents, report = documents_from_uploads(files, max_files=self.max_inputs)
        show_load_report(report)
        if documents.empty:
            st.error("None of the uploaded files contains text.")
            return

        try:
            with st.spinner(f"Loading model {model_key}..."):
                classifier = get_classifier(self.available_models[model_key]['path'])
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return

        progress_bar = st.progress(0.0, text="Classifying Uploaded Files...")

        def update_progress(done: int, total: int) -> None:
            progress_bar.progress(done / total, text=f"Classifying Uploaded Files... ({done}/{total})")

        try:
            results_df = zs.classify_documents(
                classifier, documents, labels, hypothesis,
                batch_size=self.batch_size, progress_callback=update_progress
            )
        except Exception as e:
            st.error(f"Error during classification: {str(e)}")
            return
        finally:
            progress_bar.empty()

        # Add hypothesis template to metadata in CSV
        results_df['hypothesis_template'] = hypothesis
        st.session_state[RESULTS_KEY] = results_df

    def run(self):
        """Run the zero-shot batch prediction interface."""
        st.markdown('<h1 class="main-header">Zero-Shot Classification - Batch Prediction</h1>',
                unsafe_allow_html=True)

        # Model Selection
        st.markdown('---')
        st.markdown("### Select Pre-trained Model:")
        model_options = list(self.available_models.keys())
        col1, col2 = st.columns([1,3])
        with col1:
            selected_model = st.selectbox(
                "Pre-trained model",
                model_options,
                label_visibility='collapsed',
                key="zs_model"
            )

        # Display model source as clickable link
        st.markdown(f""" <a href="{self.available_models[selected_model]['source']}" target="_blank" class="custom-download-button2">  View Model Source </a>""", unsafe_allow_html=True)

        # File Upload
        st.markdown("### Upload Files for Classification:")
        files = st.file_uploader(
            "Upload text files for batch prediction:",
            accept_multiple_files=True,
            type=["txt"],
            help=f"Select multiple .txt files (max {self.max_inputs}) for batch prediction",
            key="zs_files"
        )
        st.caption("These models read about the first 500 tokens of a text (roughly 350 English words); "
                   "the rest of a longer document is not taken into account.")

        # Custom Labels Input
        st.markdown("### Configure Classification:")

        col_label, _ = st.columns([1,9])
        with col_label:
            # Number of labels selector
            num_labels = st.number_input(
                "Number of labels",
                min_value=2,
                max_value=10,
                value=2,
                help="Select how many labels you want to classify",
                key="zs_num_labels"
            )

        # Dynamic label inputs
        col1, col2 = st.columns([1.5,2])

        with col1:
            st.markdown("##### Label Names")
            labels = label_inputs(num_labels, "zs")

        with col2:
            st.markdown("##### Context")
            _context = st.text_input(
                "Enter context for classification",
                placeholder="e.g., fake news detection, topic classification, sentiment analysis, spam detection",
                key="zs_context"
            )
        x1, _ = st.columns([1.5,2])
        with x1:
            # Get the template selection UI after context is entered
            template_selection = self.template_manager.get_template_ui(
                context=_context, label_example=labels[0], key_prefix="zs"
            )

        # Validate inputs before enabling run button
        label_problems = validate_labels(labels)
        if all(labels):
            for problem in label_problems:
                st.warning(problem)

        hypothesis = None
        try:
            hypothesis = zs.build_hypothesis_template(template_selection, _context)
        except ValueError as e:
            st.error(str(e))

        inputs_valid = (
            bool(files) and  # Files uploaded
            not label_problems and  # Labels valid
            bool(_context and _context.strip()) and  # Context provided
            hypothesis is not None  # Template usable
        )

        # Run Experiment button
        if st.button("Run Classification", disabled=not inputs_valid, key="zs_run"):
            self.classify(files, selected_model, labels, hypothesis)
        elif not inputs_valid:
            st.info("Please upload files and configure labels to run the experiment.")

        # Results stay on screen across reruns until the next classification
        results_df = st.session_state.get(RESULTS_KEY)
        if results_df is not None:
            render_batch_results(
                results_df,
                file_name="zeroshot_classification_predictions.csv",
                key="zs_results_view"
            )

        # Classification Tips Section
        st.markdown("---")
        # Classification Tips
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
            """
            <div style='padding: 1rem; background-color: #935F4C; color: white; border-radius: 0.5rem; height: 180px; display: flex; flex-direction: column;'>
                <h4 style='color: #F1E2AD; margin-top: 0;'>🎯 Context & Hypothesis Template</h4>
                <div>
                    <ul style='padding-left: 1.2rem;'>
                        <li><strong>Task Description:</strong> Clearly define the target labels you're classifying </li>
                        <li><strong>Template Selection:</strong> Choose hypothesis templates that match your specific use case</li>
                        <li><strong>Label Clarity:</strong> Use descriptive, non-overlapping labels that clearly differentiate categories</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True
            )

        with col2:
            st.markdown(
            """
            <div style='padding: 1rem; background-color: #56382D; color: white; border-radius: 0.5rem; height: 180px; display: flex; flex-direction: column;'>
                <h4 style='color: #F1E2AD; margin-top: 0;'>⚙️ Zero-Shot Performance Tips</h4>
                <div>
                    <ul style='padding-left: 1.2rem;'>
                        <li><strong>Domain Match:</strong> Analyse pre-trained models properties and suitability to your classification domain</li>
                        <li><strong>Text Length:</strong> Keep input texts concise and focused for more reliable classifications</li>
                        <li><strong>Label Count:</strong> Use 2-5 labels for optimal zero-shot performance</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True
            )

def run():
    """Run the zero-shot configuration."""
    config = {'batch_size': 8,
              'max_inputs': 1000}

    batch_predictor = ZeroShotBatchPrediction(**config)
    batch_predictor.run()
