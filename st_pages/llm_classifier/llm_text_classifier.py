import streamlit as st
from typing import List

from scheme.llm_classification import ERROR_PREDICTION, classify_documents
from scheme.ollama_client import OllamaClient, OllamaError, OllamaUnavailableError
from scheme.text_io import documents_from_uploads, validate_labels
from scheme.ui import label_inputs, render_batch_results, show_load_report

RESULTS_KEY = "llm_results"


class LLMZeroShotClassifier:
    def __init__(
        self,
        max_inputs: int = 50,
    ):
        """Initialize the LLM zero-shot classification interface."""
        self.max_inputs = max_inputs
        self.client = OllamaClient()
        self.available_models: List[str] = []

    def load_available_models(self) -> None:
        """Fetch the installed models and explain what to do when none can be used."""
        try:
            self.available_models = self.client.list_chat_models()
        except OllamaUnavailableError:
            self.available_models = []
            st.warning(
                f"Ollama is not reachable at {self.client.base_url}. Install and start Ollama to use "
                "LLM classification (it cannot run on the hosted demo)."
            )
            return
        except OllamaError as e:
            self.available_models = []
            st.error(f"Error fetching models from Ollama: {str(e)}")
            return
        if not self.available_models:
            st.info("No language models are installed yet. Download one in the LLM's Management page.")

    def classify(self, files: List, model_name: str, labels: List[str], context: str) -> None:
        """Classify the uploaded files and keep the results in the session."""
        # Results of an earlier run must not stay on screen under a failed one.
        st.session_state.pop(RESULTS_KEY, None)
        documents, report = documents_from_uploads(files, max_files=self.max_inputs)
        show_load_report(report)
        if documents.empty:
            st.error("None of the uploaded files contains text.")
            return

        progress_bar = st.progress(0.0, text="Classifying Uploaded Files...")

        def update_progress(done: int, total: int) -> None:
            progress_bar.progress(done / total, text=f"Classifying Uploaded Files... ({done}/{total})")

        try:
            results_df = classify_documents(
                self.client, model_name, documents, labels, context.strip(),
                progress_callback=update_progress
            )
        finally:
            progress_bar.empty()

        st.session_state[RESULTS_KEY] = results_df

    def show_results(self, results_df) -> None:
        """Display the stored classification results."""
        st.markdown('### Classification Results')

        failed = results_df[results_df['prediction'] == ERROR_PREDICTION]
        if not failed.empty:
            st.error(
                f"{len(failed)} of {len(results_df)} texts could not be classified. "
                f"First error: {failed['error'].iloc[0]}"
            )
        truncated = int(results_df['truncated'].sum())
        if truncated:
            st.warning(f"{truncated} long text(s) were shortened before being sent to the model.")

        render_batch_results(
            results_df,
            file_name='classification_results.csv',
            download_label='Download CSV',
            key="llm_results_view"
        )

        with st.expander("Model reasoning per file"):
            st.dataframe(results_df[['filename', 'prediction', 'reasoning']], hide_index=True, width="stretch")

    def run(self):
        """Run the LLM zero-shot classification interface."""
        st.markdown('<h1 class="main-header"> LLM Text Classification - Batch Prediction</h1>', unsafe_allow_html=True)
        st.markdown('---')

        # Model Selection
        st.markdown('### Select Language Model:')
        self.load_available_models()

        col1, _ = st.columns([2,8])
        with col1:
            selected_model = st.selectbox(
                'Language model',
                self.available_models,
                label_visibility='collapsed',
                key="llm_model"
            )

        # File Upload
        st.markdown('### Upload Files:')
        files = st.file_uploader(
            'Upload text files for classification:',
            accept_multiple_files=True,
            type=['txt'],
            help=f'Select multiple .txt files (max {self.max_inputs})',
            key="llm_files"
        )

        # Labels Configuration
        st.markdown('### Configure Classification:')

        col1, col2 = st.columns(2)

        with col1:
            num_labels = st.number_input(
                'Number of labels',
                min_value=2,
                max_value=5,
                value=2,
                help='Select number of classification labels',
                key="llm_num_labels"
            )

            # Dynamic label inputs
            labels = label_inputs(num_labels, "llm")

        with col2:
            context = st.text_area(
                'Classification Context',
                placeholder='Describe the classification context (e.g., Spam detection for email filtering system)',
                help='Provide context to guide the classification',
                key="llm_context")

        # Validate inputs
        label_problems = validate_labels(labels)
        if all(labels):
            for problem in label_problems:
                st.warning(problem)

        inputs_valid = (
            bool(selected_model) and
            bool(files) and
            not label_problems and
            bool(context and context.strip())
        )

        # Run Classification
        if st.button('Run Classification', disabled=not inputs_valid, key="llm_run"):
            self.classify(files, selected_model, labels, context)
        elif not inputs_valid:
            st.info('Please upload files and configure classification settings to proceed.')

        # Results stay on screen across reruns until the next classification
        results_df = st.session_state.get(RESULTS_KEY)
        if results_df is not None:
            self.show_results(results_df)

        # Hardware Requirements Section
        st.markdown("---")
        # Classification Tips
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
            """
            <div style='padding: 1rem; background-color: #935F4C; color: white; border-radius: 0.5rem; height: 220px; display: flex; flex-direction: column;'>
                <h4 style='color: #F1E2AD; margin-top: 0;'>🎯 Context & Label Selection</h4>
                <div>
                    <ul style='padding-left: 1.2rem;'>
                        <li><strong>Be Specific:</strong> Instead of "sentiment analysis", use "sentiment analysis of customer reviews about product features ... "</li>
                        <li><strong>Choose Distinct Labels:</strong> Use non-overlapping categories for better accuracy</li>
                        <li><strong>Optimal Range:</strong> Use 2-5 labels for best performance</li>
                        <li><strong>Relevance:</strong> Ensure labels directly relate to your data and context</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True
            )

        with col2:
            st.markdown(
            """
            <div style='padding: 1rem; background-color: #56382D; color: white; border-radius: 0.5rem; height: 220px; display: flex; flex-direction: column;'>
                <h4 style='color: #F1E2AD; margin-top: 0;'>⚙️ Model & Performance Optimization</h4>
                <div>
                    <ul style='padding-left: 1.2rem;'>
                        <li><strong>Model Size:</strong> Larger models (13B+) generally provide better predictive performance</li>
                        <li><strong>Clean Inputs:</strong> Remove irrelevant text or noise from your data</li>
                        <li><strong>Consistency:</strong> Use uniform formatting across all input texts</li>
                        <li><strong>Resources:</strong> Large batches with bigger models will take longer to process and require more computing resources</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True
            )

def run():
    classifier = LLMZeroShotClassifier()
    classifier.run()
