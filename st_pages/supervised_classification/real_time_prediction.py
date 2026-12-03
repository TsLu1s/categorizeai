import streamlit as st

import scheme.experiments as experiments
import scheme.processing as pr
from scheme.inference import PredictionResult, predict_texts
from scheme.plot_analysis import plot_confidence_gauge, plot_probability_distribution
from scheme.ui import get_model_bundle, select_experiment


class ModelInference:
    """Real-time prediction interface for a single text."""

    def show_prediction(self, result: PredictionResult) -> None:
        """Display the prediction for the first (only) text of ``result``."""
        prediction = result.predictions[0]
        confidence = float(result.confidences[0])

        st.markdown("### Result Analysis")

        # Show visualizations
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_confidence_gauge(confidence))
        with col2:
            st.plotly_chart(plot_probability_distribution(result.labels, result.probabilities[0]))

        st.info(
            f"Predicted Class: **{prediction}** (Confidence: {confidence:.2%})",
            icon="🎯"
        )
        if int(result.matched_terms[0]) == 0:
            st.warning(
                "None of the words in this text were seen during training, so this prediction only "
                "reflects how frequent each class was in the training data."
            )

    def run(self):
        """Run the inference interface."""
        st.markdown('<h1 class="main-header"> Supervised Classification - Real-Time Prediction</h1>',
                   unsafe_allow_html=True)
        st.markdown("---")

        # Get available experiments
        refs = experiments.list_models()
        if not refs:
            st.error("No trained models found. Please first create an experiment and train a model using the Model Training section.")
            return

        selected = select_experiment(refs, key="rt_experiment")

        # Load selected model
        bundle = get_model_bundle(selected)
        if bundle is None:
            return

        # Input interface
        st.markdown("### Enter Text for Classification")
        input_text = st.text_area(
            "Input text:",
            "",
            height=150,
            help="Enter the text you want to classify",
            key="rt_text"
        )
        col1, col2, col3 = st.columns([1,2,2])
        with col1:
            predict_button = st.button("Predict", type="primary", width="stretch", key="rt_predict")

        if predict_button:
            if not input_text or not input_text.strip():
                st.warning("Please enter text to analyze.")
                return

            try:
                result = predict_texts(bundle, [input_text])
            except pr.NLTKResourceError as e:
                st.error(str(e))
                return
            except Exception as e:
                st.error(f"Error predicting text: {str(e)}")
                return

            self.show_prediction(result)

def run():
    """Run the real-time prediction interface."""
    inference = ModelInference()
    inference.run()
