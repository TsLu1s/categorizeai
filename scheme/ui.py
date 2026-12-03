"""Streamlit building blocks shared by several pages."""
import html
from typing import List, Optional, Sequence

import pandas as pd
import streamlit as st

from scheme.experiments import (ExperimentRef, ModelArtifactError, ModelBundle,
                                load_model_bundle, model_fingerprint)
from scheme.ollama_client import DOWNLOAD_URL, OllamaClient
from scheme.plot_analysis import plot_predictions_by_file, probability_columns
from scheme.text_io import LoadReport, clean_labels


def select_experiment(refs: Sequence[ExperimentRef], key: str) -> ExperimentRef:
    """Selectbox listing experiments as "Experiment Name - dataset"."""
    index = st.selectbox(
        "Select Experiment",
        range(len(refs)),
        format_func=lambda i: refs[i].display_name,
        key=key
    )
    return refs[index]


def label_inputs(num_labels: int, key_prefix: str) -> List[str]:
    """Render one text input per label and return the trimmed values.

    The widget keys are namespaced per page: the pages share one Streamlit
    session, so identical keys would leak values from one page to another.
    """
    labels = []
    for i in range(num_labels):
        labels.append(st.text_input(
            f"Label {i+1}",
            key=f"{key_prefix}_label_{i}",
            placeholder=f"Enter label {i+1}"
        ))
    return clean_labels(labels)


def show_load_report(report: LoadReport) -> None:
    """Tell the user about files that were skipped while loading."""
    for message in report.messages():
        st.warning(message)


def show_ollama_setup_card(client: OllamaClient) -> None:
    """Card shown in place of the Ollama features while the app cannot connect to Ollama.

    It says what Ollama is and how to get it running instead of reporting a
    connection failure. "Check again" needs no handler: clicking any button
    reruns the page, which retries the connection. The card is styled in
    ``styles.css`` through the container key.
    """
    address = html.escape(client.base_url.split("://", 1)[-1])
    with st.container(key="ollama_setup_card"):
        st.markdown(
            """
            <div class="ollama-setup-title">Ollama connection required</div>
            <div class="ollama-setup-text">
                LLM features run on Ollama, a free app that runs language models on your own computer.
                CategorizeAI could not connect to it.
            </div>
            <div class="ollama-setup-steps">
                <div class="workflow-step"><div class="step-number">1</div><div>Install Ollama, if you have not yet</div></div>
                <div class="workflow-step"><div class="step-number">2</div><div>Open the Ollama app</div></div>
                <div class="workflow-step"><div class="step-number">3</div><div>Select <strong>Check again</strong></div></div>
            </div>
            """,
            unsafe_allow_html=True
        )
        with st.container(horizontal=True):
            st.link_button("Download Ollama", DOWNLOAD_URL)
            checked_again = st.button("Check again", key="ollama_check_again")
        # The card is only drawn while the connection fails, so a click that
        # leads back here means the retry did not succeed either.
        status = "Still no connection to Ollama at" if checked_again else "Looking for Ollama at"
        st.markdown(
            f"""
            <div class="ollama-setup-footnote">
                {status} <code>{address}</code>.
                Using the online demo? LLM features need CategorizeAI installed on your own computer.
            </div>
            """,
            unsafe_allow_html=True
        )


def render_batch_results(results_df: pd.DataFrame, file_name: str, download_label: str = "Download Predictions",
                         key: Optional[str] = None) -> None:
    """Chart, summary tables and CSV export for a batch of predictions."""
    st.plotly_chart(plot_predictions_by_file(results_df), width="stretch", key=f"{key}_chart" if key else None)

    # Summary statistics
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('#### Prediction Distribution')
        distribution = results_df['prediction'].value_counts().reset_index()
        distribution.columns = ['Prediction', 'Count']
        st.dataframe(distribution, hide_index=True)

    with col2:
        st.markdown('#### Average Probabilities')
        prob_cols = probability_columns(results_df)
        avg_probs = results_df[prob_cols].mean().reset_index()
        avg_probs.columns = ['Label', 'Average Probability']
        avg_probs['Label'] = avg_probs['Label'].str[:-len('_probability')]
        st.dataframe(avg_probs, hide_index=True)

    st.markdown("### Export Results")
    st.download_button(
        label=download_label,
        data=results_df.to_csv(index=False),
        file_name=file_name,
        mime="text/csv",
        key=f"{key}_download" if key else None,
        on_click="ignore"  # downloading must not rerun the page and discard the results
    )


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_model_bundle(directory: str, experiment: str, dataset: str, fingerprint: tuple) -> ModelBundle:
    return load_model_bundle(ExperimentRef(experiment, dataset))


def get_model_bundle(ref: ExperimentRef) -> Optional[ModelBundle]:
    """Load a trained model once and reuse it until it is retrained.

    The cache key includes the modification times of the model files, so a
    retrained model is picked up immediately. Problems are shown to the user
    and ``None`` is returned.
    """
    try:
        bundle = _cached_model_bundle(str(ref.directory), ref.experiment, ref.dataset, model_fingerprint(ref))
    except ModelArtifactError as error:
        st.error(str(error))
        return None
    if bundle.legacy:
        st.warning(
            "This model was trained with an earlier version of CategorizeAI that used a different text "
            "preprocessing. Retrain it in the Model Training section for reliable predictions."
        )
    else:
        show_model_summary(bundle)
    return bundle


def show_model_summary(bundle: ModelBundle) -> None:
    """One-line description of a trained model: algorithm, date, test-set performance."""
    metadata = bundle.metadata
    parts = [str((metadata.get('model') or {}).get('name', 'Model'))]
    created_at = str(metadata.get('created_at', ''))[:10]
    if created_at:
        parts.append(f"trained {created_at}")
    metrics = metadata.get('metrics') or {}
    if 'accuracy' in metrics:
        parts.append(f"test accuracy {metrics['accuracy']:.1%}")
    if 'f1_macro' in metrics:
        parts.append(f"macro F1 {metrics['f1_macro']:.3f}")
    parts.append(f"{len(bundle.labels)} labels")
    st.caption(" · ".join(parts))
