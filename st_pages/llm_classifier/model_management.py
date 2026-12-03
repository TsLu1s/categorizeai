import streamlit as st

from scheme.ollama_client import (OllamaClient, OllamaError, OllamaUnavailableError,
                                  PullProgress, is_valid_model_name)
from scheme.ollama_models import (get_model_info,
                                  create_models_dataframe,
                                  display_models_library)

def pull_model(model_name, client=None):
    """Download a model through the Ollama API, showing live progress."""
    client = client or OllamaClient()
    model_name = (model_name or "").strip()
    if not is_valid_model_name(model_name):
        st.error(f"❌ '{model_name}' is not a valid model name. Use a name such as llama3.2 or mistral:7b.")
        return False

    progress_bar = st.progress(0.0, text=f"🤖 Downloading {model_name} ... This may take a bit depending on the model size")
    tracker = PullProgress()
    try:
        for event in client.pull(model_name):
            fraction = tracker.update(event)
            progress_bar.progress(fraction, text=f"🤖 Downloading {model_name}: {tracker.status} ({fraction:.0%})")
    except OllamaUnavailableError:
        st.error(f"❌ Ollama is not reachable at {client.base_url}. Install and start Ollama first.")
        return False
    except OllamaError as e:
        st.error(f"❌ Error pulling {model_name}: {str(e)}")
        return False
    finally:
        progress_bar.empty()

    st.success(f"✅ Successfully installed {model_name}")
    return True

def display_models():
    client = OllamaClient()

    # Main title with styling
    st.markdown('<h1 class="main-header"> LLM Text Classification - Models Management</h1>', unsafe_allow_html=True)
    st.markdown('---')

    # Styled download button for Ollama installation
    st.markdown("#### Install Ollama API")
    st.markdown(""" <a href="https://ollama.com/download" target="_blank" class="custom-download-button2">  Download Ollama </a>""", unsafe_allow_html=True)

    st.markdown("#### Install models from the Ollama Library")

    col1, _ = st.columns([3, 6])
    with col1:
        # A form makes the download an explicit action: without it the model
        # would be pulled again on every rerun while the field holds a value.
        with st.form("llm_pull_form", clear_on_submit=True, border=False):
            new_model = st.text_input("Enter the name of the model you want to download:",
                                    placeholder="e.g., llama3.2, mistral, gemma... (Press Enter to download)",
                                    key="llm_pull_model_name")
            submitted = st.form_submit_button("Download")
        if submitted and new_model and new_model.strip():
            pull_model(new_model, client)
        # Hardware requirements panel
        st.markdown(
        """
        <div style='padding: 0.8rem; background-color: #374B5D; color: white; border-radius: 0.5rem; height: 220px; display: flex; flex-direction: column;'>
            <h4 style='color: #F1E2AD; margin-top: 0;'>💻 Hardware Requirements</h4>
            <div>
                Minimum RAM requirements by model size:
                <ul style='padding-left: 1.2rem;'>
                <li><strong>1B-7B models:</strong> 8GB RAM</li>
                <li><strong>8B-13B models:</strong> 16GB RAM</li>
                <li><strong>14B-33B models:</strong> 32GB RAM</li>
                <li><strong>34B+ models:</strong> 64GB+ RAM</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True
        )

    # Local Models Section
    st.markdown("""
    <div class="section-header">
        <h2>Downloaded Language Models</h2>
        <p>Manage your local model collection</p>
    </div>
    """, unsafe_allow_html=True)

    try:
        available_models = client.list_chat_models()
    except OllamaUnavailableError:
        available_models = None
        st.warning(f"Ollama is not reachable at {client.base_url}. Install and start Ollama to manage models.")
    except OllamaError as e:
        available_models = None
        st.error(f"Error fetching models from Ollama: {str(e)}")

    if available_models:
        for model in available_models:
            with st.expander(f"📦 {model}"):
                model_info = get_model_info(model, client)
                if model_info:
                    st.code(model_info, language="yaml")
    elif available_models is not None:
        st.info("No models currently installed. Enter a model name above to download one.")

    st.markdown('---')

    # Apply styling and display
    models_df = create_models_dataframe()
    display_models_library(models_df)


def run():
    display_models()
