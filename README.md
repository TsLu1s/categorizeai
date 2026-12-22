# CategorizeAI: Multi-Model NLP Text Classification Platform

A versatile NLP text classification application that seamlessly integrates supervised learning, zero-shot classification, and LLM powered classification reasoning within an intuitive interface. Designed for precision and adaptability, it enables sophisticated text categorization across diverse domains and use cases while supporting dynamic experimentation and testing.

## 🌟 Key Features

- **Multi-Model Architecture**: Choose from three distinct classification approaches based on your specific domain, technical needs and data availability.
- **Supervised Classification**: Complete pipeline from experiment creation and analysis to model training and prediction.
- **Zero-Shot Classification**: Classify text into any categories without specific training using state-of-the-art transformer models.
- **LLM-Powered Classification**: Utilize local LLMs through Ollama for context-aware, reasoning-based classification.
- **Experiment Management**: Save, load, and track different classification experiments with customizable settings for reproducible results.
- **Responsive Design**: Modern, responsive UI with animated components and intuitive navigation.

## 📽️ CategorizeAI APP Video

[▶️ Watch the 2-minute demo](https://cdn.jsdelivr.net/gh/TsLu1s/categorizeai@main/docs/CategorizeAI_Demo.mp4)

## Streamlit Demo APP

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://categorizeai.streamlit.app/)

## 👏 Acknowledgments

* [Hugging Face](https://huggingface.co/)
* [Ollama](https://ollama.com/)
* [Streamlit](https://streamlit.io/)
* [scikit-learn](https://scikit-learn.org/)
* [CatBoost](https://catboost.ai/)

## 📋 Prerequisites

- Python 3.10, 3.11 or 3.12
- Poetry (Python package manager)
- For LLM Classification: Ollama API (latest version)
- 8GB+ RAM (16GB+ recommended for LLM classification)

**Important Note:** Demo Version is not able to run Ollama API, run the app locally for full feature usability. The hosted demo also keeps experiments on a temporary disk that every visitor shares, so do not upload confidential documents there; a local installation stores everything on your own machine.

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/TsLu1s/categorizeai.git
cd categorizeai
```

### 2. Install Python 3.10

**macOS (using Homebrew):**
```bash
brew install python@3.10
```

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install python3.10 python3.10-venv
```

**Windows:**

Download and install Python 3.10 from [python.org](https://www.python.org/downloads/)

### 3. Install Poetry
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

Verify installation:
```bash
poetry --version
```

> **Note:** You may need to add Poetry to your PATH. Follow the instructions shown after installation or add this to your shell config:
> ```bash
> export PATH="$HOME/.local/bin:$PATH"
> ```

### 4. Configure Poetry to Use Python 3.10

**macOS (Homebrew):**
```bash
poetry env use $(brew --prefix python@3.10)/bin/python3.10
```

**Ubuntu/Windows:**
```bash
poetry env use python3.10
```

### 5. Install Dependencies
```bash
poetry install
```

### 6. Install Ollama (Optional - for LLM Classification)

Visit Ollama and follow the installation instructions for your operating system.

<div align="left">
   
[![Download Ollama](https://img.shields.io/badge/DOWNLOAD-OLLAMA-grey?style=for-the-badge&labelColor=black)](https://ollama.com/download)

</div>

### 7. Start the Application
```bash
poetry run streamlit run navigation.py
```

### Optional settings

| Environment variable | Purpose | Default |
|---|---|---|
| `CATEGORIZEAI_EXPERIMENTS_DIR` | Folder where datasets and trained models are stored | `st_pages/experiments` inside the project |
| `OLLAMA_HOST` | Address of the Ollama server (`host`, `host:port` or a full URL) | `http://localhost:11434` |

## 💻 Usage & Architecture

### 🏠 Home Page

Overview of all classification approaches, use cases, and documentation resources. Designed for easy navigation and quick understanding of application capabilities.

* Homepage dashboard showcasing the three core classification methodologies
* Explore detailed technical specifications and comparative performance capabilities across approaches
* Review comprehensive use case scenarios with external data source samples recommendations

### 🎯 Supervised Classification

Train specialized models with your labeled data. Ideal for domain-specific classifications, efficiency requirements, and data with very consistent patterns.

1. **Experiments Analysis**
   * Upload and configure your experiments with specific context and labeled classes, either as text files (one group of `.txt` files per label) or as a single delimited dataset (comma, tab, semicolon or pipe separated) with a text column and a label column. Texts that contain the separator must be enclosed in double quotes; a row that does not match the header is reported with its line number instead of being loaded shifted
   * Generate comprehensive distributional and statistical analysis
   * Visualize lexical distributions, word frequency patterns, and semantic clustering

2. **Model Training**
   * Select experiment datasets and configure train/test split parameters
   * Process text data with automated preprocessing mechanisms (multilingual stop words, accent-preserving tokenisation, duplicate removal before splitting)
   * Choose the algorithm: Logistic Regression (default) or CatBoost, both on TF-IDF features
   * Visualize performance metrics including classification reports, per-label metrics and word feature importance
   * Every trained model is saved together with its metrics and training settings

3. **Real-Time Prediction**
   * Select from trained models across different experiments
   * Enter text directly for immediate classification analysis
   * Visualize prediction probability distribution across all potential categories

4. **Batch Prediction**
   * Process and classify multiple text files simultaneously using trained classification models
   * Visualize prediction distributions and confidence levels across files
   * Export detailed prediction results with probability scores for each category

### 🔮 Zero-Shot Classification

Classify text without training using pre-trained transformer models. Perfect for dynamic categorization needs, potentially limited labeled data scenarios, and effective implementation requirements.

1. **Batch Prediction**
   * Select from state-of-the-art transformer-based models optimized for zero-shot classification
   * Configure custom classification labels and hypothesis templates with domain-specific contexts
   * Visualize prediction distributions and confidence levels across files
   * Export comprehensive results with classification metadata

### 🤖 LLM Text Classification

Leverage any of the Ollama LLMs for advanced classification tasks. Best suited for complex classification contexts, nuanced text understanding, and reasoning-based categorization.

1. **LLMs Management**
   * Browse and download Large Language Models through the Ollama API 
   * Manage installed models through an intuitive interface with detailed technical information
   * Install custom models by name with real-time download tracking

2. **Batch Prediction**
   * Select from downloaded LLM to process multiple text files simultaneously
   * Create detailed context prompts with domain-specific instructions for classification purposes
   * Visualize prediction distributions and confidence levels across files
   * Export structured results with probabilities and the model's reasoning for each file

## 🧪 Tests

The test-suite covers the text preprocessing, the experiment store, both training algorithms, inference, zero-shot and LLM classification, the charts, and every page driven through Streamlit's test harness, including what each page shows when something fails (a deleted dataset, a full disk, no internet, an Ollama error). It needs no Ollama server and downloads no model: the Hugging Face pipeline and the Ollama API are replaced by local stand-ins.

```bash
poetry install --with dev
poetry run pytest                 # about one minute
poetry run pytest --cov           # with a coverage report
```

One additional test loads the real default zero-shot model (about 560 MB download on first use):

```bash
poetry run pytest --run-slow
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

Distributed under the MIT License. See [LICENSE](https://github.com/TsLu1s/categorizeai/blob/main/LICENSE) for more information.

## 🔗 Contact 
 
Luis Santos - [LinkedIn](https://www.linkedin.com/in/lu%C3%ADsfssantos/)
