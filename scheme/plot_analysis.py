import io
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from wordcloud import WordCloud

from scheme.theme import COLORS, FONT_FAMILY, hex_to_rgba, label_color_map, series_color, series_pattern

##########################################################################################
############################## Data Analysis Section

class DataAnalyzer:
    def __init__(self):
        self.colors = dict(COLORS)

        self.layout_config = {
            'width': 800,
            'height': 600,
            'paper_bgcolor': self.colors['background'],
            'plot_bgcolor': self.colors['background'],
            'margin': dict(l=80, r=80, t=40, b=80),
            'font_family': FONT_FAMILY
        }

    def _create_base_layout(self) -> Dict[str, Any]:
        """Create a standardized base layout for plots without titles."""
        return {
            **self.layout_config,
            'shapes': [{
                'type': 'rect',
                'xref': 'paper',
                'yref': 'paper',
                'x0': 0,
                'y0': 0,
                'x1': 1,
                'y1': 1,
                'line': dict(color=self.colors['secondary'], width=2)
            }]
        }

    def _create_axis_layout(self, title: str) -> Dict[str, Any]:
        """Create standardized axis layout."""
        return {
            'title': {
                'text': title,
                'font': {
                    'color': self.colors['text'],
                    'size': 14,
                    'family': self.layout_config['font_family']
                }
            },
            'gridcolor': self.colors['accent'],
            'tickfont': dict(
                color=self.colors['text'],
                size=12,
                family=self.layout_config['font_family']
            ),
            'zeroline': True,
            'zerolinecolor': self.colors['secondary'],
            'zerolinewidth': 2
        }

    def _legend_layout(self) -> Dict[str, Any]:
        return {
            'bgcolor': self.colors['background'],
            'bordercolor': self.colors['secondary'],
            'borderwidth': 1,
            'font': dict(color=self.colors['text'], family=self.layout_config['font_family'])
        }

    def _color_for(self, label: Any, color_map: Optional[Dict[str, str]]) -> str:
        return (color_map or {}).get(str(label), series_color(0))

    def plot_label_distribution(self, df: pd.DataFrame, target_col: str,
                                color_map: Optional[Dict[str, str]] = None) -> go.Figure:
        """Create donut chart showing label distribution (each label keeps its colour)."""
        label_counts = df[target_col].value_counts()
        color_map = color_map or label_color_map(sorted(label_counts.index.astype(str)))

        fig = go.Figure(data=[go.Pie(
            labels=[str(label) for label in label_counts.index],
            values=label_counts.values,
            hole=0.4,
            sort=False,
            marker=dict(
                colors=[self._color_for(label, color_map) for label in label_counts.index],
                line=dict(color=self.colors['background'], width=2)
            ),
            textinfo='label+percent',
            textfont=dict(size=14, family=self.layout_config['font_family']),
            hovertemplate="<b>%{label}</b><br>" +
                         "Count: %{value}<br>" +
                         "Percentage: %{percent}<extra></extra>"
        )])

        fig.update_layout(self._create_base_layout())
        fig.update_layout(legend=self._legend_layout())
        return fig

    def plot_text_length_distribution(self, df: pd.DataFrame, input_col: str, target_col: str,
                                      color_map: Optional[Dict[str, str]] = None) -> go.Figure:
        """Create histogram of text lengths (in characters) by label.

        All labels share the same bins. When some documents are far longer than
        the rest, lengths above the 95th percentile are grouped into the last
        bin; otherwise those outliers would squeeze every bar against the axis.
        """
        lengths = df[input_col].fillna('').astype(str).str.len()
        unique_labels = sorted(df[target_col].astype(str).unique())
        color_map = color_map or label_color_map(unique_labels)

        axis_title = 'Text Length (characters)'
        longest = int(lengths.max()) if len(lengths) else 0
        cap = int(lengths.quantile(0.95)) if len(lengths) else 0
        if cap > 0 and longest > 2 * cap:
            lengths = lengths.clip(upper=cap)
            axis_title = f'Text Length (characters; the longest 5% are shown at {cap:,})'
            longest = cap
        bin_size = max(1, -(-(longest + 1) // 40))  # about 40 bins, never narrower than one character

        fig = go.Figure()
        for label in unique_labels:
            mask = (df[target_col].astype(str) == label).to_numpy()
            fig.add_trace(go.Histogram(
                x=lengths[mask],
                name=label,
                xbins=dict(start=0, end=longest + bin_size, size=bin_size),
                marker=dict(
                    color=self._color_for(label, color_map),
                    line=dict(color=self.colors['background'], width=1)
                ),
                opacity=0.7,
                hovertemplate=f"<b>{label}</b><br>Length: %{{x}}<br>Count: %{{y}}<extra></extra>"
            ))

        layout = self._create_base_layout()
        layout.update({
            'xaxis': self._create_axis_layout(axis_title),
            'yaxis': self._create_axis_layout('Count'),
            'barmode': 'overlay',
            'legend': self._legend_layout()
        })

        fig.update_layout(layout)
        return fig

    def plot_common_words(self, df: pd.DataFrame, label: str, input_col: str, target_col: str,
                          color_map: Optional[Dict[str, str]] = None, n: int = 20,
                          exclude: Iterable[str] = ()) -> Optional[go.Figure]:
        """Create bar chart of most common words, in the colour of the label.

        Words listed in ``exclude`` are left out. The pages pass the negations
        there: they are kept in the text because they matter to a classifier,
        but "not" at the top of every label's chart says nothing about the label.
        """
        subset = df[df[target_col].astype(str) == str(label)]
        text = " ".join(str(text) for text in subset[input_col])
        excluded = frozenset(exclude)
        word_freq = Counter(word for word in text.split() if word not in excluded).most_common(n)
        if not word_freq:
            return None

        fig = go.Figure(data=[go.Bar(
            x=[word for word, _ in word_freq],
            y=[count for _, count in word_freq],
            marker=dict(
                color=self._color_for(label, color_map),
                line=dict(color=self.colors['background'], width=1)
            ),
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>"
        )])

        layout = self._create_base_layout()
        layout.update({
            'xaxis': {
                **self._create_axis_layout('Words'),
                'tickangle': 45
            },
            'yaxis': self._create_axis_layout('Count'),
            'showlegend': False
        })

        fig.update_layout(layout)
        return fig

    def generate_wordcloud(self, df: pd.DataFrame, label: str, input_col: str,
                           target_col: str) -> Optional[Figure]:
        """Generate wordcloud visualization (``None`` when the label has no words)."""
        subset = df[df[target_col].astype(str) == str(label)]
        text = " ".join(str(text) for text in subset[input_col])
        if not text.strip():
            return None

        try:
            # Match dimensions with common words plot
            wordcloud = WordCloud(
                max_font_size=60,
                max_words=100,
                background_color=self.colors['background'],
                width=800,
                height=482,  # Match height with common words plot
                colormap='RdYlBu',
                margin=5,
                random_state=42
            ).generate(text)
        except ValueError:
            return None  # nothing left to draw after WordCloud's own filtering

        # A standalone Figure is used instead of pyplot: pyplot keeps a global
        # reference to every figure, which leaks memory in a long-running app.
        fig = Figure(figsize=(8, 6))
        fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
        ax = fig.add_subplot(111)
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        fig.patch.set_facecolor(self.colors['background'])

        return fig

    def wordcloud_png(self, df: pd.DataFrame, label: str, input_col: str, target_col: str) -> Optional[bytes]:
        """The word cloud of a label as PNG bytes (``None`` when the label has no words).

        Laying out a word cloud takes about a second for a large label, so the
        pages keep this image in a cache instead of redrawing it on every rerun.
        """
        fig = self.generate_wordcloud(df, label, input_col, target_col)
        if fig is None:
            return None
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=200, bbox_inches='tight')
        return buffer.getvalue()


##########################################################################################
############################## Model Training Section
class ModelVisualization:
    """A class for creating standardized model visualization plots."""

    def __init__(self):
        # Color scheme
        self.colors = dict(COLORS)

        # Standard layout settings
        self.layout_config = {
            'width': 800,
            'height': 600,
            'paper_bgcolor': self.colors['background'],
            'plot_bgcolor': self.colors['background'],
            'margin': dict(l=80, r=80, t=120, b=80),
            'font_family': 'arial'
        }

    def _create_base_layout(self, title: str, subtitle: Optional[str] = None) -> Dict[str, Any]:
        """Create a standardized base layout for all plots."""
        layout = {
            'title': {
                'text': f'<b>{title}</b>' + (f'<br><sup>{subtitle}</sup>' if subtitle else ''),
                'font': {'color': self.colors['text'], 'size': 28, 'family': 'Arial, Helvetica, sans-serif'},
                'x': 0.5,
                'y': 0.95,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            **self.layout_config
        }

        # Add standard border
        layout['shapes'] = [{
            'type': 'rect',
            'xref': 'paper',
            'yref': 'paper',
            'x0': 0, 'y0': 0, 'x1': 1, 'y1': 1,
            'line': dict(color=self.colors['secondary'], width=2)
        }]

        return layout

    def _create_axis_layout(self, title: str) -> Dict[str, Any]:
        """Create standardized axis layout."""
        return {
            'title': {
                'text': f'<b>{title}</b>',
                'font': {'color': self.colors['text'], 'size': 16}
            },
            'gridcolor': self.colors['accent'],
            'tickfont': dict(color=self.colors['text'], size=14, family=self.layout_config['font_family']),
            'zeroline': True,
            'zerolinecolor': self.colors['secondary'],
            'zerolinewidth': 2
        }

    def _create_legend_layout(self) -> Dict[str, Any]:
        """Create standardized legend layout."""
        return {
            'font': dict(color=self.colors['text'], size=14, family=self.layout_config['font_family']),
            'bgcolor': hex_to_rgba(self.colors['background'], 0.8),
            'bordercolor': self.colors['secondary'],
            'borderwidth': 1,
            'x': 0.97,
            'y': 0.03,
            'xanchor': 'right',
            'yanchor': 'bottom'
        }

    def plot_classification_report(self, metrics: Dict[str, float], n_samples: int) -> go.Figure:
        """Create visualization of the headline metrics measured on the test set.

        Precision, recall and F1 are the support-weighted averages; macro F1
        (every class counts the same) is shown next to them because it is the
        figure to watch when classes are imbalanced.
        """
        names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Macro F1']
        values = [
            metrics['accuracy'],
            metrics['precision_weighted'],
            metrics['recall_weighted'],
            metrics['f1_weighted'],
            metrics['f1_macro'],
        ]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=names,
            y=values,
            text=[f'{value:.3f}' for value in values],
            textposition='auto',
            marker=dict(
                color=self.colors['primary'],
                line=dict(color=self.colors['accent'], width=1)
            ),
            hovertemplate='%{x}: %{y:.4f}<extra></extra>'
        ))

        layout = self._create_base_layout('Model Performance Metrics')
        layout.update({
            'xaxis': self._create_axis_layout('Metrics'),
            'yaxis': {
                **self._create_axis_layout('Score'),
                'range': [0, 1.1],
                'showgrid': True,
                'gridcolor': self.colors['accent'],
                'gridwidth': 1,
                'dtick': 0.2,
                'tickformat': '.1f'
            },
            'showlegend': False
        })
        fig.update_layout(layout)

        baseline = metrics.get('majority_baseline_accuracy')
        note = f'<b>Test samples:</b> {int(n_samples):,}'
        if baseline is not None:
            note += f' &nbsp;|&nbsp; <b>Majority-class baseline accuracy:</b> {baseline:.3f}'
        fig.add_annotation(
            x=0.5,
            y=1.08,
            xref='paper',
            yref='paper',
            text=note,
            showarrow=False,
            font=dict(
                size=14,
                color=self.colors['text'],
                family=self.layout_config['font_family']
            ),
            xanchor='center',
            yanchor='bottom'
        )

        return fig

    def plot_confusion_matrix(self, confusion: np.ndarray, labels: Sequence[str]) -> go.Figure:
        """Create confusion matrix heatmap (rows: true label, columns: predicted label)."""
        labels = [str(label) for label in labels]
        fig = go.Figure(data=go.Heatmap(
            z=confusion,
            x=labels,
            y=labels,
            colorscale=[[0, self.colors['background']], [1, self.colors['primary']]],
            text=confusion,
            texttemplate="%{text}",
            textfont={"size": 16},
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            hoverongaps=False,
            xgap=2,
            ygap=2
        ))

        layout = self._create_base_layout('Confusion Matrix')
        layout.update({
            'xaxis': {
                **self._create_axis_layout('Predicted Label'),
                'tickangle': 0,
                'type': 'category',
                'showgrid': False,
                'zeroline': False
            },
            'yaxis': {
                **self._create_axis_layout('True Label'),
                'autorange': "reversed",
                'type': 'category',
                'showgrid': False,
                'zeroline': False
            }
        })

        fig.update_layout(layout)
        return fig

    def plot_roc_curve(self, y_true: np.ndarray, y_score: np.ndarray, positive_label: str) -> go.Figure:
        """Create ROC curve for a binary problem (``y_score``: probability of ``positive_label``)."""
        y_true_numeric = (np.asarray(y_true).astype(str) == str(positive_label)).astype(int)
        fpr, tpr, _ = roc_curve(y_true_numeric, y_score, pos_label=1)
        roc_auc = auc(fpr, tpr)

        fig = go.Figure()

        # Add ROC curve
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            name=f'ROC (AUC = {roc_auc:.3f})',
            line=dict(color=self.colors['primary'], width=3),
            fill='tozeroy',
            fillcolor=hex_to_rgba(self.colors['primary'], 0.1)
        ))

        # Add random line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random',
            line=dict(dash='dash', color=self.colors['secondary'], width=2)
        ))

        layout = self._create_base_layout('ROC Curve Analysis', f'Positive class: {positive_label}')
        layout.update({
            'xaxis': self._create_axis_layout('False Positive Rate'),
            'yaxis': self._create_axis_layout('True Positive Rate'),
            'legend': self._create_legend_layout()
        })

        fig.update_layout(layout)
        return fig

    def plot_precision_recall_curve(self, y_true: np.ndarray, y_score: np.ndarray, positive_label: str) -> go.Figure:
        """Create precision-recall curve for a binary problem."""
        y_true_numeric = (np.asarray(y_true).astype(str) == str(positive_label)).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_numeric, y_score, pos_label=1)
        avg_precision = average_precision_score(y_true_numeric, y_score, pos_label=1)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recall,
            y=precision,
            name=f'PR (AP = {avg_precision:.3f})',
            line=dict(color=self.colors['primary'], width=3),
            fill='tozeroy',
            fillcolor=hex_to_rgba(self.colors['primary'], 0.1)
        ))

        layout = self._create_base_layout('Precision-Recall Analysis', f'Positive class: {positive_label}')
        layout.update({
            'xaxis': self._create_axis_layout('Recall'),
            'yaxis': self._create_axis_layout('Precision'),
            'legend': self._create_legend_layout(),
            'showlegend': True
        })

        fig.update_layout(layout)
        return fig

    def plot_feature_importance(self, features: pd.DataFrame) -> Optional[go.Figure]:
        """Create feature importance chart from a ``feature`` / ``importance`` table."""
        if features is None or features.empty:
            return None
        ordered = features.sort_values('importance', ascending=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=ordered['importance'],
            y=ordered['feature'],
            orientation='h',
            marker=dict(
                color=self.colors['primary'],
                line=dict(color=self.colors['accent'], width=1)
            ),
            hovertemplate='<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>'
        ))

        layout = self._create_base_layout('Feature Importance Analysis')
        layout.update({
            'height': max(600, len(ordered) * 25),
            'xaxis': self._create_axis_layout('Importance Score'),
            'yaxis': {**self._create_axis_layout('Features'), 'type': 'category'},
            'showlegend': False
        })

        fig.update_layout(layout)
        return fig


##########################################################################################
############################## Real-Time Prediction Analysis
def plot_confidence_gauge(confidence: float) -> go.Figure:
    """Gauge showing the model's confidence (0-1) in the class it predicted."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(confidence) * 100,
        number={'suffix': '%', 'valueformat': '.1f'},
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Confidence Score", 'font': {'size': 14, 'family': 'Inter'}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': COLORS['primary']},
            'steps': [
                {'range': [0, 50], 'color': COLORS['accent']},
                {'range': [50, 100], 'color': COLORS['highlight']}
            ]
        }
    ))

    fig.update_layout(
        height=350,
        paper_bgcolor=COLORS['background'],
        font={'color': COLORS['text']}
    )
    return fig


def plot_probability_distribution(labels: Sequence[str], probabilities: Sequence[float]) -> go.Figure:
    """Bar chart of the predicted probability of every class."""
    labels = [str(label) for label in labels]
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=list(probabilities),
            marker=dict(
                color=[series_color(i) for i in range(len(labels))],
                pattern=dict(shape=[series_pattern(i) for i in range(len(labels))]),
                line=dict(color=COLORS['background'], width=1)
            ),
            hovertemplate='<b>%{x}</b><br>Probability: %{y:.3f}<extra></extra>'
        )
    ])

    fig.update_layout(
        height=350,
        paper_bgcolor=COLORS['background'],
        plot_bgcolor=COLORS['background'],
        font={'color': COLORS['text'], 'family': 'Inter'},
        margin=dict(l=40, r=40, t=40, b=40),
        xaxis={'showgrid': False, 'type': 'category'},
        yaxis={
            'title': 'Probability',
            'showgrid': True,
            'gridcolor': COLORS['accent'],
            'range': [0, 1]
        }
    )
    return fig


##########################################################################################
############################## Batch Prediction Analysis
def probability_columns(df: pd.DataFrame) -> List[str]:
    """Columns that hold per-label probabilities, in their order of appearance."""
    return [col for col in df.columns if str(col).endswith('_probability')]


def plot_predictions_by_file(df: pd.DataFrame) -> go.Figure:
    """Grouped bars with the probability of every label for each file."""
    prob_cols = probability_columns(df)
    colors = COLORS
    font_family = 'Inter, Arial, sans-serif'

    fig = go.Figure()

    # Add prediction bars for each label
    for index, prob_col in enumerate(prob_cols):
        label = prob_col[:-len('_probability')]
        fig.add_trace(go.Bar(
            name=label,
            x=df['filename'],
            y=df[prob_col],
            marker=dict(
                color=series_color(index),
                pattern=dict(shape=series_pattern(index)),
                line=dict(color=colors['background'], width=1)
            ),
            hovertemplate=
                "<b>%{x}</b><br>" +
                f"{label}: %{{y:.3f}}<br>" +
                "<extra></extra>"
        ))

    # Configure layout with consistent styling
    fig.update_layout(
        title={
            'text': 'Prediction Probabilities by File',
            'font': {
                'family': font_family,
                'size': 25,
                'color': colors['text']
            },
            'x': 0.5,
            'xanchor': 'center',
            'y': 0.97,
            'yanchor': 'top'
        },
        yaxis_title={
            'text': 'Probability Score',
            'font': {
                'family': font_family,
                'size': 16,
                'color': colors['text']
            }
        },
        barmode='group',
        bargroupgap=0.05,
        height=600,
        xaxis=dict(
            type='category',
            range=[-0.5, len(df) - 0.5],
            rangeslider=dict(
                visible=True,
                thickness=0.05,
                bgcolor=colors['accent'],
                bordercolor=colors['secondary'],
                borderwidth=1
            ),
            tickangle=45,
            tickfont=dict(
                family=font_family,
                size=12,
                color=colors['text']
            )
        ),
        yaxis=dict(
            range=[0, 1.05],
            gridcolor=colors['accent'],
            gridwidth=1,
            zerolinecolor=colors['secondary'],
            zerolinewidth=2,
            tickfont=dict(
                family=font_family,
                size=12,
                color=colors['text']
            )
        ),
        margin=dict(b=100, l=50, r=50, t=120),
        plot_bgcolor=colors['background'],
        paper_bgcolor=colors['background'],
        font=dict(
            family=font_family,
            color=colors['text'],
            size=14
        ),
        showlegend=True,
        legend=dict(
            # Above the plot: below it the legend collided with the file names and the range slider
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5,
            bgcolor=colors['background'],
            bordercolor=colors['secondary'],
            borderwidth=1
        ),
        shapes=[{
            'type': 'rect',
            'xref': 'paper',
            'yref': 'paper',
            'x0': 0,
            'y0': 0,
            'x1': 1,
            'y1': 1,
            'line': dict(color=colors['secondary'], width=2)
        }]
    )

    return fig
