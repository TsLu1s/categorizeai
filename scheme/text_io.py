"""Reading user-supplied text: uploaded files, labels and tabular datasets.

Everything here is pure Python/pandas (no Streamlit), so it can be unit-tested
with any object that exposes ``name`` and ``getvalue()``/``read()``.
"""
import codecs
import csv
import io
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

TEXT_COLUMN = 'text'
LABEL_COLUMN = 'label'
FILENAME_COLUMN = 'filename'

_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)

# Column separators recognised in uploaded tables, in order of preference.
DELIMITERS: Tuple[str, ...] = (',', '\t', ';', '|')
_SNIFF_CHARS = 64_000   # how much of the file is inspected to find the delimiter
_SNIFF_ROWS = 100

# The csv module refuses fields longer than 128 KiB by default, and a single
# document (a report, a book chapter) can be longer than that. The limit is
# process-wide, so it is raised once here rather than around each call, which
# would race between Streamlit sessions.
csv.field_size_limit(2**31 - 1)


def decode_bytes(data: bytes) -> Tuple[str, str]:
    """Decode raw file content, returning ``(text, encoding_used)``.

    UTF-8 (with or without BOM) is tried first, then UTF-16 when a byte-order
    mark is present, then Windows-1252, and finally Latin-1, which accepts any
    byte sequence. Text files exported from Windows tools in Western European
    languages are frequently not UTF-8, so a single strict decode is not enough.
    """
    if data.startswith(_UTF16_BOMS):
        try:
            return data.decode('utf-16'), 'utf-16'
        except UnicodeDecodeError:
            pass
    for encoding in ('utf-8-sig', 'cp1252'):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode('latin-1'), 'latin-1'


def read_upload(file: Any) -> bytes:
    """Return the full content of an uploaded file regardless of read position."""
    if hasattr(file, 'getvalue'):
        return file.getvalue()
    if hasattr(file, 'seek'):
        file.seek(0)
    return file.read()


def clean_labels(labels: Iterable[Optional[str]]) -> List[str]:
    """Strip surrounding whitespace from label names (``None`` becomes "")."""
    return [(label or '').strip() for label in labels]


def validate_labels(labels: Sequence[str]) -> List[str]:
    """Return a list of human-readable problems with a set of label names."""
    problems = []
    if any(not label for label in labels):
        problems.append("Every label needs a name.")
    lowered = [label.casefold() for label in labels if label]
    if len(set(lowered)) != len(lowered):
        problems.append("Label names must be unique (ignoring upper/lower case).")
    return problems


@dataclass
class LoadReport:
    """What happened while reading a batch of uploaded files."""
    loaded: int = 0
    empty: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    over_limit: int = 0
    non_utf8: List[str] = field(default_factory=list)

    def messages(self) -> List[str]:
        """Warnings worth showing to the user (empty when all went well)."""
        notes = []
        if self.empty:
            notes.append(f"Skipped {len(self.empty)} empty file(s): {_preview(self.empty)}")
        if self.failed:
            notes.append(f"Could not read {len(self.failed)} file(s): {_preview(self.failed)}")
        if self.over_limit:
            notes.append(f"Maximum input limit reached: {self.over_limit} file(s) were not processed.")
        return notes

    def merge(self, other: 'LoadReport') -> None:
        self.loaded += other.loaded
        self.empty += other.empty
        self.failed += other.failed
        self.over_limit += other.over_limit
        self.non_utf8 += other.non_utf8


def _preview(names: Sequence[str], limit: int = 5) -> str:
    shown = ', '.join(names[:limit])
    return f"{shown}, ..." if len(names) > limit else shown


def documents_from_uploads(files: Iterable[Any], max_files: Optional[int] = None,
                           input_col: str = TEXT_COLUMN) -> Tuple[pd.DataFrame, LoadReport]:
    """Turn uploaded text files into a ``filename`` / text DataFrame.

    Empty and unreadable files are skipped and reported instead of aborting the
    whole batch. Files sharing a name get a numeric suffix so that every
    document stays distinguishable in charts and exports.
    """
    files = list(files or [])
    report = LoadReport()
    if max_files is not None and len(files) > max_files:
        report.over_limit = len(files) - max_files
        files = files[:max_files]

    rows: List[Dict[str, str]] = []
    seen: Dict[str, int] = {}
    for file in files:
        name = str(getattr(file, 'name', 'document'))
        try:
            text, encoding = decode_bytes(read_upload(file))
        except Exception:
            report.failed.append(name)
            continue
        if not text.strip():
            report.empty.append(name)
            continue
        if encoding not in ('utf-8-sig',):
            report.non_utf8.append(name)
        seen[name] = seen.get(name, 0) + 1
        unique_name = name if seen[name] == 1 else f"{name} ({seen[name]})"
        rows.append({FILENAME_COLUMN: unique_name, input_col: text})

    report.loaded = len(rows)
    return pd.DataFrame(rows, columns=[FILENAME_COLUMN, input_col]), report


def labelled_frame_from_uploads(files_by_label: Dict[str, Iterable[Any]], input_col: str = TEXT_COLUMN,
                                target_col: str = LABEL_COLUMN) -> Tuple[pd.DataFrame, LoadReport]:
    """Build a labelled dataset from ``{label: uploaded files}``."""
    frames = []
    report = LoadReport()
    for label, files in files_by_label.items():
        documents, label_report = documents_from_uploads(files, input_col=input_col)
        report.merge(label_report)
        if not documents.empty:
            frames.append(pd.DataFrame({input_col: documents[input_col], target_col: label}))
    if not frames:
        return pd.DataFrame(columns=[input_col, target_col]), report
    return pd.concat(frames, ignore_index=True), report


def _sample_rows(text: str, delimiter: str) -> List[List[str]]:
    """The first rows of ``text`` split with ``delimiter`` (blank lines are skipped)."""
    sample = text[:_SNIFF_CHARS]
    rows = [row for row in islice(csv.reader(io.StringIO(sample, newline=''), delimiter=delimiter),
                                  _SNIFF_ROWS + 1) if row]
    if len(text) > len(sample) and len(rows) > 2:
        rows.pop()  # the sample may end in the middle of the last record
    return rows


def detect_delimiter(text: str) -> str:
    """Find the column separator of a delimited text file.

    Every candidate is tried with a real CSV parser on the beginning of the
    file, so separators inside quoted fields do not count. The winner splits
    the header into at least two columns and gives the most rows the same
    number of fields as the header. A comma is returned when no candidate
    qualifies, which leaves a single-column table for the caller to reject.

    (``csv.Sniffer`` is not used: on free text it happily picks a letter as
    the separator.)
    """
    best, best_score = DELIMITERS[0], (-1.0, 0)
    for delimiter in DELIMITERS:
        rows = _sample_rows(text, delimiter)
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        body = rows[1:]
        consistency = sum(len(row) == width for row in body) / len(body) if body else 1.0
        if (consistency, width) > best_score:
            best, best_score = delimiter, (consistency, width)
    return best


def _column_names(header: Sequence[str]) -> List[str]:
    """Trimmed, non-empty and unique column names for a header row."""
    names: List[str] = []
    for position, raw in enumerate(header, start=1):
        base = raw.strip() or f"column {position}"
        name, copy = base, 1
        while name in names:
            copy += 1
            name = f"{base} ({copy})"
        names.append(name)
    return names


def _fit_row(row: List[str], width: int, where: str) -> List[str]:
    """Make a data row exactly ``width`` cells wide.

    Short rows are padded and trailing empty cells are dropped. Extra cells
    that hold a value are refused: ``where`` names the row in the message.
    """
    if len(row) <= width:
        return row + [''] * (width - len(row))
    if any(cell.strip() for cell in row[width:]):
        raise ValueError(
            f"{where} has {len(row)} values but the header has {width} columns. "
            "Enclose texts that contain the column separator in double quotes."
        )
    return row[:width]


def read_table(file: Any) -> pd.DataFrame:
    """Read an uploaded delimited file (CSV, TSV, ...) with every cell kept as text.

    The separator is detected among comma, tab, semicolon and pipe. Values
    such as "NA", "None" or "null" are preserved verbatim instead of being
    turned into missing values, because they are legitimate label names.
    Short rows are padded with empty cells and trailing empty cells are
    ignored.

    Raises:
        ValueError: if the file is empty or cannot be parsed, or if a row has
            more values than the header has columns. The latter means a text
            contains an unquoted separator; guessing where the text ends would
            silently shift or cut the data, so the row is reported instead.
    """
    name = getattr(file, 'name', 'file')
    text, _ = decode_bytes(read_upload(file))
    if not text.strip():
        raise ValueError(f"'{name}' is empty.")

    header: Optional[List[str]] = None
    rows: List[List[str]] = []
    try:
        reader = csv.reader(io.StringIO(text, newline=''), delimiter=detect_delimiter(text))
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue  # blank line
            if header is None:
                header = _column_names(row)
            else:
                rows.append(_fit_row(row, len(header), f"Line {reader.line_num} of '{name}'"))
    except csv.Error as error:
        raise ValueError(f"Could not parse '{name}' as a delimited text table: {error}") from error
    if header is None:
        raise ValueError(f"'{name}' is empty.")
    return pd.DataFrame(rows, columns=header, dtype=str)


def case_variant_labels(labels: Iterable[Any]) -> List[List[str]]:
    """Groups of labels that only differ by upper/lower case or spacing.

    ``["Spam", "spam", "ham"]`` gives ``[["Spam", "spam"]]``. Such labels are
    almost always the same category typed in two ways, and a classifier would
    treat them as different classes.
    """
    groups: Dict[str, List[str]] = {}
    for label in dict.fromkeys(str(label) for label in labels):
        groups.setdefault(' '.join(label.split()).casefold(), []).append(label)
    return [sorted(variants) for variants in groups.values() if len(variants) > 1]


def labelled_frame_from_table(table: pd.DataFrame, text_column: str, label_column: str,
                              input_col: str = TEXT_COLUMN, target_col: str = LABEL_COLUMN) -> pd.DataFrame:
    """Extract a clean ``text`` / ``label`` dataset from two columns of a table.

    Rows with an empty text or an empty label are dropped; labels are stripped
    of surrounding whitespace.
    """
    if text_column == label_column:
        raise ValueError("The text column and the label column must be different.")
    for column in (text_column, label_column):
        if column not in table.columns:
            raise ValueError(f"Column '{column}' was not found in the uploaded table.")
    frame = pd.DataFrame({
        input_col: table[text_column].astype(str),
        target_col: table[label_column].astype(str).str.strip(),
    })
    keep = (frame[input_col].str.strip() != '') & (frame[target_col] != '')
    return frame[keep].reset_index(drop=True)
