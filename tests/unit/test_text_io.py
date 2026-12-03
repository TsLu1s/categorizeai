"""Reading uploaded files, labels and tabular datasets."""
import io

import pytest

from scheme import text_io


# ----------------------------------------------------------------------------- decoding
@pytest.mark.parametrize("data, expected_text, expected_encoding", [
    ("Olá, ação!".encode("utf-8"), "Olá, ação!", "utf-8-sig"),
    (b"\xef\xbb\xbfwith bom", "with bom", "utf-8-sig"),
    ("Olá, ação! “aspas”".encode("cp1252"), "Olá, ação! “aspas”", "cp1252"),
    ("Olá UTF-16".encode("utf-16"), "Olá UTF-16", "utf-16"),
    (b"caf\xe9 \x81", "caf\xe9 \x81", "latin-1"),  # 0x81 is undefined in cp1252
    (b"", "", "utf-8-sig"),
])
def test_decode_bytes_tries_encodings_in_order(data, expected_text, expected_encoding):
    assert text_io.decode_bytes(data) == (expected_text, expected_encoding)


def test_read_upload_ignores_the_current_read_position(upload):
    stream = io.BytesIO(b"hello world")
    stream.read()  # a previous reader consumed the stream
    assert text_io.read_upload(stream) == b"hello world"
    assert text_io.read_upload(upload("a.txt", "abc")) == b"abc"


def test_read_upload_supports_plain_file_objects(tmp_path):
    class ReadOnly:
        def read(self):
            return b"data"

    assert text_io.read_upload(ReadOnly()) == b"data"

    path = tmp_path / "note.txt"
    path.write_bytes(b"hello world")
    with open(path, "rb") as handle:   # a real file: no getvalue(), and someone already read from it
        handle.read(6)
        assert text_io.read_upload(handle) == b"hello world"


def test_utf16_mark_followed_by_invalid_data_falls_back_to_a_single_byte_encoding():
    assert text_io.decode_bytes(b"\xff\xfea") == ("\u00ff\u00fea", "cp1252")


# ----------------------------------------------------------------------------- labels
def test_clean_labels_strips_whitespace_and_none():
    assert text_io.clean_labels(["  spam ", None, "", "ham"]) == ["spam", "", "", "ham"]


@pytest.mark.parametrize("labels, n_problems", [
    (["spam", "ham"], 0),
    (["spam", ""], 1),
    (["Spam", "spam"], 1),
    (["", ""], 1),
    (["a", "A", ""], 2),
])
def test_validate_labels(labels, n_problems):
    assert len(text_io.validate_labels(labels)) == n_problems


# ----------------------------------------------------------------------------- documents
def test_documents_from_uploads_skips_empty_and_renames_duplicates(upload):
    files = [upload("a.txt", "first"), upload("blank.txt", "  \n "), upload("a.txt", "second"), upload("b.txt", "third")]
    documents, report = text_io.documents_from_uploads(files)

    assert documents["filename"].tolist() == ["a.txt", "a.txt (2)", "b.txt"]
    assert documents["text"].tolist() == ["first", "second", "third"]
    assert report.loaded == 3 and report.empty == ["blank.txt"] and not report.failed
    assert any("empty" in message for message in report.messages())


def test_documents_from_uploads_applies_the_input_limit(upload):
    files = [upload(f"{i}.txt", f"text {i}") for i in range(5)]
    documents, report = text_io.documents_from_uploads(files, max_files=3)
    assert len(documents) == 3 and report.over_limit == 2
    assert any("Maximum input limit" in message for message in report.messages())


def test_a_non_utf8_file_no_longer_aborts_the_whole_batch(upload):
    """Regression: one Windows-1252 file made the original loader discard every file of the label."""
    files = [upload("utf8.txt", "notícia verdadeira"), upload("win.txt", "notícia falsa", encoding="cp1252")]
    documents, report = text_io.documents_from_uploads(files)
    assert documents["text"].tolist() == ["notícia verdadeira", "notícia falsa"]
    assert report.non_utf8 == ["win.txt"] and report.messages() == []


def test_unreadable_file_is_reported_not_raised():
    class Broken:
        name = "broken.txt"

        def getvalue(self):
            raise OSError("disk error")

    documents, report = text_io.documents_from_uploads([Broken()])
    assert documents.empty and list(documents.columns) == ["filename", "text"]
    assert report.failed == ["broken.txt"]
    assert report.messages() == ["Could not read 1 file(s): broken.txt"]


def test_no_files_gives_an_empty_frame_with_the_expected_columns():
    documents, report = text_io.documents_from_uploads(None)
    assert documents.empty and list(documents.columns) == ["filename", "text"] and report.loaded == 0


def test_labelled_frame_from_uploads_assigns_labels(upload):
    frame, report = text_io.labelled_frame_from_uploads({
        "spam": [upload("s1.txt", "win money"), upload("s2.txt", "")],
        "ham": [upload("h1.txt", "see you at lunch")],
        "unused": [],
    })
    assert sorted(zip(frame["text"], frame["label"], strict=True)) == [("see you at lunch", "ham"), ("win money", "spam")]
    assert report.loaded == 2 and report.empty == ["s2.txt"]


def test_labelled_frame_from_uploads_without_content_is_empty(upload):
    frame, _ = text_io.labelled_frame_from_uploads({"a": [upload("x.txt", " ")], "b": []})
    assert frame.empty and list(frame.columns) == ["text", "label"]


# ----------------------------------------------------------------------------- tables
@pytest.mark.parametrize("content", [
    "review,sentiment\nGreat film,pos\nAwful plot,neg\n",
    "review;sentiment\nGreat film;pos\nAwful plot;neg\n",
    "review\tsentiment\nGreat film\tpos\nAwful plot\tneg\n",
    "review|sentiment\nGreat film|pos\nAwful plot|neg\n",
])
def test_read_table_detects_the_delimiter(upload, content):
    table = text_io.read_table(upload("data.csv", content))
    assert list(table.columns) == ["review", "sentiment"]
    assert table["sentiment"].tolist() == ["pos", "neg"]


@pytest.mark.parametrize("delimiter", ["\t", ";", "|"])
def test_other_separators_inside_the_text_do_not_confuse_the_detection(upload, delimiter):
    """Regression: a pipe-delimited file whose texts contain commas was split on the letter "t"."""
    rows = [f"Hello, world; doc {i}, with punctuation{delimiter}{'a' if i % 2 else 'b'}" for i in range(30)]
    if delimiter == ";":
        rows = [row.replace("world; doc", "world doc") for row in rows]
    table = text_io.read_table(upload("data.csv", f"text{delimiter}label\n" + "\n".join(rows)))
    assert list(table.columns) == ["text", "label"] and len(table) == 30
    assert table["label"].value_counts().to_dict() == {"a": 15, "b": 15}
    assert table["text"].str.startswith("Hello, world").all()


def test_single_column_file_stays_a_single_column(upload):
    """Regression: "text" was split on its own letters into three nonsense columns."""
    table = text_io.read_table(upload("one.csv", "text\n" + "\n".join(f"just one column {i}" for i in range(20))))
    assert list(table.columns) == ["text"] and len(table) == 20
    assert text_io.detect_delimiter("no separator at all") == ","


def test_quoted_fields_keep_separators_quotes_and_line_breaks(upload):
    content = 'review,sentiment\n"One, two; three | four\nsecond ""line""",pos\nplain,neg\n'
    table = text_io.read_table(upload("data.csv", content))
    assert table["review"].tolist() == ['One, two; three | four\nsecond "line"', "plain"]
    assert table["sentiment"].tolist() == ["pos", "neg"]


def test_text_with_an_unquoted_separator_is_reported_not_shifted(upload):
    """Regression: the extra values silently became the index, so labels and texts were shifted."""
    content = "label,text\npos,fine\nneg,I liked it, really, a lot\n"
    with pytest.raises(ValueError, match=r"Line 3 of 'reviews.csv' has 4 values but the header has 2 columns"):
        text_io.read_table(upload("reviews.csv", content))


def test_trailing_separators_short_rows_and_blank_lines_are_tolerated(upload):
    content = "v1,v2,,\r\nham,hello there,,\r\n\r\nspam,win a prize,,,,\r\nham\r\n"
    table = text_io.read_table(upload("sms.csv", content, encoding="latin-1"))
    assert list(table.columns) == ["v1", "v2", "column 3", "column 4"]
    assert table[["v1", "v2"]].values.tolist() == [["ham", "hello there"], ["spam", "win a prize"], ["ham", ""]]


def test_documents_longer_than_the_csv_field_limit_are_read(upload):
    """Regression: a document above 131,072 characters aborted the upload."""
    long_text = "word " * 40_000
    table = text_io.read_table(upload("long.csv", f'text,label\n"{long_text}",a\nshort,b\n'))
    assert table["text"].str.len().tolist() == [200_000, 5]


def test_delimiter_detection_only_inspects_the_beginning_of_large_files(upload):
    rows = "\n".join(f'"document {i}, with a comma and some more words to make it longer";{i % 3}' for i in range(5000))
    content = "text;label\n" + rows
    assert len(content) > 3 * text_io._SNIFF_CHARS
    table = text_io.read_table(upload("big.csv", content))
    assert list(table.columns) == ["text", "label"] and len(table) == 5000


@pytest.mark.parametrize("content", ["", "  \n\n", ",,,\n,,\n"])
def test_empty_table_is_reported(upload, content):
    with pytest.raises(ValueError, match="'nothing.csv' is empty"):
        text_io.read_table(upload("nothing.csv", content))


def test_header_only_table_has_columns_and_no_rows(upload):
    table = text_io.read_table(upload("data.csv", "\ufefftext,label\n"))
    assert list(table.columns) == ["text", "label"] and table.empty


def test_column_names_are_trimmed_and_made_unique(upload):
    table = text_io.read_table(upload("data.csv", " text ,text,,label\na,b,c,d\n"))
    assert list(table.columns) == ["text", "text (2)", "column 3", "label"]
    assert table.iloc[0].tolist() == ["a", "b", "c", "d"]


def test_case_variant_labels_groups_spellings_of_the_same_label():
    assert text_io.case_variant_labels(["Spam", "ham", "spam", " SPAM", "Ham", "eggs", "spam"]) == [
        [" SPAM", "Spam", "spam"], ["Ham", "ham"]]
    assert text_io.case_variant_labels(["new  york", "New York", "boston"]) == [["New York", "new  york"]]
    assert text_io.case_variant_labels(["a", "b", 1, 2]) == []


def test_read_table_keeps_na_like_values_and_numbers_as_text(upload):
    table = text_io.read_table(upload("data.csv", "text,label\nfirst,None\nsecond,NA\nthird,1\n"))
    assert table["label"].tolist() == ["None", "NA", "1"]


def test_labelled_frame_from_table_cleans_rows(upload):
    table = text_io.read_table(upload("d.csv", "id,body,topic\n1,Goal scored, sports \n2,,music\n3,Rates rise,\n4,New album,music\n"))
    frame = text_io.labelled_frame_from_table(table, "body", "topic")
    assert frame.to_dict("list") == {"text": ["Goal scored", "New album"], "label": ["sports", "music"]}


def test_labelled_frame_from_table_rejects_bad_column_choices(upload):
    table = text_io.read_table(upload("d.csv", "a,b\nx,y\n"))
    with pytest.raises(ValueError, match="must be different"):
        text_io.labelled_frame_from_table(table, "a", "a")
    with pytest.raises(ValueError, match="not found"):
        text_io.labelled_frame_from_table(table, "a", "missing")


def test_parser_errors_are_reported_with_the_file_name(upload, monkeypatch):
    """On Python 3.10 a NUL character makes the csv module raise; the page must get a readable message."""
    def refuse(*args, **kwargs):
        raise text_io.csv.Error("line contains NUL")

    monkeypatch.setattr(text_io.csv, "reader", refuse)
    with pytest.raises(ValueError, match="Could not parse 'binary.csv' as a delimited text table: line contains NUL"):
        text_io.read_table(upload("binary.csv", "text,label\nab,c\n"))
