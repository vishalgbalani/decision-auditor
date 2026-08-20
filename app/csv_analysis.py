"""CSV analysis for the optional 'supporting data' upload on the guided form."""

import io

import pandas as pd

MAX_ROWS = 500


class CsvAnalysisError(Exception):
    pass


def _format_number(value) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:.2f}"


def _analyze_numeric_column(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "no non-empty values"
    stats = (
        f"mean={_format_number(non_null.mean())}, "
        f"median={_format_number(non_null.median())}, "
        f"min={_format_number(non_null.min())}, "
        f"max={_format_number(non_null.max())}"
    )
    return stats


def _analyze_categorical_column(series: pd.Series) -> str:
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return "no non-empty values"
    counts = non_null.value_counts().head(5)
    total = len(non_null)
    parts = [f'"{val}" ({count}/{total}, {count / total * 100:.0f}%)' for val, count in counts.items()]
    return "top values — " + ", ".join(parts)


def analyze_csv(raw_bytes: bytes) -> dict:
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise CsvAnalysisError("Could not parse this file as CSV.") from exc

    if df.empty or len(df.columns) == 0:
        raise CsvAnalysisError("The CSV file is empty.")

    total_rows = len(df)
    truncated = total_rows > MAX_ROWS
    analyzed_df = df.tail(MAX_ROWS) if truncated else df
    analyzed_rows = len(analyzed_df)

    column_lines = []
    pattern_notes = []
    has_data_gaps = truncated

    for col in analyzed_df.columns:
        series = analyzed_df[col]
        missing = int(series.isna().sum())
        missing_pct = (missing / analyzed_rows * 100) if analyzed_rows else 0
        nunique = series.nunique(dropna=True)

        if missing > 0:
            has_data_gaps = True

        if pd.api.types.is_numeric_dtype(series):
            col_type = "numeric"
            detail = _analyze_numeric_column(series)
        else:
            col_type = "categorical"
            detail = _analyze_categorical_column(series)

        missing_note = f"; {missing} missing ({missing_pct:.0f}%)" if missing else ""
        column_lines.append(f"- {col} ({col_type}): {detail}{missing_note}")

        if nunique == analyzed_rows and analyzed_rows > 1:
            pattern_notes.append(f'"{col}" looks like a unique identifier (every value is distinct) — excluded from meaningful distribution analysis.')
        elif nunique == 1:
            pattern_notes.append(f'"{col}" has a single constant value across all rows.')
        if missing_pct > 20:
            pattern_notes.append(f'"{col}" has significant missing data ({missing_pct:.0f}% of rows).')

    summary_lines = []
    if truncated:
        summary_lines.append(f"Analyzing most recent {MAX_ROWS} of {total_rows} records.")
    summary_lines.append(f"Uploaded data: {analyzed_rows} rows analyzed, {len(analyzed_df.columns)} columns.")
    summary_lines.append("")
    summary_lines.append("Columns:")
    summary_lines.extend(column_lines)
    summary_lines.append("")
    summary_lines.append("Notable patterns:")
    summary_lines.extend([f"- {p}" for p in pattern_notes] if pattern_notes else ["- None detected."])

    summary_text = "\n".join(summary_lines)

    return {
        "total_rows": total_rows,
        "analyzed_rows": analyzed_rows,
        "truncated": truncated,
        "column_count": len(analyzed_df.columns),
        "column_names": list(analyzed_df.columns.astype(str)),
        "summary_text": summary_text,
        "has_data_gaps": has_data_gaps,
    }
