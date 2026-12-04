"""Choose dashboard CSV inputs without an implicit local download destination."""

from collections.abc import Callable, Mapping

from contracts.output_paths import resolve_output_path


def choose_csv_source(
    *,
    default: str,
    environment: Mapping[str, str],
    download: Callable[[str, str], None],
) -> str:
    """Preserve local input selection and require an explicit URL destination."""
    if source := environment.get("EGRA_CSV_PATH"):
        return source
    url = environment.get("EGRA_CSV_URL")
    if not url:
        return default
    destination = environment.get("EGRA_CSV_LOCAL", "")
    if not destination.strip():
        raise ValueError(
            "EGRA_CSV_URL requires an explicit EGRA_CSV_LOCAL destination; "
            "choose a file under input_output_data/."
        )
    if not resolve_output_path(destination).exists():
        download(url, destination)
    return destination
