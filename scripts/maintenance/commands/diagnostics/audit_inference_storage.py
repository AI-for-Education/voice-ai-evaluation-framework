"""Report unexpected inference scratch paths without opening their contents."""

from contracts.model_storage import model_scratch_issues
from contracts.paths import inference_storage_root


def main() -> int:
    root = inference_storage_root()
    issues = model_scratch_issues(root)
    for path, reason in issues:
        print(f"{path.relative_to(root)}: {reason}")
    print(f"Model scratch audit: {len(issues)} unexpected entries.")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
