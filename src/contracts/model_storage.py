"""Model-only scratch contents, shared by runtime preparation and diagnostics."""

from pathlib import Path

PHI4_PROCESSOR_ASSETS = frozenset({
    "added_tokens.json", "config.json", "configuration_phi4mm.py", "merges.txt",
    "modeling_phi4mm.py", "preprocessor_config.json", "processing_phi4mm.py",
    "special_tokens_map.json", "speech_conformer_encoder.py", "tokenizer_config.json",
    "tokenizer.json", "vision_siglip_navit.py", "vocab.json",
})


def model_scratch_issues(storage_root: Path) -> list[tuple[Path, str]]:
    """Inspect paths only; never read private files or change model storage."""
    issues: list[tuple[Path, str]] = []
    if not storage_root.exists():
        return issues

    def regular(path: Path, *, directory: bool = False) -> bool:
        if path.is_symlink() or not path.resolve().is_relative_to(storage_root.resolve()):
            issues.append((path, "linked scratch content is not allowed"))
            return False
        if not (path.is_dir() if directory else path.is_file()):
            issues.append((path, "unexpected scratch entry type"))
            return False
        return True

    for runtime in sorted(storage_root.iterdir()):
        if not runtime.is_dir():
            continue
        scratch = runtime / "tmp"
        if not scratch.exists():
            continue
        if not regular(scratch, directory=True):
            continue
        for entry in sorted(scratch.iterdir()):
            if entry.name == ".gitkeep" and regular(entry):
                continue
            if runtime.name != "multimodal" or entry.name != "phi4":
                issues.append((entry, "model scratch is reserved for Phi-4 processor/weight offload"))
                continue
            if not regular(entry, directory=True):
                continue
            for work in sorted(entry.iterdir()):
                if work.name == ".gitkeep" and regular(work):
                    continue
                if not work.name.startswith("phi4_") or not regular(work, directory=True):
                    issues.append((work, "expected an owned phi4_ temporary directory"))
                    continue
                for group in sorted(work.iterdir()):
                    if group.name not in {"processor", "weights"}:
                        issues.append((group, "only processor assets and weight offload are allowed"))
                        continue
                    if not regular(group, directory=True):
                        continue
                    for asset in sorted(group.iterdir()):
                        if not regular(asset):
                            continue
                        allowed = (asset.name in PHI4_PROCESSOR_ASSETS if group.name == "processor"
                                   else asset.name == "index.json" or asset.suffix == ".dat")
                        if not allowed:
                            issues.append((asset, "file is not an approved model scratch asset"))
    return issues
