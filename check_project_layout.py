from pathlib import Path


EXPECTED_DIRS = [
    "manuscript",
    "manuscript/prompts",
    "manuscript/checks",
    "manuscript/outputs",
    "manuscript/sources",
    "manuscript/references",
    "manuscript/images",
    "archive/sources",
    "code",
    "data",
    "logs",
    ".cursor",
]

EXPECTED_FILES = [
    "paper.prompt",
    "README.md",
    "Makefile",
    "LICENSE",
    ".cursor/.workspace",
    ".cursor/rules",
    "manuscript/checks/check_structure.py",
    "manuscript/prompts/paper.prompt",
    "manuscript/prompts/writing.prompt",
]


def main() -> None:
    root = Path(".")
    print("Checking project layout in", root.resolve())

    missing_dirs = [d for d in EXPECTED_DIRS if not (root / d).is_dir()]
    missing_files = [f for f in EXPECTED_FILES if not (root / f).exists()]

    if not missing_dirs:
        print("All expected directories are present.")
    else:
        print("Missing directories:")
        for d in missing_dirs:
            print(" -", d)

    if not missing_files:
        print("All expected files are present.")
    else:
        print("Missing files:")
        for f in missing_files:
            print(" -", f)


if __name__ == "__main__":
    main()


