"""Stage 1 smoke tests verifying the initial project structure and files."""

from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestProjectStructure(unittest.TestCase):
    """Verify that core Stage 1 directories and files exist."""

    def test_required_directories_exist(self) -> None:
        required_dirs = [
            "config",
            "data/raw",
            "data/processed",
            "dashboard",
            "docs/learning-notes",
            "models",
            "notebooks",
            "reports/figures",
            "src/data",
            "src/analysis",
            "src/features",
            "src/models",
            "src/evaluation",
            "src/visualization",
            "tests",
        ]
        for rel_dir in required_dirs:
            path = PROJECT_ROOT / rel_dir
            self.assertTrue(path.is_dir(), f"Missing directory: {rel_dir}")

    def test_required_root_files_exist(self) -> None:
        required_files = [
            ".gitignore",
            "README.md",
            "requirements.txt",
            "config/settings.yaml",
            "docs/PROJECT_ARCHITECTURE.md",
        ]
        for rel_file in required_files:
            path = PROJECT_ROOT / rel_file
            self.assertTrue(path.is_file(), f"Missing file: {rel_file}")

    def test_src_packages_importable(self) -> None:
        import src  # noqa: F401
        import src.analysis  # noqa: F401
        import src.data  # noqa: F401
        import src.evaluation  # noqa: F401
        import src.features  # noqa: F401
        import src.models  # noqa: F401
        import src.visualization  # noqa: F401


if __name__ == "__main__":
    unittest.main()
