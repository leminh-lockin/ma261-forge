"""Tests must never touch real progress: every import of the app starts in a throwaway folder."""
import os, tempfile
os.environ["FORGE_DATA"] = tempfile.mkdtemp(prefix="forge-test-")
