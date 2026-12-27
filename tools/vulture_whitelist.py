"""Vulture whitelist: names that are genuinely used, only from tests or notebooks.

`make deadcode` scans src/ and app/, which do not import the notebooks or the test suite,
so a public helper exercised only there looks unused. Each entry below is hand-checked
(see CLAUDE.md) and names a symbol that a notebook or test really does call. Keep it
minimal: prefer using a symbol in the app or the arena over whitelisting it.
"""
