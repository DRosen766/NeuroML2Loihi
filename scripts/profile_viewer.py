"""Convert a .prof binary profile to sorted text output.

Usage: python scripts/profile_viewer.py <profile.prof> [sort_key]
"""

import pstats
import sys

stats = pstats.Stats(sys.argv[1])
stats.sort_stats(sys.argv[2] if len(sys.argv) > 2 else "cumulative")
stats.print_stats()
