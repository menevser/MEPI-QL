"""Version stamp for the per-(algo, K, seed) JSON records written by sweep_run_k_ensemble.py."""

RECORD_VERSION = 4

def record_is_current(rec):
    return isinstance(rec, dict) and rec.get("record_version") == RECORD_VERSION

def keep_current(records, source=""):
    """Filter a list of loaded records down to the current version and print how many were dropped."""
    kept = [r for r in records if record_is_current(r)]
    dropped = len(records) - len(kept)
    if dropped:
        where = f" in {source}" if source else ""
        print(f"[record_version] ignoring {dropped} record(s){where} written before "
              f"record_version={RECORD_VERSION} (not comparable; rerun "
              f"sweep_run_k_ensemble.py to regenerate them)")
    return kept
