"""
prereg.py -- Load the frozen research design and refuse to run if it has been altered.

Every research script must start with:
    from src.prereg import load_design; D = load_design()
"""
import hashlib, os, sys
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["config/prereg.yaml", "report/RESEARCH_DESIGN_PREREGISTRATION.md"]
HASHFILE = os.path.join(ROOT, "report", "PREREG_SHA256.txt")


def _sha(path):
    return hashlib.sha256(open(os.path.join(ROOT, path), "rb").read()).hexdigest()


def stored_hashes():
    out = {}
    for line in open(HASHFILE):
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            out[parts[1]] = parts[0]
    return out


def verify():
    stored = stored_hashes()
    bad = [f for f in FILES if stored.get(f) != _sha(f)]
    if bad:
        sys.exit("PRE-REGISTRATION HASH MISMATCH for %s.\nThe design was modified after freezing. "
                 "Log a deviation in report/DEVIATIONS.md or restore the frozen files." % bad)
    return True


def load_design():
    verify()
    D = yaml.safe_load(open(os.path.join(ROOT, "config", "prereg.yaml")))
    cand = D["candidates"]
    n = len(cand["rule_based"]) + len(cand["composites"]) + len(cand["ml"])
    assert n == cand["K"] == 18, "candidate family size changed"
    assert abs(sum(D["selection"]["scorecard_weights"].values()) - 1.0) < 1e-9
    return D


def freeze():
    """One-off: write hashes. Called only at registration time."""
    with open(HASHFILE, "w") as fh:
        fh.write("# SHA-256 of the frozen pre-registration files\n")
        for f in FILES:
            fh.write(f"{_sha(f)}  {f}\n")


if __name__ == "__main__":
    print("verified" if verify() else "")
