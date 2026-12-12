"""Jeffery-Hamel per-task baselines for the main table: the 30000-step unweighted runs (Reptile adaptation at every
sensor count; per-task network at K = 5 and 20), plus the latent decoder. The 10000-step runs under both weightings
stay in adapt_{weighted,unweighted}_s0.pkl for the appendix table."""
import os as _os; OUTROOT = _os.environ.get("FOLD_OUT", "out")
import pickle
o = f"{OUTROOT}/jh/"
rep = pickle.load(open(o + "adapt_unweighted30k_s0.pkl", "rb")); scr = pickle.load(open(o + "adapt_unweighted30kscr_s0.pkl", "rb"))
short = pickle.load(open(o + "adapt_unweighted_s0.pkl", "rb"))
merged = {k: v for k, v in rep.items() if k.startswith("reptile_")}
merged.update({k: v for k, v in scr.items() if k.startswith("scratch_")})
merged.update({k: v for k, v in short.items() if k.startswith("mad_")})
pickle.dump(merged, open(o + "adapt_s0.pkl", "wb")); print(sorted(merged))
