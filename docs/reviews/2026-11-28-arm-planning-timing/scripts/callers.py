import cProfile, pstats, sys, io, runpy
sys.argv = ["plan_timing", "--label", "callers", "--truth", "docs/reviews/2026-11-28-disposition-live/08a_truth_before.json",
            "--out", sys.argv[1]]
sys.path.insert(0, ".")
import tools.plan_timing.__main__ as M
pr = cProfile.Profile(); pr.enable(); M.main(sys.argv[1:]); pr.disable()
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats("cumulative")
st.print_callers("obb_separation"); st.print_callers("segment_object_distance"); st.print_callers(r"\(clearances\)")
st.print_callers("hand_frames")
print(s.getvalue())
