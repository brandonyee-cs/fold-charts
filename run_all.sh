#!/bin/sh
# Fresh end-to-end run of every experiment into $FOLD_OUT (default out_fresh), from the reference tables in data/.
# Usage: sh run_all.sh [parallel jobs]   (reference tables: python3 scripts/make_reference.py <problem>)
export FOLD_OUT=${FOLD_OUT:-out_fresh}
P=${1:-10}
mkdir -p $FOLD_OUT/logs
L=$FOLD_OUT/logs
cat > $FOLD_OUT/jobs.txt <<JOBS
python3 scripts/run_1d.py bratu1d chart 0 > $L/bratu1d_chart_0.log 2>&1 && python3 scripts/run_1d.py bratu1d pin 0 > $L/bratu1d_pin_0.log 2>&1 && python3 scripts/lower_bound.py 0 > $L/lower.log 2>&1 && python3 scripts/polish_more.py 40000 > $L/polish_more.log 2>&1
python3 scripts/run_1d.py bratu1d chart 1 > $L/bratu1d_chart_1.log 2>&1 && python3 scripts/run_1d.py bratu1d pin 1 > $L/bratu1d_pin_1.log 2>&1
python3 scripts/run_1d.py bratu1d chart 2 > $L/bratu1d_chart_2.log 2>&1 && python3 scripts/run_1d.py bratu1d pin 2 > $L/bratu1d_pin_2.log 2>&1
python3 scripts/run_1d.py bratu1d reptile 0 > $L/bratu1d_reptile_0.log 2>&1
python3 scripts/run_1d.py jh chart 0 > $L/jh_chart_0.log 2>&1 && JH_EVEN=0 python3 scripts/run_1d.py jh chart 0 > $L/jh_noeven_0.log 2>&1
python3 scripts/run_1d.py jh chart 1 > $L/jh_chart_1.log 2>&1 && JH_EVEN=0 python3 scripts/run_1d.py jh chart 1 > $L/jh_noeven_1.log 2>&1
python3 scripts/run_1d.py jh chart 2 > $L/jh_chart_2.log 2>&1
python3 scripts/run_1d.py jh pin 0 > $L/jh_pin_0.log 2>&1
python3 scripts/run_1d.py jh reptile 0 > $L/jh_reptile_0.log 2>&1
python3 scripts/run_1d.py gelfand chart 0 > $L/gelfand_chart_0.log 2>&1
python3 scripts/run_1d.py gelfand chart 1 > $L/gelfand_chart_1.log 2>&1
python3 scripts/run_1d.py gelfand chart 2 > $L/gelfand_chart_2.log 2>&1
python3 scripts/run_2d.py chart 0 > $L/bratu2d_chart_0.log 2>&1
python3 scripts/run_2d.py chart 1 > $L/bratu2d_chart_1.log 2>&1
python3 scripts/run_2d.py chart 2 > $L/bratu2d_chart_2.log 2>&1
python3 scripts/run_2d.py pin 0 > $L/bratu2d_pin_0.log 2>&1
python3 scripts/run_2d.py reptile 0 > $L/bratu2d_reptile_0.log 2>&1
python3 scripts/theory_check.py > $L/theory.log 2>&1
python3 scripts/lower_bound_chart.py > $L/lower_chart.log 2>&1
python3 scripts/ablate_curriculum.py 0 > $L/ablate_0.log 2>&1
python3 scripts/ablate_curriculum.py 1 > $L/ablate_1.log 2>&1
python3 scripts/ablate_curriculum.py 2 > $L/ablate_2.log 2>&1
JOBS
xargs -P $P -I{} sh -c "{}" < $FOLD_OUT/jobs.txt
# second wave: baselines that reuse outputs of the first
cat > $FOLD_OUT/jobs2.txt <<JOBS
# per-task baselines under both weightings of the data misfit (ADAPT_W), then keep the better one per method
ADAPT_W=unweighted python3 scripts/run_1d.py bratu1d adapt 0 > $L/bratu1d_adapt_unw.log 2>&1 && ADAPT_W=unweighted python3 scripts/run_1d.py bratu1d mad 0 > $L/bratu1d_mad_unw.log 2>&1
ADAPT_W=weighted python3 scripts/run_1d.py bratu1d adapt 0 > $L/bratu1d_adapt_w.log 2>&1 && ADAPT_W=weighted python3 scripts/run_1d.py bratu1d mad 0 > $L/bratu1d_mad_w.log 2>&1
ADAPT_W=unweighted python3 scripts/run_1d.py jh adapt 0 > $L/jh_adapt_unw.log 2>&1 && ADAPT_W=unweighted python3 scripts/run_1d.py jh mad 0 > $L/jh_mad_unw.log 2>&1
ADAPT_W=weighted python3 scripts/run_1d.py jh adapt 0 > $L/jh_adapt_w.log 2>&1 && ADAPT_W=weighted python3 scripts/run_1d.py jh mad 0 > $L/jh_mad_w.log 2>&1
ADAPT_W=unweighted30k ADAPT_STEPS=30000 ADAPT_ONLY=reptile python3 scripts/run_1d.py jh adapt 0 > $L/jh_adapt_unw30k_rep.log 2>&1
ADAPT_W=unweighted30kscr ADAPT_STEPS=30000 ADAPT_KS=5,20 python3 scripts/run_1d.py jh adapt 0 > $L/jh_adapt_unw30k_scr.log 2>&1
ADAPT_W=unweighted python3 scripts/run_2d.py adapt_long 0 > $L/bratu2d_adapt_long_unw.log 2>&1
ADAPT_W=weighted python3 scripts/run_2d.py adapt_long 0 > $L/bratu2d_adapt_long_w.log 2>&1
python3 scripts/sigma_sweep.py > $L/sigma_sweep.log 2>&1
python3 scripts/norm_chart.py 0 > $L/nchart_0.log 2>&1
python3 scripts/neural_continuation.py > $L/ncont.log 2>&1
JOBS
xargs -P $P -I{} sh -c "{}" < $FOLD_OUT/jobs2.txt
python3 scripts/select_weighting.py bratu1d > $L/select_bratu1d.log 2>&1
python3 scripts/merge_jh_long.py > $L/merge_jh.log 2>&1
python3 scripts/select_weighting_2d.py > $L/select_bratu2d.log 2>&1
python3 scripts/weighting_table.py > $L/weighting_table.log 2>&1
# evaluations (frozen evaluation code)
for sd in 0 1 2; do
  python3 scripts/run_1d.py bratu1d evaluate $sd > $L/eval_bratu1d_$sd.log 2>&1
  python3 scripts/run_1d.py jh evaluate $sd > $L/eval_jh_$sd.log 2>&1
  python3 scripts/run_1d.py gelfand evaluate $sd > $L/eval_gelfand_$sd.log 2>&1
  python3 scripts/gelfand_slice.py $sd > $L/eval_gelfand_slice_$sd.log 2>&1
  python3 scripts/run_2d.py evaluate $sd > $L/eval_bratu2d_$sd.log 2>&1
done
for sd in 0 1; do FOLD_JH=noeven python3 scripts/eval_noeven.py $sd > $L/eval_jh_noeven_$sd.log 2>&1; done
python3 scripts/chart_diagnostic.py > $L/diagnostic.log 2>&1
echo ALL_DONE > $FOLD_OUT/DONE
