"""STACK2 pilot (PRE-REGISTERED, written before any run): signal-routed stacking with prototype-compressed LLM experts,
evaluated on the GLBench supervised benchmark against the best published result per dataset (GLBench Table 4).
Experts (each trained on TRAIN, early-stopped on VAL):
  E1 GCN[bge] | E2 GCN[best single LLM layer, chosen on val] | E3 GCN[PROTO] | E4 MLP[PROTO, S, Lab] | E5 MLP[S] (structure)
  | E6 label propagation (train labels)
PROTO = cos similarity to class prototypes for every (embedding source x hop 0..2), fold-masked on train (protofeat.py).
OURS = multinomial LR on VAL over experts' log-probs, 5-fold cross-fitted on val for model selection of C; refit on all val.
GLBench best acc: Cora 82.11, Citeseer 73.04, Pubmed 84.28, WikiCS 82.40, Reddit 67.19, Instagram 67.62.
FAIR variant (added before its run, after noticing that the meta-learner above is FIT ON VAL LABELS, i.e. uses
  500 extra labels on Cora where experts see 140): FAIR=1 trains every expert 5 times on 4/5 of TRAIN (early-stopped on
  val), meta-learner fit on TRAIN out-of-fold predictions only, val used only to choose C (same label budget as baselines).
PRE-REGISTERED criterion: (a) OURS > GLBench best on >= 4 of the datasets run; (b) OURS >= best single expert - 0.3 on all.
ADDENDUM (28/11, written BEFORE the official-split FAIR run): FAIR adds E7 MLP[text,S,Lab] (full LLM text + structure +
  fold-masked label features), because the single-model run showed stance prefers full text and bot prefers PROTO.
  Runs on cresci15_off, mgtab_bot_off0-4, mgtab_stance_off0-4, 2 seeds each.
  PRE-REGISTERED criterion (official splits, mean over 5 splits): OURS-FAIR > reproduced RGT on all three
  (Cresci-15 98.03, bot 89.65, stance 85.02) AND OURS-FAIR >= best single expert - 0.3 on all three.
  Secondary (reported, not required): vs published RGT 98.6 / 92.12 / 87.78.
ADDENDUM 2 (28/11 ~15:30, written BEFORE the run): same FAIR config on the 5 other datasets.
  Instagram, Reddit: GLBench official split, 3 seeds. BotSim-24, fox8-23, TwiUSD-Biden: 60/20/20 stratified random
  splits s=0..4 (prep_rand_splits.py), 2 seeds each.
  PRE-REGISTERED criterion: (1) OURS-FAIR >= best single expert - 0.3 on all 5; (2) OURS-FAIR > E1 GCN[bge] (standard
  LLM-as-enhancer GNN) on all 5; (3) Instagram/Reddit: OURS-FAIR > GLBench best (67.62 / 67.19).
ADDENDUM 3 (28/11 ~19:40, written BEFORE the run): val-based fallback, applied identically on all 8 datasets.
  OURS-FAIR+FB = OURS-FAIR stacking if its val acc >= the best expert's val acc, else that best expert (experts = the
  OOF E-models fed to the stacker). Val labels are used only for this choice (model selection), as for baselines.
  PRE-REGISTERED criterion: OURS-FAIR+FB >= best single expert - 0.3 on all 8 datasets (Cresci-15, MGTAB bot, stance,
  Fox8, BotSim, TwiUSD, Instagram, Reddit), and > reproduced RGT on Cresci-15 / MGTAB bot / stance.
ADDENDUM 4 (29/11 ~01:40, written BEFORE the run): two gap pilots, each an ablation inside ONE run (same seeds/experts).
  G1 DIR=1 (directed graphs only: Cresci-15, MGTAB): adds PROTO propagated separately along out- and in-edges (hops 1,2 each,
  fold-masked like PROTO) and expert E8 MLP[PROTO,PROTOdir,S,Lab]. Reports OURS-FAIR+FB with E1-E7 (as before) and
  OURS-DIR+FB with E1-E8 (fallback over all experts). Pilot runs: cresci15_off, mgtab_stance_off0-1, mgtab_bot_off0, 2 seeds.
  PRE-REGISTERED go criterion G1: OURS-DIR+FB - OURS-FAIR+FB >= +0.2 (mean) on >= 2 of {Cresci, stance, bot} and never < -0.3.
  G2 (Instagram): same FAIR config + LLM hidden-layer caches (qwen7b, llama3b) as extra PROTO sources, 3 seeds.
  PRE-REGISTERED go criterion G2: OURS-FAIR+FB with caches > GLBench best 67.62 AND >= OURS-FAIR+FB without caches (66.78) - 0.3.
ADDENDUM 5 (29/11 ~02:00, written BEFORE the run; G3 = label scarcity): LOWLAB=f keeps a stratified fraction f of the
  official TRAIN nodes (np.sort(tr), train_test_split(train_size=f, stratify, random_state=0)); val/test unchanged.
  repro_official.py gets the same LOWLAB subsample (identical node set) for the reproduced RGT (official protocol).
  Pilot: f in {0.05, 0.01} on cresci15_off, mgtab_stance_off0, mgtab_bot_off0; OURS 2 seeds, RGT seed 0 only (split 0).
  PRE-REGISTERED go criterion G3: at f=0.05 AND f=0.01, OURS-FAIR+FB - RGT >= +1.0 on >= 2 of 3 datasets, and the margin
  at f=0.01 is larger than at full labels (Cresci +0.13, stance split0 vs RGT split0, bot split0 vs RGT split0) on >= 2 of 3.
ADDENDUM 6 (29/11 ~09:30, written BEFORE the run; G5 = graph-aware residual correction): CS=1 applies Correct & Smooth
  (Huang et al. ICLR'21) to the OURS-FAIR stacking probabilities: correct = propagate train residuals (Y - P) with
  a1 in {.5,.8}, smooth = propagate (train nodes clamped to their labels) with a2 in {.5,.8}, 30 iterations, row-normalised
  adjacency; (a1,a2) chosen on val. OURS-CS+FB = argmax-val among {stack, stack+C&S, best expert} (ties -> stack).
  Pilot: split 0 / seed-split 0 of all 8 datasets, 2 seeds (Instagram/Reddit 3).
  PRE-REGISTERED go criterion G5: OURS-CS+FB - OURS-FAIR+FB >= +0.2 on >= 4 of 8 datasets and never < -0.3.
ADDENDUM 7 (29/11 ~09:30, written BEFORE the run, AFTER seeing the 1% split-0 result of ADDENDUM 5): G4 = confirmation of
  the very-low-label effect on UNSEEN cells only: Cresci-15 f=0.02; MGTAB stance and bot splits 1,2 at f=0.01 and f=0.02.
  OURS 2 seeds; RGT (official code, official protocol) 1 run per split for MGTAB (seed = split), seeds 0-2 for Cresci.
  PRE-REGISTERED go criterion G4: mean (OURS-FAIR+FB - RGT) over the unseen cells >= +2.0 on >= 2 of 3 datasets,
  and >= -0.3 on the third.
ADDENDUM 8 (30/11, written BEFORE the run): G6 = relation-aware PROTO for MGTAB. Our MGTAB graph used only the
  follower+friend edges (720,695); the official MGTAB has 1,700,108 edges of 7 relation types (followers, friends, mention,
  reply, quoted, URL, hashtag) that RGT uses. REL=1 (MGTAB only) adds PRR = fold-masked PROTO propagated separately along
  each of the 7 relation adjacencies (symmetrised, row-normalised, hops 1-2), expert E8 MLP[PROTO,PRR,S,Lab] and expert
  E9 GCN[bge] on the union of all 7 relations. OURS-REL+FB = same stacking + val fallback over E1-E9. Same run, same seeds.
  Pilot: mgtab_stance_off0, off1 and mgtab_bot_off0, off1, 2 seeds, full labels.
  PRE-REGISTERED go criterion G6: mean (OURS-REL+FB - OURS-FAIR+FB) >= +0.5 on stance AND >= -0.3 on bot.
  If go: confirm on all 5 splits (off0-4) and compare with published RGT (stance 87.78, bot 92.12).
ADDENDUM 9 (30/11 ~12:50, written BEFORE the run, AFTER seeing the G6 pilot on splits 0-1: stance +1.72/+1.87,
  bot +0.05/-0.25 -> G6 go). Confirmation on the UNSEEN splits mgtab_stance_off2-4 and mgtab_bot_off2-4, same code
  (FAIR=1 REL=1), 2 seeds. PRE-REGISTERED confirmation criterion G6c: on splits 2-4, mean (OURS-REL+FB - OURS-FAIR+FB)
  >= +0.5 on stance AND >= -0.3 on bot. Reported (not part of go): 5-split mean OURS-REL+FB vs RGT reproduced
  (stance 85.02, bot 89.65) and RGT published (stance 87.78, bot 92.12).
ADDENDUM 10 (30/11 ~15:30, written BEFORE the run): G7 = heterophily-aware ego/neighbour-separated expert. EGO=1 adds,
  per embedding source (bge + LLM layer caches), PCA-128 (unsupervised, all nodes) X0 and its mean-neighbour hops
  Dn X0, Dn^2 X0 kept as SEPARATE blocks (no mixing, as in H2GCN/SIGN); experts E10 MLP[EGO,S,Lab] and
  E11 MLP[EGO,PROTO,S,Lab]. OURS-EGO+FB = same stacking + val fallback over E1-E7,E10,E11. Same run, same seeds.
  Runs: instagram with caches qwen7b+llama3b (3 seeds), reddit without caches (2 seeds).
  PRE-REGISTERED go criterion G7: Instagram OURS-EGO+FB > 67.62 (GLBench best, ENGINE) AND >= OURS-FAIR+FB of the same
  run; Reddit OURS-EGO+FB >= OURS-FAIR+FB - 0.3. If go: run EGO=1 on the other 6 datasets (must stay >= FAIR+FB - 0.3).
ADDENDUM 11 (30/11 ~18:30, written BEFORE the run): G8 = INDUCED relations (generalising G6 to graphs without
  relation types). IREL=1 splits the edges of the base undirected graph into 3 equal-size groups by the cosine similarity
  of the two endpoints' bge text embeddings (tertiles: dissimilar / neutral / similar; label-free), then uses the same
  PRR (per-relation fold-masked PROTO, hops 1-2) and expert E8 MLP[PROTO,PRR,S,Lab]; no E9 (its graph = base graph).
  OURS-REL+FB = stacking + val fallback over E1-E8. Same run, same seeds.
  Runs: instagram with caches qwen7b+llama3b (3 seeds), reddit (2 seeds), cresci15_off (2 seeds).
  PRE-REGISTERED go criterion G8: Instagram OURS-REL+FB > 67.62 AND >= OURS-FAIR+FB of the same run; on Reddit and Cresci
  OURS-REL+FB >= OURS-FAIR+FB - 0.3; AND mean gain over the 3 datasets >= +0.3.
  If go: run IREL=1 on Fox8, BotSim, TwiUSD and confirm.
ADDENDUM 12 (30/11 ~20:20, written BEFORE the run): G6a ablation = where does the G6 gain come from? UREL=1 (with REL=1)
  replaces the 7 per-relation adjacencies by ONE union adjacency for PRR (same E8, same E9, same stacking). Runs:
  mgtab_stance_off0, off1 (2 seeds). Pre-registered reading: if OURS-REL+FB(per-relation, G6 log) - OURS-REL+FB(union)
  >= +0.5 on stance, the per-relation decomposition is a contribution; if < +0.5, the gain is from the extra edges
  (data, not method) and the paper must say so.
ADDENDUM 13 (30/11 ~21:15, written BEFORE the run, AFTER seeing G6a on stance splits 0-1: +0.05 / +1.18): G6a-c =
  confirmation of the decomposition effect on UNSEEN splits. UREL=1 on mgtab_stance_off2-4 (and, reported only,
  mgtab_bot_off2-4), 2 seeds. Per-relation numbers come from the G6c log (same code, same seeds).
  PRE-REGISTERED criterion G6a-c: mean over stance splits 2-4 of OURS-REL+FB(per-relation) - OURS-REL+FB(union) >= +0.5.
  If it fails, the paper attributes the MGTAB gain to using all relation edges (+ prototype stacking), not to decomposition.
ADDENDUM 14 (01/12 ~01:40, written BEFORE the run): G9 = add a multi-relational expert. BRG=1 adds E12 BotRGCN with the
  official MGTAB-repo architecture (verbatim class from social3/repro_official.py: h=256, dropout .3, AdamW lr 1e-3, wd 5e-3
  Cresci / 5e-4 MGTAB, 200 epochs, model selection on val every 5 epochs) on the OFFICIAL raw features
  (Cresci: cat+num+des+tweets, 2 relations; MGTAB: features.pt, all 7 relations), trained out-of-fold like every expert.
  OURS-BRG+FB = stacking + val fallback over all experts of the run (E1-E7, + E8/E9 when REL=1, + E12).
  Runs: cresci15_off (2 seeds); mgtab_stance_off0, off1, mgtab_bot_off0, off1 with REL=1 (2 seeds).
  PRE-REGISTERED go criterion G9: Cresci OURS-BRG+FB >= OURS-FAIR+FB (same run) + 0.3; AND on MGTAB (mean of the 2 splits)
  OURS-BRG+FB >= OURS-REL+FB - 0.3 for stance and for bot. If go: confirm on MGTAB splits 2-4 (same criterion), then
  build the final 8-dataset table. If no-go: G10 (low-label REL on MGTAB).
ADDENDUM 15 (01/12 ~05:10, written BEFORE the run): G9 result = PASS (Cresci BRG+FB 98.53 vs FAIR+FB 98.11 = +0.42;
  MGTAB mean(off0,off1) BRG+FB - REL+FB: stance +0.10, bot +0.05). G9c = confirmation on the UNSEEN MGTAB splits 2,3,4
  (stance and bot, REL=1 BRG=1, 2 seeds), identical code. PRE-REGISTERED criterion G9c: mean over splits 2-4 of
  OURS-BRG+FB - OURS-REL+FB >= -0.3 for stance AND for bot (non-inferiority, so BRG can be the single final config on all
  datasets). If pass: final config = REL(MGTAB)+BRG(Twitter bot datasets). If fail: final config keeps REL without BRG on
  MGTAB and BRG is reported as a Cresci-only gain.
ADDENDUM 16 (01/12 ~10:15, written BEFORE any ENS number is computed): G9c result = PASS (stance +0.13, bot +0.13).
  G11 = replace "stack + val fallback" by Caruana ensemble selection (ens_select.py, offline on SAVEP predictions):
  greedy forward selection WITH replacement, 30 rounds, start empty, each round add the candidate whose addition gives the
  highest val accuracy of the averaged probabilities (ties -> lower val NLL); output = that average.
  Candidates = every expert E* of the run (fold-mean probs) + the train-only stack of the run (BRG > REL > FAIR).
  Baseline = the matching +FB of the same saved predictions. Data: Instagram (3 seeds, saved 29/11), Cresci-15 BRG
  (rerun with SAVEP, 2 seeds), and as safety every other saved file (Reddit, Fox8 s0, BotSim s0, TwiUSD s0, MGTAB low-label,
  Cresci 2%). PRE-REGISTERED criterion G11: (a) safety: per file group (dataset x label rate, seed mean)
  OURS-ENS >= +FB - 0.3 everywhere; AND (b) closes at least one gap: Instagram OURS-ENS >= 67.62 OR Cresci OURS-ENS >= 98.6.
  If pass: confirm on full-label MGTAB splits (SAVEP rerun) before adopting. If fail: keep +FB, report the gaps honestly.
ADDENDUM 17 (01/12 ~11:20, written BEFORE the run): G11 result = FAIL (Cresci -0.51, MGTAB bot low-label -0.34/-0.54).
  G12 = zero-shot LLM prior as a new signal source (LLM-as-predictor, no labels): llmstack/prior_mlx.py asks
  Llama-3.2-3B-Instruct (4-bit, local) whether a node text is label_name[1] rather than label_name[0]; q = logit(Yes)-logit(No).
  PRIOR=<npy list>: features PRF = [z(q), Dn z(q), Dn^2 z(q)] (z = standardise over all nodes, no labels).
  New expert E13 MLP[PROTO,PRIOR,S,Lab] (OOF like every expert); OURS-PRI+FB = stacking + val fallback over all experts.
  Run: instagram, FAIR=1, caches qwen7b+llama3b recomputed with the same cache_mlx.py (default maxtok 96), 3 seeds.
  PRE-REGISTERED criterion G12: Instagram OURS-PRI+FB >= 67.62 (GLBench best, ENGINE) AND >= OURS-FAIR+FB (same run) - 0.3.
  If pass: safety check G12c on Reddit (prior computed the same way) before adopting. If fail: Instagram reported as a loss.
ADDENDUM 18 (01/12 ~15:20, written BEFORE the run): G12 result = FAIL (Instagram OURS-PRI+FB 67.09 < 67.62; E13 67.40).
  G13 = add the node features shipped with the GLBench .pt file (d.x, 4096-d, unused so far; train-LR val 62.5% -> no label
  leak) as one more embedding source (file <ds>_glbx_layers.pt, shape [1,N,4096]): it enters PROTO like the LLM layer caches.
  Run: instagram, FAIR=1, caches qwen7b+llama3b+glbx, PRIOR as in G12, 3 seeds. Same code otherwise.
  PRE-REGISTERED criterion G13: Instagram OURS-PRI+FB >= 67.62 AND >= G12 OURS-PRI+FB (67.09) - 0.3.
  If pass: safety G13c on Reddit (glbx source, 2 seeds, no prior): OURS-FAIR+FB >= 71.23 - 0.3. If fail: stop Instagram.
ADDENDUM 19 (01/12 ~16:05, written BEFORE the run): G13 result = FAIL (Instagram OURS-PRI+FB 67.07 < 67.62).
  G14 = one round of self-training on unlabeled nodes (transductive, no val/test labels). SELF=1: take the run's final
  prediction (OURS-PRI+FB if PRIOR else OURS-FAIR+FB); among nodes outside train and val pick n = 2|train| most confident
  nodes, per class in the train class ratio; their argmax = pseudo-labels. New experts trained OOF on (train fold + pseudo):
  E14 GCN[PROTO]+ST and E15 MLP[PROTO,(PRIOR,)S,Lab]+ST. OURS-ST+FB = stacking + val fallback over all experts of the run.
  Note: pseudo-labels come from a model that used all train labels, so E14/E15 OOF on train is slightly optimistic; the
  val fallback guards against it. Run: instagram, same config as G13, 3 seeds.
  PRE-REGISTERED criterion G14: Instagram OURS-ST+FB >= 67.62 AND >= OURS-PRI+FB (same run) - 0.3.
  If pass: safety G14c on Reddit and Cresci-15 (SELF=1, 2 seeds): OURS-ST+FB >= the run's own +FB - 0.3. If fail: stop Instagram.
ADDENDUM 20 (01/12 evening, written BEFORE the run; DOAN-4 Hướng 2 merged into Hướng A): label-budget selection.
  SELIDX=<file.npy> replaces the train set by a facility-location selection (fl_idx.py = al_select.py FL, label-free,
  coverage subsample seed 0) of EXACTLY the LOWLAB size (Cresci 2% = 74, MGTAB 1% = 71, 2% = 142); SELTAG names the
  SAVEP file. Same code otherwise: FAIR=1, 2 seeds, the 9 G4 cells (Cresci 2%; MGTAB stance/bot 1%/2% on splits 1, 2).
  Reference = the G4 OURS-FAIR+FB numbers (stratified random subset, which even uses the labels to stratify).
  PRE-REGISTERED criterion G16: mean over the 9 cells of (FL - random) >= +1.0 on OURS-FAIR+FB, AND every dataset mean
  (Cresci, stance, bot) >= -0.5. Reported, not part of the criterion: the gap to reproduced RGT from G4 (RGT on the
  random subset; RGT on the FL subset is NOT run, so a system-level claim must say so).
ADDENDUM 21 (01/12 ~21:35, written BEFORE the run, AFTER seeing G16 where FL helped stance on 4/4 cells, post hoc):
  G17 = confirm FL selection for MGTAB STANCE ONLY on the UNSEEN splits mgtab_stance_off3 and off4, budgets 1% (71) and
  2% (142). Both arms run now with identical code (FAIR=1, 2 seeds): random = LOWLAB stratified subset, FL = SELIDX
  from fl_idx.py (unchanged). PRE-REGISTERED criterion G17: mean over the 4 cells of (FL - random) on OURS-FAIR+FB
  >= +1.0 AND FL > random in >= 3 of 4 cells. Scope of any claim if it passes: MGTAB stance at 1-2% labels only
  (bot and Cresci did not benefit in G16).
ADDENDUM 22 (02/12 morning, written BEFORE the run; after G18 PASS on MGTAB stance): G19 = does the stance result
  transfer to a SECOND stance graph? TwiUSD-Biden (binary stance, N=5531, 60/20/20 stratified splits s0-s4, majority
  class ~75%). Budgets 1% and 2% of train (LOWLAB size, about 33 and 66 labels). Both arms, same code, FAIR=1, 2 seeds,
  all 5 splits: random = LOWLAB stratified subset; FL = SELIDX from fl_idx.py (unchanged). 10 cells.
  PRE-REGISTERED criterion G19 (OURS-FAIR+FB test accuracy): mean over the 10 cells of (FL - random) >= +1.0 AND
  FL > random in >= 7 of 10 cells. Reported, not part of the criterion: the same deltas in macro-F1 (computed from the
  SAVEP predictions), because accuracy is weak with a 75% majority class. Note: split s0 was used in the al_select pilot
  (LR evaluator only), s1-s4 are unseen. If G19 fails, the claim stays limited to MGTAB stance.
ADDENDUM 23 (02/12 ~11:00, written BEFORE the run; after G19 FAIL on TwiUSD): G20 = label-budget selection on the
  standard selection benchmarks Cora and Citeseer (GLBench split, bge text). The 140/120 official train nodes are too
  few to select from, so mk_sel_cite.py builds, for resplits r = 0, 1, 2, a pool / test halving of the non-val nodes
  (val unchanged); TEIDX=<file> replaces the test set. Arms, all exactly B = 5 or 20 labels per class from the pool:
  RAND (class-stratified random, uses labels), FP (FeatProp), FL (facility location, unchanged al_select.fl).
  OURS-FAIR+FB, FAIR=1, 2 seeds. 12 cells (2 datasets x 2 budgets x 3 resplits).
  PRE-REGISTERED criterion G20 (both metrics primary this time, lesson from G19): mean over the 12 cells of (FL - RAND)
  >= +1.0 in test accuracy AND >= +1.0 in macro-F1, AND FL > RAND in accuracy in >= 9 of 12 cells.
  Reported, not part of the criterion: FL - FP (FeatProp, a published selection baseline) in both metrics.
ADDENDUM 24 (02/12 ~12:15, written BEFORE the run; after G20 where FL ~ FeatProp): G21 = is the G18 interaction
  (selection helps OURS but not RGT) specific to FL, or true for a published selector? FeatProp sets (fp_idx.py, same
  budget 71 / 142) on MGTAB stance splits 1-4, 1% and 2%; OURS-FAIR+FB (FAIR=1, 2 seeds) and RGT official on the SAME
  FP sets. Random references = G16/G17 (OURS) and G4 (RGT, splits 1-2 only).
  PRE-REGISTERED criteria: G21a: mean over 8 cells of (OURS-FP - OURS-random) >= +1.0 AND >= 6/8 cells positive.
  G21b: mean over 8 cells of (OURS-FP - RGT-FP) >= +1.0 AND OURS ahead in >= 6/8 cells.
  Reported: RGT-FP - RGT-random on splits 1-2; OURS-FP vs OURS-FL. Macro-F1 reported for every arm.
ADDENDUM 25 (02/12 ~evening, written BEFORE any of these tests/runs; direction A hardening, no new method):
  G22 significance (sig_test.py, offline). (a) MGTAB stance / bot, final config (BRG+FB), per-split means over 2 seeds,
  splits off0-4: paired t-test (two-sided) vs reproduced RGT on the same 5 splits, and one-sample t-test vs the published
  RGT mean (87.78 / 92.12; published std unknown, so this treats the published mean as fixed). Claim "significantly better"
  only if p < 0.05. Wilcoxon reported too (with n=5 it cannot go below p=0.0625, so it is not the decision test).
  (b) Cresci-15, Reddit, Instagram (single official split): 95% bootstrap CI (2000 resamples of test nodes, seed-averaged
  OURS probabilities from SAVEP files); if the published best lies inside the CI the row is reported as a tie.
  (c) Low-label: G18 + G21b cells (OURS - RGT on the same selected sets, 16 cells): paired t-test over cells.
  G23 baselines (baselines.py) on Fox8, BotSim, TwiUSD-Biden, same 5 splits, 2 seeds: MLP, GCN, GraphSAGE, GAT, each
  tuned on val over input {bge, [bge, S]} x dropout {.3, .5} x lr {1e-2, 3e-3} (hidden 128, wd 5e-4, early stop on val).
  PRE-REGISTERED criterion G23: OURS-FAIR+FB >= best tuned baseline - 0.3 on all three datasets, AND on TwiUSD OURS >
  best tuned baseline with paired t-test over the 5 splits p < 0.05. Fox8 / BotSim are reported as saturated (99%+).
ADDENDUM 26 (02/12 ~23:00, written BEFORE the run; after G22 where OURS vs PUBLISHED RGT was not significant with 5
  splits): G24 = 5 more official-style MGTAB splits off5-off9 (sklearn shuffle(random_state=s), 70/20/10, exactly as
  prep_official_splits.py), final config unchanged (FAIR=1 REL=1 BRG=1, 2 seeds), stance and bot. No change to the method.
  PRE-REGISTERED criterion G24 (per task): one-sample t-test (two-sided) of the 10 per-split means (off0-9) against the
  published RGT mean (stance 87.78, bot 92.12); claim "significantly above published RGT" only if p < 0.05.
  Also reported: the 5 new splits alone, and the 10-split mean. RGT is not re-run (its reproduced gap is already significant).
  ADDENDUM 26a (02/12 23:12, BEFORE any G24 result exists; only stance_off5 is running): time limit (user leaves 03/12
  04:00), so the order changes to stance off5-9 first, then bot off5 (bot off6-9 not run). Criterion G24 for stance is
  unchanged (10 splits). For bot only 6 splits will exist: reported as a one-sample t-test on 6 splits, marked as reduced
  (not the pre-registered 10), and it cannot be used for a "significant" claim.
ADDENDUM 27 (03/12, written BEFORE the run): G25 = LLM ablation (does the LLM side of LLM+GNN contribute?). ABL=1 adds,
  inside the same FAIR run (same folds / seeds), structure-only experts A1 GCN[S], A2 MLP[S,Lab] and bge-only PROTO experts
  A3 GCN[PROTO-bge], A4 MLP[PROTO-bge,S,Lab]; three NESTED arms, each = train-only stacking + val fallback over its experts:
    arm NOTEXT = {E5 MLP[S], E6 LP, A1, A2}                       (graph + labels only, no language model)
    arm LM     = NOTEXT + {E1 GCN[bge], E7 MLP[text,S,Lab], A3, A4} (small LM text encoder bge-small)
    arm LLM    = LM + {E3 GCN[PROTO-all], E4 MLP[PROTO-all,S,Lab]}  (PROTO over bge + Llama-3.2-3B hidden layers)
  Datasets: Reddit, Instagram, Cora, Citeseer (GLBench split, cache llama3b_layers = 4 layers of Llama-3.2-3B-4bit, mean-pooled,
  96 tokens; Reddit cache computed now with llmstack/cache_mlx.py) and TwiUSD-Biden s0-4 (no raw text kept -> arms NOTEXT, LM only).
  2 seeds. Disclosure: Instagram + Llama/Qwen caches was already seen in G2 (+0.36 for the full stack); the others are unseen.
  PRE-REGISTERED criteria: C1 (language model helps the GNN): mean over the 5 datasets (TwiUSD = mean of 5 splits) of
  LM - NOTEXT >= +1.0 and LM > NOTEXT on >= 4 of 5. C2 (large LLM adds over the small LM): mean over the 4 GLBench datasets of
  LLM - LM >= +0.3 and LLM - LM > -0.5 on every one. Both reported whatever the outcome.
ADDENDUM 28 (04/12 ~00:45, written BEFORE any fine-tuning run; G26 = FINE-TUNED LLM expert, follow-up to C2 = FAIL):
  G25 showed frozen Llama-3B layers add only +0.16 over bge-small. G26 tests whether a FINE-TUNED LLM adds. Expert E16 FT-LLM =
  Qwen2.5-1.5B (default of kaggle/ft_llm_oof.ipynb) + LoRA (r 16, alpha 32, q/k/v/o) + classification head on the node's raw
  text (max 256 tokens), trained on Kaggle GPU with EXACTLY the stack2 folds (StratifiedKFold(5, shuffle, random_state=seed) on
  sorted train nodes; fold ids exported by kaggle/export_ft_data.py and checked here), 2 seeds; epoch chosen on val acc (as for
  every expert). Output = OOF probs on train, mean of 5 fold models elsewhere (same rule as oof()). FTP=<npz> loads it.
  Arms (ABL=1 FTP=...): LMFT = LM + {E16}; LLMFT = LLM + {E16}. Datasets Reddit, Instagram, Cora, Citeseer, 2 seeds.
  Disclosure: G15 partial fine-tune of Qwen-0.5B on Instagram (val only, 1 fold) was weak; nothing else seen.
  PRE-REGISTERED criterion C3: mean over the 4 datasets of LMFT - LM >= +0.3 AND LMFT - LM > -0.5 on every dataset.
  Reported (not required): LLMFT - LLM, E16 alone, OURS vs GLBench best. If a dataset cannot be run in time, C3 is "incomplete".
ADDENDUM 28a (04/12 ~01:05, written BEFORE any real fine-tuning result; only a tiny CPU dry run with an untrained model):
  the dry run showed LMFT - LM = +0.32 on Cora with a USELESS E16 (test 7%): adding any expert can move the stacker (C choice).
  So a control arm is added: LMRND = LM + {R16 random probs (Dirichlet(1), seed 1000+seed, fixed)}. C3 is tightened to:
  mean over the 4 datasets of LMFT - LM >= +0.3 AND mean of LMFT - LMRND >= +0.3 AND LMFT - LM > -0.5 on every dataset.
ADDENDUM 26b (04/12 12:00, written BEFORE the runs): deadline moved to 09/12, so the 4 missing MGTAB bot splits off6-9 of
  ADDENDUM 26 are run now (same code FAIR=1 REL=1 BRG=1, 2 seeds; log appended to ~/doan_work/g24_split.txt). The ORIGINAL
  ADDENDUM 26 criterion then applies to bot: one-sample t over 10 splits vs published RGT 92.12, p < 0.05.
ADDENDUM 29 (04/12 ~12:05, written BEFORE any real G26 result, the Kaggle 1.5B run is not finished/seen): G27 = LLM SIZE
  scaling of the fine-tuned expert E16. Same notebook, same folds, prompt (raw text), max 256 tokens, LoRA r 16, steps rule:
  m in {Qwen2.5-1.5B (fp16), Qwen2.5-3B (fp16), Qwen2.5-7B (QLoRA: base 4-bit NF4, LoRA fp32)}. Disclosure: 7B differs in
  base precision (4-bit), a confound reported with the result. Datasets: Cora, Citeseer, Instagram, Reddit; 7B may run without
  Reddit (GPU quota) -> its criteria then use the 3 other datasets and are labelled "3 datasets".
  PRE-REGISTERED criteria:
  C4a (expert): mean over datasets of E16 test acc(7B) - E16(1.5B) >= +1.0 AND E16(1.5B) <= E16(3B) + 0.3 <= E16(7B) + 0.6
      (i.e. no size step drops by more than 0.3) on >= 3 of 4 datasets (>= 2 of 3 if Reddit is missing).
  C4b (system): mean over datasets of OURS-ABL-LMFT+FB(7B) - OURS-ABL-LMFT+FB(1.5B) >= +0.3 AND OURS-ABL-LMFT+FB(7B) -
      OURS-ABL-LMRND+FB >= +0.3 in mean. If 7B is not run at all, 3B replaces 7B and the result is labelled "reduced (3B)".
  Each size is run through stack2 separately (FTP=<ds>_ft_<tag>.npz) and reported whatever the outcome.
ADDENDUM 29b (05/12, written BEFORE any 3B result: the Kaggle 3B run is still going, no 3B file exists on this machine):
  DECISION RULE for running 7B at all. 7B no longer fits the free Kaggle quota; it would need a paid GPU (1x RTX 5090, ~2-5 USD).
  Run 7B (same protocol as ADDENDUM 29: QLoRA 4-bit, 4 datasets) only if BOTH hold on the 4 datasets:
    D1: mean E16 test acc(3B) - E16(1.5B) >= +0.5   (half of the C4a threshold +1.0 over 1.5B -> 7B)
    D2: mean OURS-ABL-LMFT+FB(3B) - OURS-ABL-LMFT+FB(1.5B) > 0
  Otherwise stop at 3B: G27 is reported as "reduced (3B)" with C4a/C4b on 3B, and the report states this rule and its outcome.
  The rule only decides whether to spend on 7B; it does not change C4a/C4b. Checked by g27_sum.py.
ADDENDUM 30 (06/12 ~21:00, written BEFORE any run of this arm; after seeing G27 7B = C4a/C4b FAIL, so this is a
  POST-HOC follow-up and is reported as such). G28 = LLM INSIDE the GNN (TAPE-style, He et al. ICLR'24: LLM predictions as
  GNN node features) instead of LLM as a separate expert. FTJ=<dir> loads the per-fold E16 models' probs
  <dir>/<ds>_s<seed>_f<f>.npz (P on all N nodes; fold f's model never saw the labels of train fold f; folds = stack2 folds,
  checked). Expert E17 GCN[bge,LLM]: for stack fold f, X_f = [bge, log P_f] standardized, the same GCN/training as E1 on the
  other 4 train folds, predicts fold f; non-train nodes = mean of the 5 fold models (same rule as oof()). No label of a
  predicted node reaches its own features. Control R17 GCN[bge,RND]: identical with P_f replaced by fixed Dirichlet(1) noise.
  Arms: LMFTG = LMFT + {E17}; LMFTGR = LMFT + {R17}; LMG = LM + {E17} (reported). Run: FAIR=1 ABL=1 FTP FTJ, 2 seeds,
  4 datasets x 3 sizes (1.5B, 3B, 7B), via g26_queue.sh (log ~/doan_work/g28_<size>.txt), summary g28_sum.py.
  PRE-REGISTERED criterion C5 (social networks = Instagram, Reddit; mean over the 3 sizes and both datasets):
    mean(LMFTG - LMFT) >= +0.3 AND mean(LMFTG - LMFTGR) >= +0.3 AND, per social dataset, mean over sizes (LMFTG - LMFT) > -0.3.
  Reported whatever the outcome (not required): the same on all 4 datasets, per size, E17 vs E1 GCN[bge] alone.
ADDENDUM 31 (06/12 ~22:30, written BEFORE the run; G28 1.5B/3B logs are seen, no per-node prediction was ever saved or
  looked at). G29 = DESCRIPTIVE analysis by node degree (where in the network does text / the LLM help?). No method change:
  the G28 1.5B command (FAIR=1 ABL=1 FTP FTJ, 2 seeds) is rerun with SAVEP=~/doan_work/g29_savep, which saves every expert and
  arm prediction; it must reproduce the G28 1.5B accuracies (determinism check). deg_sum.py splits TEST nodes by degree in the
  input graph (G['deg']) into fixed bins 0-1 | 2-5 | 6-20 | >20 and reports per bin: node count, accuracy of NOTEXT, LM, LMFT,
  LMFTG arms, E1 GCN[bge], E16 FT-LLM alone, and the gains LM-NOTEXT, LMFT-LM, LMFTG-LMFT (mean over 2 seeds). Bins with fewer
  than 100 test nodes are marked unreliable. Datasets Instagram, Reddit (social, primary), Cora, Citeseer (reported).
  PRE-REGISTERED hypothesis H6 (descriptive, not a claim about the method): on BOTH social datasets the text gain LM-NOTEXT is
  larger in bin 0-1 than in bin >20 (if a bin is unreliable, the lowest/highest reliable bins are compared). Also stated
  before the run: H6b same for LMFT-LM (LLM gain on top of the small LM). Reported whatever the outcome.
ADDENDUM 32 (07/12 ~00:30, written BEFORE the run of deg_fuse.py; G29 per-degree table seen for Instagram ONLY; Reddit,
  Cora, Citeseer per-degree results not printed or looked at). G30 = DEGREE-AWARE stacking, POST-HOC idea from the Instagram
  table (text / LLM / E17 gains differ by degree), reported as such. Offline on the G29 SAVEP files (LLM 1.5B, 2 seeds), no
  expert retrained. Experts = arm LMFTG. Stackers (same LR / C on val / val fallback rule as the arms):
  BASE = Z (must reproduce OURS-ABL-LMFTG+FB); DEG = [Z, Z*1[bin=b] for the 4 G29 degree bins, onehot(bin)];
  control DEGR = DEG with bins randomly permuted over nodes (rng 3000+seed).
  PRE-REGISTERED criterion C6: mean over Instagram + Reddit of DEG - LMFTG >= +0.3 AND mean of DEG - DEGR >= +0.3 AND on
  Reddit (unseen) DEG - LMFTG > 0 AND DEG - LMFTG > -0.5 on each of the 4 datasets. Instagram is disclosed as seen.
  Reported: Cora, Citeseer, per-bin accuracy. Code fixes after the first run (if any) are listed with the result.
ADDENDUM 33 (07/12, written and committed to git BEFORE any embedding is computed or any run is made). G31 = LLM-BASED
  TEXT ENCODER. Question: does an embedding model built on an LLM help where the small encoder bge-small (33M) did, now that
  the LLM sees the same 256 tokens (the frozen-Llama arm of G25 read only 96)? Encoder Qwen/Qwen3-Embedding-0.6B (Qwen3 LLM
  backbone, last-token pooling, L2-normalised, no instruction prefix for documents, max 256 tokens; TwiUSD: mean of the
  description + up to 20 tweets, max 96 tokens each, exactly as its bge file). TEMB=qwen3e06 makes llmfe.load read
  <ds>_qwen3e06.npy instead of the bge text embedding; nothing else changes (same experts, folds, seeds, stacker, fallback).
  Runs: FAIR=1 ABL=1, 2 seeds, on cora, citeseer, instagram, reddit, twiusd_biden_s0..s4 (5 datasets, TwiUSD = mean of 5).
  Arms compared: LM(Qwen3-Emb) vs LM(bge) from G25 (g25_result.txt; reproduced in the same code). NOTEXT is unchanged.
  PRE-REGISTERED criterion C7: mean over the 5 datasets of LM(Qwen3-Emb) - LM(bge) >= +0.3 AND positive on >= 3 of 5 AND
  mean over the 3 social datasets (Instagram, Reddit, TwiUSD) > 0. Reported whatever the outcome: E1 GCN[text] alone with
  each encoder, and the LM(Qwen3-Emb) arm against the GLBench best (Cora 82.11, Citeseer 73.04, Instagram 67.62, Reddit
  67.19). Only 0.6B fits the time budget; a 4B encoder is run afterwards only if time remains and is reported separately.
ADDENDUM 34 (07/12, written and committed to git BEFORE the instruction embeddings are computed and BEFORE any TEMB2 run).
  G32 = KEEP bge AND ADD an LLM-based encoder as one more expert (G31 replaced bge and lost on Instagram/Reddit, won on TwiUSD
  5/5 splits; this design follows from seeing G31, so it is a follow-up on the same test sets, not an independent test).
  TEMB2=qwen3e06,qwen3e06i adds, per tag, E18 GCN[tag] (same GCN/training as E1, input = that embedding) and arm
  LM+tag = LM + {E18 GCN[tag]}; arm LM+RND = LM + {R18 Dirichlet random} is the noise control. qwen3e06 = G31 file (no
  instruction); qwen3e06i = Qwen3-Embedding-0.6B with the task instruction (embed_qwen3.py INST=1, label names taken from the
  dataset label_name / stance column, +40 tokens so node text keeps its budget). Runs: FAIR=1 ABL=1, 2 seeds, cora, citeseer,
  instagram, reddit, twiusd_biden_s0..s4 (5 datasets, TwiUSD = mean of 5). Everything else unchanged.
  PRE-REGISTERED, evaluated separately for each tag t:
  C8(t) (method): mean over the 5 datasets of OURS-ABL-LM+t+FB - OURS-ABL-LM+FB >= +0.3 AND mean of OURS-ABL-LM+t+FB -
      OURS-ABL-LM+RND+FB >= +0.3 AND no dataset below -0.5 vs LM.
  H8(t) (TwiUSD, motivated by G31, so weaker evidence): OURS-ABL-LM+t+FB - OURS-ABL-LM+FB > 0 on >= 4 of 5 splits AND mean >= +0.3.
  Reported whatever the outcome: E18 alone per tag, instruction vs no instruction (E18 and arm), the LM+RND control.
ADDENDUM 35 (08/12/2026 02:12, written BEFORE any of these runs; answers the external review of the report, no method change).
  G33a (descriptive) edge homophily h_edge = share of undirected edges whose endpoints have the same label, all labels,
  on every dataset of the report (Cresci-15 off, Fox8, BotSim, TwiUSD-Biden, Instagram, Reddit, Cora, Citeseer).
  G33b (descriptive) Reddit degree-only: LR on [log(1+deg)] and LR on the 5 role features, trained on TRAIN, C on val;
  reported next to majority class and OURS (71.25). Question: how much of the Reddit label is explained by degree alone.
  G33c C&S baseline (cs_baseline.py): Correct & Smooth (Huang et al. 2021) on a base MLP[bge, S] (Cresci: [features, S]),
  MLP tuned on val like baselines.py (dropout .3/.5 x lr 1e-2/3e-3), then correct (train residuals) + smooth (train labels
  clamped) with alpha1, alpha2 in {.5, .8, .9} chosen on val, 50 iterations, row-normalised adjacency. Same splits, 2 seeds
  (Instagram 3). It uses the same neighbour-label signal as our E6/Lab features, so it is the fair label-aware baseline.
  PRE-REGISTERED reading: OURS is reported as "better than a label-aware baseline" only where OURS - C&S >= +0.3 AND
  (multi-split sets) paired t-test p < 0.05; "ngang" where |diff| < 0.3 or not significant; "kém hơn" where C&S - OURS >= 0.3.
  No criterion is changed after seeing the result; whatever comes out goes into Bảng 4.2 / section 4.4.
  G33d Fox8 phrase filter: rebuild the Fox8 bge embedding after DROPPING every tweet that matches the self-revealing regex
  (as an ai|language model|i'm sorry|i am sorry|i cannot|i can't (fulfill|provide|comply)|openai|chatgpt), case-insensitive;
  graph, labels and splits unchanged (fox8f_s0-4). Run the main config (FAIR=1, 2 seeds) and baselines.py on fox8f.
  PRE-REGISTERED reading: if OURS drops by > 1.0 point vs 99.82, the report says Fox8 accuracy depends on leaked phrases;
  otherwise it says the result holds without them. Number of removed tweets / affected accounts per class is reported.
  G33e cost: wall time and peak memory (/usr/bin/time -l) of the main config, 1 seed, NTH=6, on Reddit (largest, 33k nodes)
  and TwiUSD s0, on the Apple M1 / 16 GB laptop; text embedding time is measured separately for Fox8 (bge-small, MPS).
ADDENDUM 36 (08/12/2026 09:59, written BEFORE any of these runs; answers the 4th external review, no method change).
  G34a macro-F1 on the 5-split sets: rerun the main config (FAIR=1, 2 seeds) with SAVEP on fox8_s0-4, botsim_s0-4,
  twiusd_biden_s0-4 (accuracy must reproduce fair_fb.txt, else reported as a mismatch); report macro-F1 of OURS-FAIR+FB.
  G34b expert ablation (offline, saved OOF predictions, nothing retrained): refit the same train-only LR stacking (C on val)
  + fallback with each FAIR expert removed in turn, on every dataset with saved FAIR predictions. Descriptive reading: an
  expert "matters" where removing it lowers test acc by >= 0.3 (5-split sets: mean over splits AND paired t p < 0.05).
  Concatenate-vs-split question: OURS vs E7 MLP[text,S,Lab] (all sources in one MLP) from the same runs, and vs the
  27/11 GCN[text+PROTO+S+Lab] on Reddit (protofeat.py). "Tách nguồn tốt hơn ghép" only where OURS - E7 >= 0.3
  (5-split sets also Nadeau-Bengio corrected p < 0.05).
  G34c McNemar (exact binomial on discordant test nodes), per seed: Cresci-15 OURS-FAIR+FB vs BotRGCN (preds_brg E12);
  Reddit OURS-FAIR+FB vs the tuned GCN[bge] of protofeat.py (gcn_tuned, rerun with seeds 0,1 and saved predictions).
  Reading: "khác biệt có ý nghĩa" only if p < 0.05 for both seeds.
  G34d Nadeau-Bengio corrected paired t (n_test/n_train) for every 5-split comparison of chapter 4 (OURS vs best
  baseline, OURS vs C&S). No new run.
  G34e larger non-LLM encoder control on TwiUSD-Biden: BAAI/bge-large-en-v1.5 (335M), same text protocol as bge-small /
  Qwen3 (description + up to 20 tweets, 96 tokens each, mean, L2), CLS pooling; TEMB2=bgel ABL=1 FAIR=1, 2 seeds, 5 splits.
  d_bgel = LM+bgel - LM per split, compared with d_qwen = LM+qwen3e06 - LM (+0.52, G32).
  PRE-REGISTERED reading: if mean d_bgel >= +0.32 (= d_qwen - 0.2) the report says the TwiUSD gain is NOT specific to an
  LLM-based encoder; if mean d_bgel < +0.2 AND d_qwen - d_bgel > 0 on >= 4 of 5 splits, it says Qwen3-Embedding adds
  beyond a larger non-LLM encoder; otherwise "chưa phân biệt được". Reported whatever the outcome.
Usage: stack2.py <dataset> <comma list of LLM layer caches> [seeds]"""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmfe import graph, roles, library, D, GLBD, GLB
from llmfe3 import masks_for, lab_std
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch_geometric.nn import GCNConv
torch.set_num_threads(int(os.environ.get("NTH", 6)))
PUB = dict(cresci15_off=98.6, mgtab_bot_off=92.12, mgtab_stance_off=87.78, cora=82.11, citeseer=73.04, pubmed=84.28, wikics=82.40, reddit=67.19, instagram=67.62)
ds = sys.argv[1]; caches = [c for c in sys.argv[2].split(',') if c != '-']; SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
G, y, tr, va, te = graph(ds); N = G['N']; K = int(y.max()) + 1
if os.environ.get('LOWLAB'):
    from sklearn.model_selection import train_test_split
    _t = np.sort(tr); tr = np.sort(train_test_split(_t, train_size=float(os.environ['LOWLAB']), stratify=y[_t], random_state=0)[0]); print(f'  LOWLAB {os.environ["LOWLAB"]}: |tr|={len(tr)}', flush=True)
if os.environ.get('SELIDX'):
    tr = np.sort(np.load(os.environ['SELIDX'])); print(f'  SELIDX {os.environ["SELIDX"]}: |tr|={len(tr)} counts {np.bincount(y[tr], minlength=K)}', flush=True)
if os.environ.get('TEIDX'):
    te = np.sort(np.load(os.environ['TEIDX'])); assert not np.isin(te, np.r_[tr, va]).any(); print(f'  TEIDX |te|={len(te)}', flush=True)
Y = np.zeros((N, K), np.float32); Y[tr, y[tr]] = 1; G['Y'] = Y; ms = masks_for(N, tr)
Dn = sp.diags(1 / np.maximum(G['deg'], 1)) @ G['A']; EI = torch.tensor(np.array(G['A'].nonzero()), dtype=torch.long); yt = torch.tensor(y)
srcs = [('bge', G['T'])]
for c in caches:
    q = torch.load(f'{GLBD}/{c}' if os.path.exists(f'{GLBD}/{c}') else f'{D}/{c}', weights_only=True).float().numpy()
    for l in range(q.shape[0]): srcs.append((f'{c.split("_")[1]}L{l}', q[l]))
nrm = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
def proto(E):
    out = []; Eh = nrm(E - E[tr].mean(0))
    for h in range(3):
        Z = nrm(Eh); f = np.zeros((N, K), np.float32)
        for vis, rows in ms:
            idx = tr[vis[tr] > 0]; mu = nrm(np.stack([Z[idx][y[idx] == c].mean(0) if (y[idx] == c).any() else np.zeros(Z.shape[1]) for c in range(K)]))
            s = Z[rows] @ mu.T; f[rows] = s - s.mean(1, keepdims=True)
        out.append(f); Eh = Dn @ Eh
    return np.concatenate(out, 1)
PR = np.concatenate([proto(E) for _, E in srcs], 1)
FTP = dict(np.load(os.environ['FTP'])) if os.environ.get('FTP') else None
ABL = os.environ.get('ABL', '0') == '1'; PRb = proto(G['T']) if (ABL and len(srcs) > 1) else PR
DIR = os.environ.get('DIR', '0') == '1' and G['Aout'] is not None
def proto_dir(E):
    out = []; Z0 = nrm(E - E[tr].mean(0))
    for Am in (G['Aout'], G['Ain']):
        Dm = sp.diags(1 / np.maximum(np.asarray(Am.sum(1)).ravel(), 1)) @ Am; Eh = Dm @ Z0
        for h in range(2):
            Z = nrm(Eh); f = np.zeros((N, K), np.float32)
            for vis, rows in ms:
                idx = tr[vis[tr] > 0]; mu = nrm(np.stack([Z[idx][y[idx] == c].mean(0) for c in range(K)]))
                s_ = Z[rows] @ mu.T; f[rows] = s_ - s_.mean(1, keepdims=True)
            out.append(f); Eh = Dm @ Eh
    return np.concatenate(out, 1)
PRD = np.concatenate([proto_dir(E) for _, E in srcs], 1) if DIR else None
REL = os.environ.get('REL', '0') == '1' and ds.startswith('mgtab'); IREL = os.environ.get('IREL', '0') == '1'
if IREL:
    _u, _v = sp.triu(G['A'], 1).nonzero(); _cs = (G['T'][_u] * G['T'][_v]).sum(1); _q = np.quantile(_cs, [1/3, 2/3]); RA = []
    for _m in (_cs < _q[0], (_cs >= _q[0]) & (_cs < _q[1]), _cs >= _q[1]):
        Ar = sp.csr_matrix((np.ones(_m.sum()), (_u[_m], _v[_m])), shape=(N, N)); RA.append(((Ar + Ar.T) > 0).astype(np.float32).tocsr())
    print(f'  IREL: 3 induced relations, cos tertiles {_q.round(3)}, edges {[a.nnz for a in RA]}', flush=True); REL = True
if REL and not IREL:
    _ei = torch.load(f"{os.environ['MGTABDIR']}/edge_index.pt").numpy(); _et = torch.load(f"{os.environ['MGTABDIR']}/edge_type.pt").numpy()
    RA = []
    for r in range(int(_et.max()) + 1):
        e = _ei[:, (_et == r) & (_ei[0] != _ei[1])]; Ar = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(N, N)); RA.append(((Ar + Ar.T) > 0).astype(np.float32).tocsr())
    AU = (sum(RA) > 0).astype(np.float32).tocsr(); EIU = torch.tensor(np.array(AU.nonzero()), dtype=torch.long)
    if os.environ.get('UREL') == '1': RA = [AU]
    print(f'  REL: {len(RA)} relations, union edges {AU.nnz} (base graph {G["A"].nnz})', flush=True)
if REL:
    def proto_rel(E):
        out = []; Z0 = nrm(E - E[tr].mean(0))
        for Am in RA:
            Dm = sp.diags(1 / np.maximum(np.asarray(Am.sum(1)).ravel(), 1)) @ Am; Eh = Dm @ Z0
            for h in range(2):
                Z = nrm(Eh); f = np.zeros((N, K), np.float32)
                for vis, rows in ms:
                    idx = tr[vis[tr] > 0]; mu = nrm(np.stack([Z[idx][y[idx] == c].mean(0) for c in range(K)]))
                    s_ = Z[rows] @ mu.T; f[rows] = s_ - s_.mean(1, keepdims=True)
                out.append(f); Eh = Dm @ Eh
        return np.concatenate(out, 1)
    PRR = np.concatenate([proto_rel(E) for _, E in srcs], 1)
EGO = os.environ.get('EGO', '0') == '1'
if EGO:
    from sklearn.decomposition import PCA
    _b = []
    for _, E in srcs:
        X0 = PCA(128, random_state=0).fit_transform(E - E.mean(0)).astype(np.float32); Xh = X0
        for h in range(3): _b.append(Xh); Xh = Dn @ Xh
    EGOF = np.concatenate(_b, 1); del _b; print(f'  EGO features {EGOF.shape}', flush=True)
S = np.c_[roles(G), np.sign(library(G)) * np.log1p(np.abs(library(G)))]; LB = lab_std(G, ms)
if G['P'] is not None: S = np.c_[S, G['P']]  # profile properties (Twitter datasets)
st = lambda M: torch.tensor(StandardScaler().fit_transform(M).astype(np.float32))
TRN = tr
def train(model, X, sd, epochs=300, lr=1e-2):
    tr = TRN; opt = torch.optim.Adam(model.parameters(), lr, weight_decay=5e-4); best, P = -1, None
    for ep in range(epochs):
        model.train(); loss = F.cross_entropy(model(X)[tr], yt[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 4:
            model.eval()
            with torch.no_grad(): p = F.softmax(model(X), 1).numpy()
            v = (p[va].argmax(1) == y[va]).mean()
            if v > best: best, P = v, p
    return P, best
class GCN(nn.Module):
    def __init__(s, d): super().__init__(); s.c1, s.c2 = GCNConv(d, 64), GCNConv(64, K)
    def forward(s, X): ei = EIX if EIX is not None else EI; return s.c2(F.dropout(F.relu(s.c1(F.dropout(X, .5, s.training), ei)), .5, s.training), ei)
EIX = None
def MLP(d): return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(.5), nn.Linear(128, K))
def gcnu(E, sd):
    global EIX; EIX = EIU
    try: return gcn(E, sd)
    finally: EIX = None
def gcn(E, sd): torch.manual_seed(sd); X = st(E); return train(GCN(X.shape[1]), X, sd)
def mlp(E, sd): torch.manual_seed(sd); X = st(E); return train(MLP(X.shape[1]), X, sd, lr=3e-3)
def labprop(it=50, a=.9, Y0=None):
    Y0 = Y if Y0 is None else Y0; Yc = Y0.copy()
    for _ in range(it): Yc = a * (Dn @ Yc) + (1 - a) * Y0
    s = Yc.sum(1, keepdims=True); pr = np.bincount(y[tr], minlength=K) / len(tr); return np.where(s > 0, Yc / np.maximum(s, 1e-12), pr)
lg = lambda P: np.log(np.clip(P, 1e-4, 1))
vacc = lambda P: (P[va].argmax(1) == y[va]).mean()
FAIR = os.environ.get('FAIR', '0') == '1'
def oof(fn, E, sd):
    """train-only stacking input: out-of-fold probs on train nodes, mean of the 5 fold models elsewhere."""
    global TRN
    out = np.zeros((N, K)); cnt = np.zeros(N)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(tr, y[tr]):
        TRN = tr[a]; p = fn(E, sd)[0]; m = np.ones(N, bool); m[tr] = False; out[m] += p[m]; cnt[m] += 1; out[tr[b]] = p[tr[b]]; cnt[tr[b]] = 1
    TRN = tr; return out / np.maximum(cnt, 1)[:, None]
def lp_oof():
    """fold-masked label propagation (fix: the plain one lets each train node see its own label)."""
    out = np.zeros((N, K))
    for vis, rows in ms: out[rows] = labprop(Y0=Y * vis[:, None])[rows]
    return out
BRG = os.environ.get('BRG', '0') == '1'
if BRG:
    from torch_geometric.nn import RGCNConv
    _L = lambda f: torch.load(f, weights_only=True)
    if ds.startswith('cresci'):
        _c = os.environ['CRDIR']; BX = torch.cat([_L(f'{_c}/cat_properties_tensor.pt'), _L(f'{_c}/num_properties_tensor.pt'), _L(f'{_c}/des_tensor.pt'), _L(f'{_c}/tweets_tensor.pt')], 1).float()
        BEI = _L(f'{_c}/edge_index.pt'); BET = _L(f'{_c}/edge_type.pt'); BWD = 5e-3; assert (_L(f'{_c}/label.pt').numpy()[:N] == y).all()
    else:
        _m = os.environ['MGTABDIR']; BX = _L(f'{_m}/features.pt').float(); BEI = _L(f'{_m}/edge_index.pt'); BET = _L(f'{_m}/edge_type.pt'); BWD = 5e-4
    BX = BX[:N]; BRN = int(BET.max()) + 1; print(f'  BRG: x {tuple(BX.shape)}, {BRN} relations, {BEI.shape[1]} edges', flush=True)
    class BotRGCN(nn.Module):  # official MGTAB-repo models.py, verbatim (as in social3/repro_official.py)
        def __init__(s, h=256, out=K, rn=BRN, dp=.3):
            super().__init__(); s.dp = dp
            s.t = nn.Sequential(nn.Linear(768, int(h * 3 / 4)), nn.LeakyReLU())
            s.n = nn.Sequential(nn.Linear(10, int(h / 8)), nn.LeakyReLU()); s.b = nn.Sequential(nn.Linear(10, int(h / 8)), nn.LeakyReLU())
            s.inp = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.rgcn = RGCNConv(h, h, num_relations=rn)
            s.o1 = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU()); s.o2 = nn.Linear(h, out)
        def forward(s, f, ei, et):
            x = torch.cat((s.t(f[:, -768:]), s.n(f[:, [4, 6, 7, 8, 10, 11, 12, 13, 14, 15]]), s.b(f[:, [1, 2, 3, 5, 9, 16, 17, 18, 19, 20]])), 1)
            x = s.rgcn(s.inp(x), ei, et); x = F.dropout(x, s.dp, s.training); x = s.rgcn(x, ei, et); return s.o2(x)
    def brgcn(_E, sd):
        torch.manual_seed(sd); m = BotRGCN(); m.apply(lambda l: nn.init.kaiming_uniform_(l.weight) if type(l) == nn.Linear else None)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=BWD); best, P_ = -1, None; trn = torch.tensor(TRN)
        for ep in range(200):
            m.train(); loss = F.cross_entropy(m(BX, BEI, BET)[trn], yt[trn]); opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 4:
                m.eval()
                with torch.no_grad(): p = F.softmax(m(BX, BEI, BET), 1).numpy()
                v = (p[va].argmax(1) == y[va]).mean()
                if v > best: best, P_ = v, p
        return P_, best
if os.environ.get('PRIOR'):
    PRF = []
    for f in os.environ['PRIOR'].split(','):
        q = np.load(f'{GLBD}/{f}').astype(np.float64)[:N]; q = (q - q.mean()) / (q.std() + 1e-9); PRF += [q, Dn @ q, Dn @ (Dn @ q)]
    PRF = np.stack(PRF, 1).astype(np.float32); print(f'  PRIOR: {PRF.shape}', flush=True)
res = {}
for sd in range(SEEDS):
  if FAIR:
    P = {'E1 GCN[bge]': oof(gcn, G['T'], sd), 'E3 GCN[PROTO]': oof(gcn, PR, sd), 'E4 MLP[PROTO,S,Lab]': oof(mlp, np.c_[PR, S, LB], sd),
         'E5 MLP[S]': oof(mlp, S, sd), 'E6 label propagation': lp_oof(),
         'E7 MLP[text,S,Lab]': oof(mlp, np.c_[G['T'], S, LB], sd)}
    full = {'E1 GCN[bge]': gcn(G['T'], sd)[0], 'E3 GCN[PROTO]': gcn(PR, sd)[0]}
    Z = np.concatenate([lg(p) for p in P.values()], 1); best_c, bs = 1.0, -1
    for c in (.01, .1, 1, 10):
        v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
        if v > bs: bs, best_c = v, c
    P['OURS-FAIR stacking (train-only)'] = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z)
    ex = {k: v for k, v in P.items() if k[0] == 'E'}; bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(P['OURS-FAIR stacking (train-only)'])
    P['OURS-FAIR+FB'] = P['OURS-FAIR stacking (train-only)'] if vs >= vacc(ex[bk]) else ex[bk]
    print(f'  fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f} -> {"stack" if vs >= vacc(ex[bk]) else bk}', flush=True)
    if os.environ.get('CS') == '1':
        P0 = P['OURS-FAIR stacking (train-only)']; best_cs, bcv = None, -1
        for a1 in (.5, .8):
            for a2 in (.5, .8):
                E = np.zeros((N, K)); E[tr] = Y[tr] - P0[tr]; Ec = E.copy()
                for _ in range(30): Ec = a1 * (Dn @ Ec) + (1 - a1) * E
                Zc = P0 + Ec; H = Zc.copy(); H[tr] = Y[tr]; Hc = H.copy()
                for _ in range(30): Hc = a2 * (Dn @ Hc) + (1 - a2) * H
                v = vacc(Hc)
                if v > bcv: bcv, best_cs = v, Hc
        P['OURS-FAIR stacking + C&S'] = best_cs
        cand = [('stack', P0, vs), ('C&S', best_cs, bcv), (bk, ex[bk], vacc(ex[bk]))]
        nm, pp, _ = max(cand, key=lambda t: t[2]); P['OURS-CS+FB'] = pp
        print(f'  CS fallback: stack {vs*100:.2f} C&S {bcv*100:.2f} {bk} {vacc(ex[bk])*100:.2f} -> {nm}', flush=True)
    if ABL:
        P['A1 GCN[S]'] = oof(gcn, S, sd); P['A2 MLP[S,Lab]'] = oof(mlp, np.c_[S, LB], sd)
        P['A3 GCN[PROTO-bge]'] = oof(gcn, PRb, sd); P['A4 MLP[PROTO-bge,S,Lab]'] = oof(mlp, np.c_[PRb, S, LB], sd)
        arms = [('NOTEXT', ['E5 MLP[S]', 'E6 label propagation', 'A1 GCN[S]', 'A2 MLP[S,Lab]'])]
        arms.append(('LM', arms[0][1] + ['E1 GCN[bge]', 'E7 MLP[text,S,Lab]', 'A3 GCN[PROTO-bge]', 'A4 MLP[PROTO-bge,S,Lab]']))
        if len(srcs) > 1: arms.append(('LLM', arms[1][1] + ['E3 GCN[PROTO]', 'E4 MLP[PROTO,S,Lab]']))
        if os.environ.get('TEMB2'):   # ADDENDUM 34 (G32): extra GCN expert on a second text encoder, kept next to bge
            for tg in os.environ['TEMB2'].split(','):
                T2 = np.load(f"{GLBD if ds in GLB else D}/{ds.split('_s')[0] if ds.startswith('twiusd') else ds}_{tg}.npy").astype(np.float32); assert len(T2) == N
                P[f'E18 GCN[{tg}]'] = oof(gcn, T2, sd); arms.append((f'LM+{tg}', arms[1][1] + [f'E18 GCN[{tg}]']))
                print(f'  TEMB2 {tg}: E18 val {vacc(P[f"E18 GCN[{tg}]"])*100:.2f} test {(P[f"E18 GCN[{tg}]"][te].argmax(1) == y[te]).mean()*100:.2f}', flush=True)
            P['R18 random'] = np.random.default_rng(3000 + sd).dirichlet(np.ones(K), N); arms.append(('LM+RND', arms[1][1] + ['R18 random']))
        if FTP is not None:
            fid = np.full(len(tr), -1)
            for f_, (a_, b_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=sd).split(tr, y[tr])): fid[b_] = f_
            assert (FTP[f'tr'] == tr).all() and (FTP[f'fold_s{sd}'] == fid).all(), 'FTP folds differ from stack2 folds'
            pf = FTP[f'P_s{sd}'].astype(np.float64) + 1e-6; P['E16 FT-LLM'] = pf / pf.sum(1, keepdims=True)
            print(f'  FTP: E16 val {vacc(P["E16 FT-LLM"])*100:.2f} test {(P["E16 FT-LLM"][te].argmax(1) == y[te]).mean()*100:.2f}', flush=True)
            arms += [(n_ + 'FT', ks_ + ['E16 FT-LLM']) for n_, ks_ in list(arms) if n_ in ('LM', 'LLM')]
            P['R16 random'] = np.random.default_rng(1000 + sd).dirichlet(np.ones(K), N); arms.append(('LMRND', arms[1][1] + ['R16 random']))
            if os.environ.get('FTJ'):   # ADDENDUM 30 (G28): LLM probs as GCN node features, per stack fold = per E16 fold
                def oof_fold_feat(Pf):
                    global TRN
                    out = np.zeros((N, K)); cnt = np.zeros(N); m = np.ones(N, bool); m[tr] = False
                    for f_ in range(5):
                        TRN = tr[fid != f_]; p = gcn(np.c_[G['T'], lg(Pf[f_])], sd)[0]
                        out[m] += p[m]; cnt[m] += 1; out[tr[fid == f_]] = p[tr[fid == f_]]; cnt[tr[fid == f_]] = 1
                    TRN = tr; return out / np.maximum(cnt, 1)[:, None]
                PF = [np.load(f"{os.environ['FTJ']}/{ds}_s{sd}_f{f_}.npz")['P'].astype(np.float64) for f_ in range(5)]
                assert all(p_.shape == (N, K) for p_ in PF)
                _ck = np.zeros((N, K)); _m = np.ones(N, bool); _m[tr] = False
                for f_ in range(5): _ck[_m] += PF[f_][_m] / 5; _ck[tr[fid == f_]] = PF[f_][tr[fid == f_]]
                assert np.abs(_ck - FTP[f'P_s{sd}']).max() < 1e-4, 'FTJ fold files do not match FTP'
                _rng = np.random.default_rng(2000 + sd); RF = [_rng.dirichlet(np.ones(K), N) for _ in range(5)]
                P['E17 GCN[bge,LLM]'] = oof_fold_feat(PF); P['R17 GCN[bge,RND]'] = oof_fold_feat(RF)
                print(f'  FTJ: E17 val {vacc(P["E17 GCN[bge,LLM]"])*100:.2f} test {(P["E17 GCN[bge,LLM]"][te].argmax(1) == y[te]).mean()*100:.2f}'
                      f' | R17 test {(P["R17 GCN[bge,RND]"][te].argmax(1) == y[te]).mean()*100:.2f}', flush=True)
                _ft = [a_ for a_ in arms if a_[0] == 'LMFT'][0][1]
                arms += [('LMFTG', _ft + ['E17 GCN[bge,LLM]']), ('LMFTGR', _ft + ['R17 GCN[bge,RND]']), ('LMG', arms[1][1] + ['E17 GCN[bge,LLM]'])]
        for an, ks in arms:
            Z = np.concatenate([lg(P[k]) for k in ks], 1); best_c, bs = 1.0, -1
            for c in (.01, .1, 1, 10):
                v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
                if v > bs: bs, best_c = v, c
            sa_ = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z)
            bk = max(ks, key=lambda k: vacc(P[k])); vs = vacc(sa_); P[f'OURS-ABL-{an}+FB'] = sa_ if vs >= vacc(P[bk]) else P[bk]
            print(f'  ABL {an}: stack val {vs*100:.2f} vs {bk} val {vacc(P[bk])*100:.2f}', flush=True)
    if REL:
        P['E8 MLP[PROTO,PRR,S,Lab]'] = oof(mlp, np.c_[PR, PRR, S, LB], sd)
        if not IREL: P['E9 GCN[bge] all relations'] = oof(gcnu, G['T'], sd)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        sr = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-REL stacking'] = sr
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(sr); P['OURS-REL+FB'] = sr if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  REL fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    if EGO:
        P['E10 MLP[EGO,S,Lab]'] = oof(mlp, np.c_[EGOF, S, LB], sd); P['E11 MLP[EGO,PROTO,S,Lab]'] = oof(mlp, np.c_[EGOF, PR, S, LB], sd)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        se = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-EGO stacking'] = se
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(se); P['OURS-EGO+FB'] = se if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  EGO fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    if BRG:
        P['E12 BotRGCN[official feats, all relations]'] = oof(brgcn, None, sd)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        sb = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-BRG stacking'] = sb
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(sb); P['OURS-BRG+FB'] = sb if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  BRG fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    if os.environ.get('PRIOR'):
        P['E13 MLP[PROTO,PRIOR,S,Lab]'] = oof(mlp, np.c_[PR, PRF, S, LB], sd)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        spr = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-PRI stacking'] = spr
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(spr); P['OURS-PRI+FB'] = spr if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  PRI fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    if os.environ.get('SELF') == '1':
        Pb = P['OURS-PRI+FB'] if 'OURS-PRI+FB' in P else P['OURS-FAIR+FB']
        pool = np.setdiff1d(np.arange(N), np.r_[tr, va]); conf = Pb[pool].max(1); lab = Pb[pool].argmax(1); ps, pl = [], []
        for c in range(K):
            nc = int(round(2 * len(tr) * (y[tr] == c).mean())); idx = pool[lab == c][np.argsort(-conf[lab == c])][:nc]; ps.append(idx); pl.append(np.full(len(idx), c))
        ps = np.concatenate(ps); pl = np.concatenate(pl); yt_bak = yt.clone(); yt[torch.tensor(ps)] = torch.tensor(pl)
        def oof_ps(fn, E):
            global TRN
            out = np.zeros((N, K)); cnt = np.zeros(N)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(tr, y[tr]):
                TRN = np.r_[tr[a], ps]; p = fn(E, sd)[0]; m = np.ones(N, bool); m[tr] = False; out[m] += p[m]; cnt[m] += 1; out[tr[b]] = p[tr[b]]; cnt[tr[b]] = 1
            TRN = tr; return out / np.maximum(cnt, 1)[:, None]
        P['E14 GCN[PROTO]+ST'] = oof_ps(gcn, PR)
        P['E15 MLP[PROTO,PRIOR,S,Lab]+ST'] = oof_ps(mlp, np.c_[PR, PRF, S, LB] if os.environ.get('PRIOR') else np.c_[PR, S, LB])
        yt.copy_(yt_bak); print(f'  SELF: {len(ps)} pseudo-labels, class counts {np.bincount(pl, minlength=K)}', flush=True)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        sst = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-ST stacking'] = sst
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(sst); P['OURS-ST+FB'] = sst if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  ST fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    if os.environ.get('SAVEP'):
        os.makedirs(os.environ['SAVEP'], exist_ok=True)
        np.savez_compressed(f"{os.environ['SAVEP']}/{ds}_{os.environ.get('SELTAG', os.environ.get('LOWLAB', '1'))}_s{sd}.npz", y=y, tr=tr, va=va, te=te, names=np.array(list(P)), P=np.stack([np.asarray(v, np.float32) for v in P.values()]))
    if DIR:
        P['E8 MLP[PROTO,PROTOdir,S,Lab]'] = oof(mlp, np.c_[PR, PRD, S, LB], sd)
        ex = {k: v for k, v in P.items() if k[0] == 'E'}; Z = np.concatenate([lg(p) for p in ex.values()], 1); best_c, bs = 1.0, -1
        for c in (.01, .1, 1, 10):
            v = (LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]).predict(Z[va]) == y[va]).mean()
            if v > bs: bs, best_c = v, c
        sd_ = LogisticRegression(C=best_c, max_iter=3000).fit(Z[tr], y[tr]).predict_proba(Z); P['OURS-DIR stacking'] = sd_
        bk = max(ex, key=lambda k: vacc(ex[k])); vs = vacc(sd_); P['OURS-DIR+FB'] = sd_ if vs >= vacc(ex[bk]) else ex[bk]
        print(f'  DIR fallback: stack val {vs*100:.2f} vs {bk} val {vacc(ex[bk])*100:.2f}', flush=True)
    P.update({k + ' (full train)': v for k, v in full.items()})
    for k, p in P.items(): res.setdefault(k, []).append((p[te].argmax(1) == y[te]).mean() * 100)
    print(f'  seed {sd} done (fair, C={best_c})', flush=True); continue
  if True:
    P = {'E1 GCN[bge]': gcn(G['T'], sd)[0]}
    lay = [(n, *gcn(E, sd)) for n, E in srcs[1:]]
    if lay: n, p, v = max(lay, key=lambda t: t[2]); P[f'E2 GCN[best LLM layer]'] = p
    P['E3 GCN[PROTO]'] = gcn(PR, sd)[0]; P['E4 MLP[PROTO,S,Lab]'] = mlp(np.c_[PR, S, LB], sd)[0]; P['E5 MLP[S]'] = mlp(S, sd)[0]; P['E6 label propagation'] = labprop()
    Z = np.concatenate([lg(p) for p in P.values()], 1); best_c, bs = 1.0, -1
    for c in (.01, .1, 1, 10):
        sc = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(va, y[va]):
            sc.append((LogisticRegression(C=c, max_iter=3000).fit(Z[va[a]], y[va[a]]).predict(Z[va[b]]) == y[va[b]]).mean())
        if np.mean(sc) > bs: bs, best_c = np.mean(sc), c
    P['OURS stacking'] = LogisticRegression(C=best_c, max_iter=3000).fit(Z[va], y[va]).predict_proba(Z)
    P['pick best expert by val'] = max(((k, p) for k, p in P.items() if k[0] == 'E'), key=lambda t: vacc(t[1]))[1]
    for k, p in P.items(): res.setdefault(k, []).append((p[te].argmax(1) == y[te]).mean() * 100)
    print(f'  seed {sd} done (stack C={best_c})', flush=True)
print(f'== {ds} N={N} K={K} |tr|={len(tr)} |va|={len(va)} |te|={len(te)} sources={len(srcs)}')
for k, a in res.items(): print(f'  {k:26s} acc={np.mean(a):6.2f}±{np.std(a):.2f}')
o = np.mean(res['OURS-FAIR stacking (train-only)' if FAIR else 'OURS stacking']); be = max(np.mean(a) for k, a in res.items() if k[0] == 'E')
print(f'  CRITERION {ds}: OURS {o:.2f} vs GLBench best {PUB.get(ds.rstrip('0123456789'), PUB.get(ds, float('nan')))} -> {o - PUB.get(ds.rstrip('0123456789'), PUB.get(ds, float('nan'))):+.2f} | vs best expert {o - be:+.2f}', flush=True)
