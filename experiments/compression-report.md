# Shrinking the Snake Network — What Actually Worked

Generated: 2026-12-31

I've been thinking about this project backwards, a little. The network I trained first — 17 inputs, 32 hidden neurons, 3 outputs, 675 parameters — works. It reaches a score of 50 or more in 95% of games, which is the bar I set myself before I started shrinking anything. And so the question that followed felt almost obligatory: how much of it do I actually need? Could I take neurons away, take precision away, take whole layers of redundancy away, and still have something that plays like that?

I want to be honest about how I ran this, because I think the order matters and because some of the results embarrassed my expectations in useful ways. I tried the methods one at a time — smaller architectures trained from scratch, pruning, quantization, low-rank factorization, codebook sizing — and after each one I measured the same thing the same way: 200 shared seeds, a 20,000-tick cap, score 50 as the threshold, exported size in actual bytes on disk. Everything lives in `compression/`, and the raw numbers are in the JSON files beside the scripts, because I've learned to distrust any summary I can't re-derive, including my own.

The short version, which I want to state plainly before the long one, is that the smallest model I can verify beats the bar is still the original network — just stored in half precision. 675 parameters, 1,352 bytes, 95.0%. Nothing smaller in neurons cleared 95% reliably, and nothing coarser in bits survived at all. I'm not entirely sure whether that's a fact about Snake, a fact about this particular network, or a fact about how I trained it, and the rest of this file is me trying to separate those three. I haven't fully managed it.

## Training smaller networks from scratch

The most obvious approach is also the one I reached for first: don't train a 32-neuron network and then shrink it, train a smaller one directly and see if it ever learns to play. I swept hidden sizes from 4 up to 32 on imitation data only — 800,000 frames of the Hamiltonian teacher playing seeds 1000–1099, 60 epochs each, the usual Adam settings. On validation the small networks looked reassuringly competent. Eight hidden neurons already agreed with the teacher 94.2% of the time; sixteen reached 98.2%. If I'd stopped at validation, I'd have written a confident paragraph here.

Then I played them, and they collapsed. Four neurons averaged a score of 3.1. Eight reached 50 in 5.5% of games. Sixteen managed the same 5.5%. Twenty-four got to 34%. I keep turning this over, because the gap between 98% agreement and 5% survival is not a rounding error, it's a different phenomenon — and I think it's the distribution-shift problem from the original training, except worse. An imitation-only student only ever sees positions the teacher visits, and the teacher visits clean ones. The student's first small mistake takes it somewhere off that path, and from there it doesn't recover, it unravels. A smaller network has less spare capacity to absorb the unravel, so it unravels sooner. I concluded, somewhat reluctantly, that teacher agreement is close to useless as a predictor of survival at these sizes. I should probably stop looking at it first.

So I did what had worked before. I collected DAgger frames from the strong original model — 1,838,488 positions from its own play on seeds 2000–2099, each labelled with what the teacher would have done — and retrained 20, 24, 28, and 32 neurons across several seeds each. This helped a great deal, and it also surfaced something I hadn't properly appreciated: at these sizes, survival is largely a lottery across training seeds. At h=24, three seeds reached 50 in 53%, 78%, and 59.5% of games. At h=20, the seeds were 2%, 46%, and 79%. Validation accuracy, meanwhile, sat at 98.8–99.3% for all of them, serenely unaware of any of this. One h=24 seed in an earlier run reached 92%, tantalisingly close to the bar, but I couldn't reproduce it, and I've come to think a single unreproducible run is closer to an anecdote than a result. The best h=28 seed reached 86%.

I also tried the thing that had worked for the original network — a second DAgger round, where each small model learns from its *own* mistakes — and it made things worse, not better. The 16-neuron models dropped to 27–37%, below their round-1 scores. My best guess, and I'm not confident in it, is that a weak policy's self-play mostly visits low-quality, already-doomed positions, so the extra frames teach it to label hopeless states rather than to recover from good ones. The original's DAgger worked because the policy generating the frames was already strong. There's a bootstrapping problem buried in there that I don't think more rounds of the same thing solve, and I don't yet have a clean way to say when self-DAgger helps and when it poisons.

| Hidden | Params | Best ≥50 (multi-seed) | Notes |
|---:|---:|---:|---|
| 8 | 171 | 0.5% | Round-1 DAgger. |
| 12 | 255 | 38.5% | |
| 16 | 339 | 76.0% | Round-1; round-2 self-DAgger regressed to 27–37%. |
| 20 | 423 | 89.5% | Round-2 seed; round-1 seeds were 2/46/79%. |
| 24 | 507 | 92.0% | Single seed; other seeds 53–82%. Not reproduced. |
| 28 | 591 | 86.0% | |
| 32 | 675 | 95.0% | The original. Also the most consistent size. |

## Pruning the proven model

The second approach felt more respectful of what already worked: take the original network, which demonstrably survives, and remove neurons from it one step at a time — ranked by importance, the norm of a neuron's incoming weights times the norm of its outgoing weights — fine-tuning on the combined imitation-plus-DAgger data after each removal. 32 down to 28, then 24, 20, 16, 12, 10, 8.

This was kinder than retraining, and kinder in a way I found interesting. Validation accuracy actually ticked *up* slightly through h=16, reaching 99.81% — marginally better than the original's 99.69% — which I read as the fine-tuning doing some repair work, though I've learned not to trust validation accuracy as a survival signal, and this round reinforced why. In real games the pruned network degraded gracefully rather than falling off a cliff: h=28 reached 50 in 85.5% of games, h=24 in 80.5%, h=20 in 83.5%, h=16 in 80.0%, and then h=12 at 65.5%, h=10 at 64.5%, h=8 at 21.5%. Graceful, I think, because it loses its most marginal games first — the crowded late-game ones where I already suspected the margin was thin. But graceful degradation still ends below the bar. Pruning preserved most of the behaviour and none of the threshold, and I'm still sitting with what that means. It might mean the last few neurons really are carrying the late game. Or it might mean the threshold is simply where the original happened to land, and "95%" is a slightly unfair way to ask the question. I don't have a settled answer, and I notice I keep coming back to both.

## Quantization, and being wrong about the easy win

This is where I expected the painless victory, and where I was most wrong. The reasoning seemed sound: the 675-parameter network plays well, float32 wastes four bytes on every weight, so store each weight in fewer bits and pocket the difference. Float16 — two bytes, same numbers, less precision — confirmed the first half of that reasoning and changed almost nothing: 95.0% at ≥50, mean score 238.2 against the original's 240.2. That, as it stands, is the smallest verified model: 675 parameters, 1,352 exported bytes with a 2-byte header and fp16 biases included. The 4,809-byte PyTorch file and the 2,702 bytes of raw float32 weights are both, in hindsight, mostly ceremony.

Everything coarser than that collapsed, and collapsed completely rather than partially. Per-tensor int8: 0% at ≥50. Per-tensor int4: 0%. Ternary weights, where each weight is forced to −1, 0, or +1: 0%. Per-output-channel int8, giving every row its own scale: 3.5%. Per-channel int4: 0%. I spent some time suspecting my own implementation, because a clean 0% is the kind of result that usually means a bug. I don't think there was one. The mechanism is visible in the weight distribution if you look for it: a few weights are large, many are small but load-bearing, and any single scale — even a per-row one — chosen to accommodate the large weights rounds the small ones to nothing. A network whose small weights vanish doesn't play slightly worse. It plays a different game, and badly.

I know, in principle, what the fix is supposed to be: quantization-aware training, where the rounding happens inside the training loop and the network learns weights that *want* to be coarse. I didn't do that here, and I don't want the 0% scores to read as "quantization doesn't work" — they read, to me, as "post-training quantization doesn't work on this network," which is a narrower and I think fairer claim. The distinction matters because the arithmetic for what comes next is encouraging, and I recorded it even though I couldn't realise it. The 640 weights of the original model, int8-quantised, take only 49 distinct values, with an entropy of about 3.45 bits per weight. A codebook storing those 49 values once, plus a small index per weight — or plain entropy coding of the indices — puts the weights alone at roughly 276 to 370 bytes. With fp16 biases, a hypothetical int8-codebook export of the whole model lands near 450 bytes: under the 512 target I've been chasing since the README. But right now that number is arithmetic in search of weights that survive it, and I'd rather say that plainly than present it as a result.

## Low-rank factorization

I also checked whether the first layer's weight matrix might be secretly redundant — whether it could be replaced by two thinner matrices multiplied together, which is what low-rank factorization amounts to. I truncated the singular value decomposition of W1 to ranks 16, 8, and 4, from its full rank of 17, and put each approximation back into the original network. It isn't redundant, is the short version. Rank 16 — discarding only the single smallest singular direction, the one I most expected to be noise — dropped the network to 4.0% at ≥50, mean score 19.2. Rank 8 scored essentially nothing; rank 4 scored, quite literally, almost nothing at all, a mean of 0.015.

I find this genuinely informative, though in a deflating way. The first layer is using all seventeen of its input dimensions in ways that matter, including the tail of the spectrum. Combined with the pruning results, I think there's a coherent picture forming, even if I can't yet prove it: this network's knowledge is not concentrated where compression methods usually go looking for it. It isn't in a few dominant neurons, and it isn't in a few dominant directions. It's spread thinly across everything, which is, I suppose, exactly what you'd expect from a network trained to imitate a very consistent teacher on a very consistent task. Whether a differently-trained network would compress better is a real question, and one I keep circling without resolving.

## What I make of this

So: the smallest model I can currently verify scores 50 or more in more than 95% of games is the original 32-neuron network in float16 — 675 parameters, 1,352 bytes, 95.0%, mean 238.2, median 275. That is smaller than where I started, and it is also nowhere near 512 bytes, and I'd rather sit with both of those facts than trade one for the other.

Three obstacles stand between here and 512, and I notice they are of three different kinds. The first is variance. At small sizes, survival swung from 2% to 79% across training seeds at identical validation accuracy, and until I understand why — whether it's which neurons happen to survive early training, or a few critical features getting systematically underweighted — training a small network well is partly gambling, and I don't enjoy gambling with a result I meant to trust. The second is precision. Below fp16, post-training quantization is simply dead on this network, and the path forward there is quantization-aware training, which is a bigger piece of work than a conversion script. The third is the strangest, to me: the codebook arithmetic suggests the 512-byte target might be reachable at the *same* neuron count, through bits per weight rather than weights removed — roughly 450 bytes for a codebook int8 export — if only the weights could be made to survive being coarse. That reframes the whole problem, a little. I came in thinking the question was "how few neurons does Snake need?" and I'm leaving it wondering whether the better question was always "how few bits per weight can a network be taught to live with?" I don't know the answer to either, yet.

If I had to choose the next experiment — and I keep going back and forth, which is probably itself the honest state of things — it would be quantization-aware training at int8 on the h=32 architecture, because fp16 already holds and the distance from 16 bits to 8 is where the bytes are. The seed-variance problem at small sizes is the more interesting question scientifically. I suspect the indecision will resolve itself the moment one of them shows a crack.

## Reproduce

```powershell
# Small-from-scratch sweep (imitation only)
python compression/sweep_arch.py
python compression/eval_arch.py

# DAgger data + retrains (round 1 and multi-seed)
python compression/dagger_train.py
python compression/multiseed_train.py

# Self-DAgger round 2
python compression/dagger2b_train.py

# Structured pruning from nn/model.pt
python compression/prune_structured.py

# Quantization (fp16 / int8 / int4 / ternary / per-channel, + codebook sizing)
python compression/quantize2.py nn/model.pt orig_h32
python compression/quant_perchannel.py

# Low-rank check, unstructured pruning, shared evaluation helpers
python compression/lowrank.py
python compression/prune.py
```

Raw results: `compression/arch_eval.json`, `compression/dag_eval.json`, `compression/dag2_eval.json`, `compression/dag1_multiseed.json`, `compression/prune_sweep.json`, `compression/quant_orig_h32.json`, `compression/quant_perchannel.json`, `compression/lowrank.json`. Trained weights are the `*.pt` files beside them; the multi-megabyte `.npz` datasets are gitignored and regenerated by the scripts above.
