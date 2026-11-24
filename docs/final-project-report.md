# Machine Learning Based Prediction of DFT Test Pattern Effectiveness

*ECE 8803 · AI for Semiconductor Manufacturing · Final project report*

## Abstract

Given a fixed pool of candidate design-for-test (DFT) patterns, can a model choose which ones to fault-simulate first? Across four development circuits, random ordering was competitive for early total coverage, and the rare-fault classifier’s clearest early gain was on c432. On the previously unseen c1908 circuit, two models trained entirely on development data delivered different gains. At a budget of 50 simulations, a rare-fault classifier found **325.8 distinct rare faults** on average, versus **79.2** for random ordering and **90.2** for input diversity. At a target of 95% of each pool’s achievable total coverage, input-only ridge regression used **22.5% fewer patterns and 21.4% less elapsed time** than the timed random order. The five independent c1908 pools establish repeatability across candidate samples on that design. The development results show why the benefit cannot be assumed for another circuit.

## Experimental design

A candidate is a binary assignment to all primary inputs. A simulated pattern detects a modeled fault when forcing a single signal stem or fanout branch to zero or one changes at least one primary output. Coverage counts the union of faults detected by the selected patterns. Two high-scoring patterns can detect many of the same faults, so accurate prediction of each pattern’s detection count can still yield a poor ordering. Each selector received the same candidates and had to rank them before seeing their detection sets. [Fault model](fault-model.md) · [Benchmark provenance](../data/README.md)

The study began with a held-out c432 experiment and a five-pool replication on c432. Cross-circuit development used three held-out families (c432, c880 and the related c499/c1355 pair). Hyperparameter selection and learned preprocessing used only the eligible training families. For development averages we weighted the three families equally. We measured early coverage by averaging the fraction of distinct faults detected after each prefix of 1 through 250 patterns. The final models were refitted on 8,000 labeled development patterns, 2,000 per circuit. The fitted pipelines, seeds, metrics and timing rules were frozen before c1908 was opened. [Development design](cross-circuit.md) · [Model freeze](development-freeze.md)

Ridge and a shallow regression tree predicted the fraction of a circuit’s modeled faults that one pattern would detect. Development validation selected one input feature for both models, the fraction of bits set to one. The final ridge penalty was 100, and the tree had maximum depth 2 with at least 10 training rows per leaf. The class-balanced logistic model (C = 1) predicted whether a pattern would detect at least one rare fault. It used all 35 features, including circuit structure and values from fault-free simulation. Each circuit had an independent uniform reference of 4,096 vectors. A fault counted as rare if that reference detected it 1–20 times. Faults seen zero times formed a separate group and remained in the total-coverage denominator. The selector never received the held-out circuit’s rarity map. The two baselines shuffled the pool uniformly or repeatedly chose the input farthest in Hamming distance from its nearest already-selected input. [Feature definitions](features.md) · [Rare-fault design](rare-faults.md)

## Development results

**Learning to predict a count did not reliably improve early coverage.** On the original c432 holdout, random forest had the lowest mean absolute prediction error, 7.36 faults per pattern. Yet its first 50 patterns covered only 625 distinct faults, below all 30 random orders (680–798). The five fresh c432 pools repeated this finding. Ridge, random forest and principal component analysis (PCA) followed by ridge each fell below the random mean at 50 patterns on every pool. A novelty score based on PCA squared prediction error (SPE) gave a different result at high coverage. On the original holdout, SPE reached 98% of all modeled faults in 186 patterns and 0.320 s, compared with 724 patterns and 0.755 s for timed random seed 0. In the replication, SPE reached 98% in fewer patterns than **every random order on four of five pools**. SPE had the shortest measured time on three pools and PCA followed by ridge on two. The timed random seed took more patterns than the random median on all five. [Original c432 experiment](ranking-experiment.md) · [Five-pool replication](c432-five-pools.md)

The table shows **distinct faults found in 50 patterns** when the entire circuit family was held out of training. Random entries are means over 30 orderings of the same pool. Forest and the rare classifier were trained for different targets and evaluated against the corresponding random baseline.

| Held-out circuit | Total faults in circuit | Random, total at 50 | Forest, total at 50 | Rare faults in circuit | Random, rare at 50 | Rare classifier, rare at 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c432 | 864 | 742.9 | 661 | 33 | 6.3 | 27 |
| c880 | 1,760 | 1,498.3 | 1,473 | 97 | 9.4 | 5 |
| c499 | 998 | 775.5 | 815 | 72 | 11.6 | 0 |
| c1355 | 2,710 | 2,174.7 | 1,767 | 375 | 42.4 | 0 |

The forest beat the random mean on c499 alone in this comparison. The rare classifier exceeded even the best random shuffle on c432, but found zero rare faults in the first 50 patterns on either member of the c499/c1355 family. A simple heuristic could also win on runtime. In the later comparison against fraction-target ridge, the shallow tree and timed random, input diversity reached 98% absolute total coverage fastest on all three circuits whose pools could reach it. [Total-coverage results](cross-circuit.md) · [Rare-coverage results](rare-faults.md) · [Diversity and runtime](diversity-fraction.md)

Across the three families, input-only ridge and random both averaged **87.05% early total coverage**, versus **77.37%** for ridge with all features. For the rare classifier, the full feature set averaged **39.95% early rare coverage**, versus **21.42%** for input-only and **30.34%** for random. Ten controls shuffled training labels within each circuit while scoring against the original held-out labels. The full classifier exceeded the shuffled mean of **25.93%** rare coverage, although individual shuffles did better. These comparisons motivated retaining different feature sets for the two prediction tasks. [Feature and shuffle comparisons](development-freeze.md)

## Final test on c1908

The final test used five disjoint, independently seeded pools of 1,000 uniform patterns. All five pools’ scores and rankings were saved before generating their fault labels or reference rarity observations. c1908 had **3,816 modeled faults**, of which **857** met the rare criterion and **30** were unobserved in the reference. Each result below gives equal weight to the five pools. The early-coverage columns average prefixes 1 through 250. The counts at 50 show what a fixed simulation budget buys. [Frozen protocol](../configs/c1908_final_v1.json) · [Final measurements](../results/c1908_final_summary.json)

| Method | Early total coverage | Early rare coverage | Total faults at 50 | Rare faults at 50 | Wall seconds at 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random (30-order mean) | 75.44% | 20.90% | 2,656.0 | 79.2 | — |
| Random (timed seed 0) | 76.45% | 24.29% | 2,709.4 | 106.0 | 0.317 |
| Input diversity | 75.17% | 17.88% | 2,746.8 | 90.2 | 0.331 |
| Ridge | 79.14% | 30.69% | 2,821.8 | 131.6 | 0.332 |
| Shallow tree | 77.18% | 25.60% | 2,796.8 | 130.6 | 0.317 |
| Rare-fault classifier | 84.96% | 49.87% | 3,137.6 | 325.8 | 0.912 |

For individual c1908 patterns, ridge and the tree had similar mean absolute errors in predicted detection fraction (0.064 and 0.063, respectively). Ridge’s Spearman rank correlation with the actual fractions ranged from 0.074 to 0.183 across pools. Its predictions captured only a weak ordering of individual pattern counts.

The rare classifier led on early total and early rare coverage in **every pool**, exceeding all 30 random orders and input diversity on both measures. It also identified useful patterns with modest total fault counts. Among the first 50 selections, it retrieved an average of **10.2** rare-detecting patterns whose total detection count was at or below the pool median, versus **3.7** for random and **4.2** for diversity. Its average precision for identifying rare-detecting patterns was **0.362**, against a mean positive prevalence of **0.266**. [Per-pool predictions and retrieval](c1908-final.md#prediction-and-reference-rarity)

![Mean total and rare c1908 fault coverage by simulation budget. The rare classifier leads both curves across the five pools.](../results/c1908_final_coverage.png)

### Runtime at the same coverage

To meet the prespecified engineering criterion, a model had to reach **95% of each pool’s achievable total coverage** with at least 10% fewer patterns and lower mean wall time than timed random seed 0. A pool’s achievable coverage is the set of faults found by all 1,000 patterns in that pool. It is a retrospective comparison target. Only two of the five pools reached 95% of the *entire modeled universe*, and none reached 98%.

| Method | Mean patterns to target | Mean wall seconds | Mean CPU seconds | Pattern reduction vs. seed 0 | Meets criterion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random (timed seed 0) | 499.6 | 3.218 | 3.214 | Baseline | Baseline |
| Input diversity | 515.6 | 3.307 | 3.302 | -3.2% | No |
| Ridge | 387.4 | 2.528 | 2.525 | 22.5% | Yes |
| Shallow tree | 450.8 | 2.908 | 2.904 | 9.8% | No |
| Rare-fault classifier | 493.2 | 3.732 | 3.726 | 1.3% | No |

Ridge reached the pool-relative target sooner than timed random on every pool and was the only method to pass both criteria. The tree also saved time, but its 9.8% pattern reduction fell short of the declared threshold. The rare classifier paid for a fault-free simulation of every candidate up front. This made it the slowest choice at a fixed budget of 50 patterns. When the goal was to reach **half of the 857 rare faults**, it was fastest, averaging **100.4 patterns and 1.231 s**, versus **340.8 and 2.186 s** for timed random and **389.6 and 2.498 s** for input diversity. [Matched-coverage results for each pool](c1908-final.md#runtime-at-matched-coverage)

Timings are means of per-pool medians from three rotating replays on one arm64 Mac. Each final-test replay regenerated the candidates, recomputed the ranking and ran the detector. Times include topology and feature preparation where needed, scoring, ordering and the simulator calls through the actual stopping point. Only random seed 0 was timed. The 30-order coverage mean has no corresponding runtime measurement. Development labeling, model fitting and the final evaluator’s full-matrix checks were offline costs. [Timing scope and offline costs](c1908-final.md#measurement-and-reproduction)

The online saving also has to cover the cost of building a model. For an illustrative ridge deployment budget, we charged 18.50 s for obtaining the development labels once, using their measured reconstruction cost. One input-feature pass over those rows, the shared input-model tuning search and the ridge refit add about 0.26 s. At the observed saving of 0.689 s per comparable pool, recovering those specified 18.76 s would take **28 pools**. This calculation assumes fresh labels, an already selected feature set and repeated use under similar conditions. [Offline measurements](../results/c1908_freeze_v1/development.json) · [Refit costs](../results/c1908_freeze_v1/manifest.json)

## Conclusions and limits

The answer depends on the quantity being optimized. **For early discovery on c1908, the rare-fault classifier found the most distinct faults per simulation. For elapsed time to high total coverage, input-only ridge gave the largest measured saving.** On development circuits, a good count predictor could spend its first simulations rediscovering the same faults, and either random ordering or input diversity could be competitive. The held-out gains show that a ranking learned on other designs *can* transfer to a new circuit. Five pools on one new design cannot estimate how often it will transfer to other designs.

The scope is uniform input patterns, combinational ISCAS circuits and a single stuck-at fault model. Here “rare” describes frequency under the reference input distribution. The results measure software simulation effort. Production defect detection, tester time, sequential circuits and patterns produced by automatic test pattern generation would each require separate evidence.

## Verification and reproducibility

An independent Icarus Verilog simulation checked c1908 on 18 reserved inputs against healthy operation and every modeled single fault. The Python serial and deductive engines each matched all **68,706** complete output-vector comparisons. The five-pool runtime study checked all **75,000** replayed detector calls against the saved detection sets. Rebuilding the final summary from the saved pre-label rankings, masks and timing records reproduced the published JSON byte for byte. The repository records the [pre-test model manifest](../results/c1908_freeze_v1/manifest.json), [independent validation](../results/c1908_fault_validation.json) and [commands to reproduce the final experiment](c1908-final.md#measurement-and-reproduction).
