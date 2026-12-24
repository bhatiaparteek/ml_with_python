# Lab 15 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 15 notebook** — never in the file you submit, because this work must not overwrite `freq_items`, `rules` or `rules_df`. The duplicate already contains the imports, the loaded data and the transactions.

## (a) Raise the minimum support — watch the patterns thin out
Re-run the mining twice, at the class minimum confidence but higher minimum supports:
```
freq_items_15, rules_15 = apriori(transactions, minSup=0.15, minConf=0.45)
print(sum(len(s) for s in freq_items_15.values()), len(rules_15))
freq_items_20, rules_20 = apriori(transactions, minSup=0.20, minConf=0.45)
print(sum(len(s) for s in freq_items_20.values()), len(rules_20))
```
Record the itemset and rule counts at 0.15 and at 0.20, next to the class values (33 itemsets, 41 rules at 0.10). At 0.20 only one pair of items is still frequent — find it, and state its two rules and their confidences. In one sentence: what kind of pattern does a high minimum support protect you from, and what kind does it blind you to?

## (b) Raise the minimum confidence instead
Hold the minimum support at the class value and raise only the confidence bar:
```
freq_items_c, rules_c = apriori(transactions, minSup=0.10, minConf=0.70)
print(len(rules_c))
```
How many of the 41 rules survive? Check whether the Bandages → Antiseptic Cream rule from Part D is among them. In one sentence: why does raising `minConf` change the rule count but not the frequent-itemset count?

## (c) Lower the minimum support — find the hidden rule
Part E showed a pairing with lift 5.950 that the class thresholds never reported. Drop the minimum support until Apriori reports it:
```
freq_items_05, rules_05 = apriori(transactions, minSup=0.05, minConf=0.45)
print(sum(len(s) for s in freq_items_05.values()), len(rules_05))
print([r for r in rules_05 if set(r[0]) == {"Hand Sanitizer"} and set(r[1]) == {"Face Masks"}])
```
Confirm the rule now appears, with the support, and the confidence you computed by hand in Part E (the library reports the confidence; recompute the support from the itemsets if you want all three). Then count what the lower threshold cost: how many rules do you now have to read, for the same 120 baskets? In one sentence: state the trade-off a minimum support threshold is really making.
