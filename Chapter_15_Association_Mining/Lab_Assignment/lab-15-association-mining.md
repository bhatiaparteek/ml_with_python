# Lab 15 — Association Mining: What Do Pharmacy Customers Buy Together?

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 15 — Association Mining
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `pharmacy_baskets_lab15.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 15

## The case
A pharmacy chain wants to understand which of its over-the-counter products customers buy together, so it can place products sensibly on shelves and design honest bundle offers. You are given the contents of a set of shopping baskets from one store. Your job: use the Apriori algorithm, exactly as the book's chapter does, to find the frequent itemsets in these baskets and the association rules they support — and then judge, honestly, which of those rules are strong enough to act on and which only look strong.

## Dataset card
- **File:** `pharmacy_baskets_lab15.csv`.
- **Format:** the file has **no header row**. One row = one basket (one customer's single visit). Each row lists the items in that basket, one item per column; baskets hold different numbers of items, so shorter rows are padded with empty cells. The widest basket has 6 items, so the file has 6 columns.
- **Items:** 16 over-the-counter products (Paracetamol, Cough Syrup, Throat Lozenges, Nasal Spray, Antihistamine Tablets, Vitamin C, Vitamin D, Zinc Tablets, Herbal Tea, Hand Sanitizer, Face Masks, Thermometer, Bandages, Antiseptic Cream, Electrolyte Sachets, Lip Balm). Each item appears at most once in a basket — a basket records *whether* the item was bought, not how many.
- **Source:** a teaching dataset created for this lab pack, simulated from realistic pharmacy buying patterns so that every class works with identical data. It represents one store and one season.
- **Limitations:** because the data is simulated and covers one store, the rules you find are for learning the method — they are not a merchandising plan for any real pharmacy.

## Learning outcomes
After completing this lab, you can:
1. Load a header-less transaction file with pandas and turn it into the list-of-baskets format the Apriori algorithm expects, handling the padding correctly.
2. Compute the support of single items and of a pair of items directly from the baskets, and say in plain words what support means.
3. State the Apriori principle — an itemset can be frequent only if all of its subsets are frequent — and explain why it makes the search feasible.
4. Run the `apriori` function from the `apriori_python` library (the library the book's chapter uses) with chosen minimum support and minimum confidence values.
5. Turn the library's rules into a table carrying support, confidence and lift for every rule, computing support and lift yourself from the basket counts.
6. Judge a rule on all three measures together — including recognising a rule whose confidence looks strong only because its consequent is itself very common, appearing in a large share of all baskets, and a strong association the algorithm never reports because its support is too low.

## Prerequisites
You should already know: what a data table is; how to count occurrences and turn counts into proportions; and the idea of a set of items. If any of this is new, first review the data-handling chapter of the book (Chapter 4). Everything else — transactions, itemsets, support, confidence, lift and the Apriori principle — is introduced in the steps.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `pharmacy_baskets_lab15.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib jupyter`, plus the library the book's chapter uses: `pip install apriori_python`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**Installing the Apriori library (both options).** In Colab, run this in a cell before anything else, exactly as the book's chapter does: `!pip install apriori_python`. Locally, if you installed it with the command above, you can skip that cell. You need to do this once per Colab session.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("pharmacy_baskets_lab15.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab15_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

## Part A — Explore the data (25 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, `from collections import Counter`, and `from apriori_python import apriori`. *(5 marks)*
2. Load the data with `dataset = pd.read_csv("pharmacy_baskets_lab15.csv", header=None)` — the `header=None` matters: the file has no header row, so the first basket is data, not column names. Display the first 5 rows with `print(dataset.head())` and print the shape with `print(dataset.shape)`, and write the shape in your Part A answers cell. Self-check: the shape must show 120 rows and 6 columns — if it does not, you have loaded the wrong file; stop and fix that first. Notice the `NaN` values in the printed rows: those are the padding in shorter baskets, and step 3 deals with them. *(5 marks)*
3. Build the transaction list with exactly this code:
```python
transactions = []
for i in range(len(dataset)):
    transactions.append([str(v) for v in dataset.values[i] if pd.notna(v)])
```
Then print the number of baskets with `print(len(transactions))` and the first basket with `print(transactions[0])`. Self-check: the count must be 120, the first basket must be `['Bandages', 'Face Masks']`, and no basket may contain the value `'nan'` — if it does, a padding cell has leaked in as a fake item, and every later count will be wrong. *(5 marks)*
4. Count how often each item appears: `item_counts = Counter(item for basket in transactions for item in basket)`. Print the five most common items with `print(item_counts.most_common(5))` and print how many different items there are with `print(len(item_counts))`, and write both in your Part A answers cell. Self-check: 16 different items. *(5 marks)*
5. Draw a bar chart of all 16 item counts with exactly this code: `plt.bar(item_counts.keys(), item_counts.values())`, `plt.xlabel('Item')`, `plt.ylabel('Baskets containing the item')`, `plt.title('Item counts across 120 baskets')`, `plt.xticks(rotation=45, ha='right')`, `plt.tight_layout()`, `plt.show()`. *(3 marks)*
6. **Write in your Part A answers cell (2–3 sentences)** *(2 marks)*: Which item appears in the most baskets, and in what share of all 120 baskets? Why is a very common item a warning sign for later: what will happen to rules that point *to* that item?

## Part B — Support, computed by hand (15 marks)
1. Build the support of every single item — the share of baskets containing it — with exactly this code: `item_support = {item: count / len(transactions) for item, count in item_counts.items()}`. Print how many entries the dictionary has with `print(len(item_support))`. *(5 marks)*
2. Print the supports of three named items, formatted to 3 decimal places, with exactly this line: `print(f"{item_support['Vitamin C']:.3f} {item_support['Cough Syrup']:.3f} {item_support['Lip Balm']:.3f}")`. Then count the baskets containing **both** Cough Syrup and Throat Lozenges: `cs_tl_count = sum(1 for basket in transactions if {'Cough Syrup', 'Throat Lozenges'}.issubset(basket))`, print it with `print(cs_tl_count)`, and print the pair's support with `print(f"{cs_tl_count / len(transactions):.3f}")`. *(5 marks)*
3. This lab's class minimum support is **0.10** — an itemset is *frequent* if it appears in at least 10% of the baskets (at least 12 of the 120). Build the frequent single items with `frequent_singles = [item for item, s in item_support.items() if s >= 0.10]` and print how many there are with `print(len(frequent_singles))`. In your Part B answers cell, name the items that do **not** reach 0.10. *(2 marks)*
4. **Write in your Part B answers cell (2–3 sentences):** *(3 marks)* The **Apriori principle** says: if an itemset is frequent, every subset of it must also be frequent. Using that principle, explain why no itemset containing Hand Sanitizer and Face Masks together can ever be frequent in this data — and why that fact saves the algorithm a great deal of counting.

## Part C — Run Apriori (20 marks)
1. Run the algorithm with the class thresholds — minimum support 0.10, minimum confidence 0.45 — with exactly this call: `freq_items, rules = apriori(transactions, minSup=0.10, minConf=0.45)`. `freq_items` is a dictionary whose keys are itemset sizes and whose values are the frequent itemsets of that size; `rules` is a list in which each rule is `[antecedent, consequent, confidence]`, with the antecedent and consequent as sets of items. *(5 marks)*
2. Count the frequent itemsets: `n_freq_total = sum(len(s) for s in freq_items.values())`, print it with `print(n_freq_total)`, then print the count for each size with `for size in sorted(freq_items): print(size, len(freq_items[size]))`. Write the total and the three size counts in your Part C answers cell. Self-check: the size-1 count must equal the number of frequent singles you found by hand in Part B step 3 — if it does not, one of the two computations is wrong; find out which before going on. *(5 marks)*
3. Print the number of rules with `print(len(rules))` and write it in your Part C answers cell. *(2 marks)*
4. **Write in your Part C answers cell (2–3 sentences):** *(4 marks)* The two thresholds filter different things. State what `minSup` filters and what `minConf` filters. Then predict: if `minSup` rose from 0.10 to 0.20, would the number of rules rise or fall — and why? (Part D step 7 and the extension let you test predictions of this kind.)
5. **Write in your Part C answers cell (2–3 sentences):** *(4 marks)* Part D will show you the rule {Bandages} → {Antiseptic Cream} with confidence 0.722. Before you see it: state precisely what that confidence claims about baskets that contain Bandages — and one thing it does **not** claim, which students often mistake it for.

## Part D — Evaluate the rules honestly (25 marks)
1. The library reports only confidence for each rule, so build the full table yourself. First define a counting helper with exactly this code:
```python
def basket_count(itemset):
    s = set(itemset)
    return sum(1 for basket in transactions if s.issubset(basket))
```
Then build the table with exactly this code:
```python
rows = []
for antecedent, consequent, confidence in rules:
    union = set(antecedent) | set(consequent)
    rows.append({
        "Antecedent": ", ".join(sorted(antecedent)),
        "Consequent": ", ".join(sorted(consequent)),
        "Support": basket_count(union) / len(transactions),
        "Confidence": confidence,
        "Lift": confidence / (basket_count(consequent) / len(transactions)),
    })
rules_df = pd.DataFrame(rows)
```
Print the table's shape with `print(rules_df.shape)` — it must show 41 rows and 5 columns. Note the definitions you have just used: a rule's **support** is the share of *all* baskets containing the antecedent and consequent together; its **lift** is its confidence divided by the consequent's own support — how much more often the consequent appears in antecedent baskets than in baskets in general. *(3 marks)*
2. Examine one rule closely: the first-aid pairing. Select its row with `bandages_row = rules_df[(rules_df["Antecedent"] == "Bandages") & (rules_df["Consequent"] == "Antiseptic Cream")]`, then take the three values out with `rule_sup = float(bandages_row["Support"].iloc[0])`, `rule_conf = float(bandages_row["Confidence"].iloc[0])` and `rule_lift = float(bandages_row["Lift"].iloc[0])`, and print them formatted to 3 decimal places: `print(f"{rule_sup:.3f} {rule_conf:.3f} {rule_lift:.3f}")`. Write the three printed values in your Part D answers cell. *(6 marks)*
3. **Write one sentence per measure in your Part D answers cell**, in plain words a pharmacy manager would understand, for the Bandages → Antiseptic Cream rule: (i) what the support means; (ii) what the confidence means; (iii) what the lift means. *(6 marks)*
4. Draw the five strongest rules by lift as a bar chart. First build the top five with `top5 = rules_df.sort_values("Lift", ascending=False).head(5)`, then plot with exactly this code: `plt.barh(top5["Antecedent"] + " -> " + top5["Consequent"], top5["Lift"])`, `plt.xlabel('Lift')`, `plt.title('Top 5 rules by lift')`, `plt.tight_layout()`, `plt.show()`. *(4 marks)*
5. Now look at the rules pointing at the most common item. Select them with `vitc_rules = rules_df[rules_df["Consequent"] == "Vitamin C"]`, print how many there are with `print(len(vitc_rules))`, and print the largest lift among them with `print(f"{vitc_rules['Lift'].max():.3f}")`. **Write one sentence:** several of these rules have confidence above 0.5 — one is above 0.7 — yet not one has a lift above the value you just printed. Why not? *(3 marks: code 2, sentence 1)*
6. **Write 3–4 sentences:** The store manager asks: "Should I put Bandages and Antiseptic Cream side by side on the shelf, and offer them as a bundle?" Answer using the evidence: the rule's support (in how many of the 120 baskets the pairing actually occurs — how much business this is), its confidence, its lift, and the size of the dataset (so these numbers would move if a different set of baskets were collected). End with a clear verdict — do it, or not yet. *(3 marks)*
7. **Your personal threshold:** repeat the mining with a minimum support that depends on your student ID, so your submission has its own numbers. Take the last two digits of your student ID as a number from 0 to 99, divide it by 7 and keep the **remainder** (0–6), and read your minimum support from this table: remainder 0 → 0.05 · 1 → 0.06 · 2 → 0.07 · 3 → 0.08 · 4 → 0.09 · 5 → 0.11 · 6 → 0.12. (Example: an ID ending in 20 gives 20 = 2 × 7 + 6, remainder 6, so your minimum support is 0.12. If your ID does not end in two digits, ask your instructor for your number before you start.) Then run, with fresh variable names so nothing from Parts C–D is overwritten: `min_sup_p = <your value from the table>`, `freq_items_p, rules_p = apriori(transactions, minSup=min_sup_p, minConf=0.45)`, `n_freq_p = sum(len(s) for s in freq_items_p.values())`, `n_rules_p = len(rules_p)`, and print all three with `print(min_sup_p, n_freq_p, n_rules_p)`. Write the three values in your answers cell. **Leave the original `freq_items`, `rules` and `rules_df` untouched — Part E and the grader use them.** **One sentence:** compared with the class thresholds, did your threshold find more patterns or fewer, and why does the direction make sense? *(0 marks — required. It gives your submission its own numbers, which your instructor can check against the student ID in your file name.)*

## Part E — Apply and critique (15 marks)
1. From Parts B–C you have the number of baskets and the two class thresholds. Write all three, and the size of the largest frequent itemset, in your Part E answers cell. *(1 mark)*
2. A buyer asks: "When a basket contains Cough Syrup, what else is it most likely to contain?" Answer from your rule table. Select the rules whose antecedent is exactly Cough Syrup with `cs_rules = rules_df[rules_df["Antecedent"] == "Cough Syrup"]`, print how many there are with `print(len(cs_rules))`, then take the one with the highest confidence: `cs_best = cs_rules.loc[cs_rules["Confidence"].idxmax()]`, and print it with `print(cs_best["Consequent"], f"{cs_best['Confidence']:.3f}")`. Write the count, the consequent and the confidence in your Part E answers cell. *(4 marks)*
3. Now test a pairing the algorithm never reported. A student claims: "Hand Sanitizer and Face Masks go together — check the baskets." Compute the three measures for the rule {Hand Sanitizer} → {Face Masks} by hand, from the transactions: `hs_fm_count = basket_count({"Hand Sanitizer", "Face Masks"})`, `hs_fm_support = hs_fm_count / len(transactions)`, `hs_fm_confidence = hs_fm_count / basket_count({"Hand Sanitizer"})`, `hs_fm_lift = hs_fm_confidence / (basket_count({"Face Masks"}) / len(transactions))`, then print them with `print(f"{hs_fm_support:.3f} {hs_fm_confidence:.3f} {hs_fm_lift:.3f}")`. Write the three printed values in your Part E answers cell. *(4 marks)*
4. **Write 4–5 sentences:** (i) The rule {Cough Syrup} → {Vitamin C} sits in your Part D table with confidence 0.515. Using its lift from the table and Vitamin C's overall support from Part B, explain why that confidence overstates how strongly the two items are associated. (ii) The pairing you computed in step 3 has the highest lift of anything you have seen in this lab — higher than every rule in the table — yet Apriori never reported it. Explain why, naming the exact threshold it fails and the count behind it. (iii) Should the pharmacy act on the step-3 pairing anyway (shelf placement or a bundle)? Give a verdict and the evidence that decides it. *(6 marks)*

## Deliverables (submit on Canvas)
- One file: `Lab15_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission missing the Part D step 7 personal threshold is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded with `header=None`; first rows and shape (120 × 6) shown | Minor omission that does not block later parts | Data not loaded, header row eaten as data, or wrong file |
| A3–A4: Transactions and item counts | 10 | Transaction list built with the padding handled (120 baskets, no `'nan'` item); item counts correct; five most common items and the count of distinct items (16) shown | Transactions built but counts incomplete, or padding handled with a minor flaw that changes no count | `'nan'` counted as an item, or baskets missing |
| A5–A6: Count chart and judgement | 5 | Labelled bar chart of all 16 item counts (3); written judgement names the most common item, its share of baskets, and why rules pointing to it need care (2) | Plot or judgement missing or generic | Neither |
| B: Support by hand | 15 | Steps 5/5/2/3 — support dictionary over all 16 items (5); the three named supports and the Cough Syrup–Throat Lozenges pair count and support printed (5); frequent singles counted (13) with the three excluded items named (2); Apriori principle applied correctly to the Hand Sanitizer–Face Masks case (3) | Supports correct but a print or the excluded items missing | Supports wrong, or computed from a different denominator |
| C: Running Apriori | 20 | Steps 5/5/2/4/4 — exact `apriori` call with the class thresholds (5); frequent itemsets counted in total (33) and by size (13/16/4), agreeing with the Part B hand count (5); rule count printed (41) (2); the two thresholds' different roles and the effect of raising `minSup` explained (4); confidence read precisely, without confusing it with support (4) | Run correct but a count or a written item missing or superficial | Different thresholds, a different library, or itemsets that disagree with Part B unexplained |
| D: The rules table and one rule in depth | 15 | Rules table built as specified with support, confidence and lift for all 41 rules (3); the Bandages → Antiseptic Cream row's three values correct to 3 decimals (6); three correct plain-words sentences, one per measure (6) | Table built but the examined rule's values wrong, or sentences quote numbers without meaning | Table absent, or lift computed against the wrong denominator |
| D: Strongest rules, Vitamin C rules, manager answer | 10 | Top-5-by-lift chart drawn from the table (4); Vitamin C rules counted (6) with their largest lift printed and the low-lift explanation given (3: code 2, sentence 1); manager answer uses support as a basket count, confidence, lift, and the 120-basket caveat, ending in a verdict (3) | One element missing or superficial | No chart, no Vitamin C check, or a verdict based on confidence alone |
| E: Application and critique | 15 | Baskets, thresholds and largest itemset size stated (1); Cough Syrup rules selected and the best consequent found (4); the unreported pairing's three measures computed by hand (4); critique explains the flattering confidence via the consequent's base rate, names the support threshold the strong pairing fails, and gives an evidence-based verdict on acting on it (6) | Computations done but the critique generic, or the failed threshold not named | Second computation missing, or critique based on confidence alone |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B: support dictionary 5 + named prints and pair count 5 + frequent singles 2 + principle 3) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The personal-threshold step (Part D step 7) carries no marks but is required: a submission without it is returned unmarked.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
