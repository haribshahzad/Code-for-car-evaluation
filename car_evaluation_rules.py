import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)


# SETTINGS FOR THE DATABASE
SEED = 38 # This seed is repeatable
CLASSES = ["unacc", "acc", "good", "vgood"]
RARE = ["good", "vgood"] # MINORITY CLASSES
cols=["buying", "maintenance", "doors", "persons", "lug_boot", "safety", "class"]

# LOADING THE DATASET
df= pd.read_csv("car_evaluation.csv", header=None, names=cols)
print("Rows and columns of the dataset: ", df.shape)
print(df["class"].value_counts())

# 70/30 split of the dataset into training and testing sets
train, test = train_test_split(df, test_size=0.3, random_state=SEED, stratify=df["class"]) # stratify=df["class"] makes sure that the class mix is in both sets so the rare classes appear in training and testing
assert len(train)+len(test)==len(df) # Makes sure that no rows are duplicated or missing while splitting
assert not set(train.index) & set(test.index) # Uses to make sure that the training and testing sets are not overlapping 

print("\nTrain size:", len(train), "Test size:", len(test))
print("\nClass share in train:\n", train["class"].value_counts(normalize=True).round(3))
print("\nClass share in test:\n", test["class"].value_counts(normalize=True).round(3))

actual=list(test["class"])
results={}


# EVALUATION WITH SCIKIT-LEARN METRICS FUNCTIONS | ChatGPT was used to help writing this evaluation function
def evaluate(name, pred):
    """Score a list of predictions (ONE PER TEST CAR) and print the evaluation"""
    accuracy = accuracy_score(actual, pred)
    print(f"\n=={name}==\nAccuracy: {accuracy:.3f}")
    
    print(classification_report(actual, pred, labels=CLASSES, digits=3, zero_division=0))

    # Macro-F1 = average of the four F1 scores, so rare classes count as much as common ones
    macro_f1 = f1_score(actual, pred, labels=CLASSES, average="macro", zero_division=0)

    # Macro-precision = average precision over the four classes
    macro_precision = precision_score(actual, pred, labels=CLASSES, average="macro", zero_division=0)

    # Average recall on the rare classes: how many good/vgood cars did the system find?
    rare_recall = recall_score(actual, pred, labels=RARE, average="macro", zero_division=0)

    print(f"Macro-precision: {macro_precision:.3f}")
    print(f"Macro-F1: {macro_f1:.3f}\nAverage recall on rare classes (good, vgood): {rare_recall:.3f}")

    # Confusion matrix: rows = actual class, columns = predicted class
    matrix = confusion_matrix(actual, pred, labels=CLASSES)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(matrix, index=CLASSES, columns=CLASSES))

    # Safety critical error: truly unacceptable cars (first row) rated as anything better
    unsafe = int(matrix[0, 1:].sum())
    print("Unacceptable cars wrongly approved:", unsafe, "of", int(matrix[0].sum()))

    results[name] = (accuracy, macro_precision, macro_f1, rare_recall, unsafe)
    return accuracy, macro_precision, macro_f1, rare_recall, unsafe


def print_summary():
    """All systems evaluated so far, side by side."""
    print("\n== SUMMARY ==")
    print(f"{'system':30}{'accuracy':>9}{'macro-P':>9}{'macro-F1':>9}{'rare recall':>12}{'unsafe OK':>10}")
    for name, (acc, prec, f1, rare, unsafe) in results.items():
        print(f"{name:30}{acc:9.3f}{prec:9.3f}{f1:9.3f}{rare:12.3f}{unsafe:10}")



# BASELINE FOR ALWAYS PREDICTING THE MOST COMMON CLASS IN THE TRAINING DATA ("unacc")
baseline=[train["class"].mode()[0]]*len(test)
evaluate("Majority baseline", baseline)

# SYSTEM 1: HANDWRITTEN RULES (IF-ELSE)

# Rules for unacceptable cars
def handwritten(car):
    if car["safety"]=="low":
        return "unacc"

    if car["persons"]=="2":
        return "unacc"

    if (car["buying"], car["maintenance"]) in [("vhigh", "vhigh"), ("vhigh","high"), ("high", "vhigh")]:
        return "unacc"

    if car["safety"] == "med" and car["lug_boot"]=="small":
        return "unacc"

    
# Rules for acceptable, good and very good cars
    cheap = car["buying"] in ("low", "med") and car["maintenance"] in ("low", "med")
    if cheap and car["safety"] == "high" and car["lug_boot"] != "small":
        return "vgood"

    if cheap and car["safety"] == "med" and (car["buying"], car["maintenance"]) != ("med", "med"):
        return "good"

    return "acc"


system1 = list(test.apply(handwritten, axis=1))   # one prediction per test car
evaluate("System 1: handwritten rules", system1)


# SYSTEM 2: FORWARD CHAINING
RULES = [
    # cost fact, from buying and maintenance
    ({"buying": ["vhigh"], "maintenance": ["vhigh", "high"]}, ("cost", "bad")),
    ({"buying": ["high"], "maintenance": ["vhigh"]}, ("cost", "bad")),
    ({"buying": ["med"], "maintenance": ["low"]}, ("cost", "low")),
    ({"buying": ["low"], "maintenance": ["low", "med"]}, ("cost", "low")),
    ({}, ("cost", "ok")),
    # comfort fact, from persons, boot size and doors
    ({"persons": ["2"]}, ("comfort", "bad")),
    ({"persons": ["4", "more"], "lug_boot": ["big"]}, ("comfort", "high")),
    ({"persons": ["4", "more"], "lug_boot": ["med"], "doors": ["3", "4", "5more"]}, ("comfort", "high")),
    ({}, ("comfort", "ok")),
    # final rating, from the new facts and safety
    ({"safety": ["low"]}, ("rating", "unacc")),
    ({"cost": ["bad"]}, ("rating", "unacc")),
    ({"comfort": ["bad"]}, ("rating", "unacc")),
    ({"safety": ["med"], "lug_boot": ["small"]}, ("rating", "unacc")),
    ({"cost": ["low"], "comfort": ["high"], "safety": ["high"]}, ("rating", "vgood")),
    ({"cost": ["low"], "safety": ["med"]}, ("rating", "good")),
    ({}, ("rating", "acc")),
]


def forward_chain(car):
    facts = dict(car)  # start with the known facts about the car
    changed = True
    while changed:  # keep going until no rule can add a new fact
        changed = False
        for conditions, (name, value) in RULES:
            if name in facts:  # this fact is already known, skip the rule
                continue
            # the rule fires if every fact it needs has one of the allowed values
            if all(facts.get(key) in allowed for key, allowed in conditions.items()):
                facts[name] = value  # add the new fact
                changed = True
                break  # start again from the top of the rule list
    return facts["rating"]  # the final fact is the rating


system2 = [forward_chain(row) for _, row in test.iterrows()]
evaluate("System 2: Forward chaining", system2)

print_summary()

# Figures for the paper (saved as image files) | Claude (Anthropic) was used to help write this figure code
import matplotlib.pyplot as plt

names = list(results.keys())
accs = [results[n][0] for n in names]
f1s = [results[n][2] for n in names]
rares = [results[n][3] for n in names]
x = list(range(len(names)))
width = 0.25
plt.figure(figsize=(9, 5))
bars1 = plt.bar([i - width for i in x], accs, width, label="Accuracy")
bars2 = plt.bar(x, f1s, width, label="Macro-F1")
bars3 = plt.bar([i + width for i in x], rares, width, label="Rare-class recall")
for b in (bars1, bars2, bars3):
    plt.bar_label(b, fmt="%.2f")
plt.xticks(x, names)
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig("figure1_comparison.png", dpi=200)
plt.close()

matrix = confusion_matrix(actual, system1, labels=CLASSES)
plt.figure(figsize=(5, 4))
plt.imshow(matrix, cmap="Blues")
plt.xticks(range(len(CLASSES)), CLASSES)
plt.yticks(range(len(CLASSES)), CLASSES)
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        plt.text(j, i, matrix[i, j], ha="center", va="center", color="white" if matrix[i, j] > matrix.max() / 2 else "black")
plt.colorbar()
plt.tight_layout()
plt.savefig("figure2_confusion_system1.png", dpi=200)
plt.close()

matrix = confusion_matrix(actual, system2, labels=CLASSES)
plt.figure(figsize=(5, 4))
plt.imshow(matrix, cmap="Blues")
plt.xticks(range(len(CLASSES)), CLASSES)
plt.yticks(range(len(CLASSES)), CLASSES)
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        plt.text(j, i, matrix[i, j], ha="center", va="center", color="white" if matrix[i, j] > matrix.max() / 2 else "black")
plt.colorbar()
plt.tight_layout()
plt.savefig("figure3_confusion_system2.png", dpi=200)
plt.close()