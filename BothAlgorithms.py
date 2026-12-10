import pandas as pd #importing the toolbox to work easily with tables
from sklearn.model_selection import train_test_split #importing the toolbox to divide the table into piles
import matplotlib.pyplot as plt #to plot confusion matrix


df = pd.read_csv("credit_risk_dataset.csv") #turning the table into a dataframe
df = df.drop_duplicates() #deleting repeated rows
df = df[df["person_age"] <= 100] #keeping valid ages only
df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)] #keeping employement length to 60 years or less and keeping the blank values too


train, test = train_test_split(df, test_size=0.2, stratify=df["loan_status"], random_state=42) #splitting 20% of the rows into test and 80% into train by keeping the percentage of defaulters the same


train, test = train.copy(), test.copy()
for col in ["person_emp_length", "loan_int_rate"]: #filling in blank values with the median of the columns
    median = train[col].median()
    train[col] = train[col].fillna(median)
    test[col] = test[col].fillna(median)


def check(actual, predicted):
    tg = sum((a == 1 and p == 1) for a, p in zip(actual, predicted)) #pairs the list and goes through each, figures if the guess and the actual was a default
    fa = sum((a == 0 and p == 1) for a, p in zip(actual, predicted)) #false alarm, where the robot said default, but the borrower repaid
    am = sum((a == 1 and p == 0) for a, p in zip(actual, predicted)) #a miss, the robot said repaid but the borrower defaulted
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual) #calculating the share of the borrowers where the prediction was right
    precision = tg / (tg + fa) if tg + fa else 0 #calculating the precision
    recall = tg / (tg + am) if tg + am else 0 
    pr = 2 * precision * recall / (precision + recall) if precision + recall else 0 #blending precision and recall 
    return f"accuracy={accuracy:.2f}  precision={precision:.2f}  recall={recall:.2f}  f1={pr:.2f}" #returns the finished text upto 2 decimal points for each values




#Algorithm 1 :Forward Chaining
feature_rules = [
    ("F1", lambda f: f["loan_grade"] in "DEFG",             ("grade", "poor")), #Creating a rule that adds the label poor if the test is true
    ("F2", lambda f: f["loan_grade"] in "ABC",              ("grade", "ok")), #The label is ok for the grade A,B, or C
    ("F3", lambda f: f["loan_percent_income"]>= 0.30,      ("burden", "high")), #if the loan is 30% or more than the income the burden is given the value high
    ("F4", lambda f: f["person_home_ownership"] in ("RENT", "OTHER"), ("housing", "unstable")), #Adds the label housing= unstable if the house is rented/other.
]
#Creating rules that give verdicts
decision_rules = [
    ("D1", lambda f: f.get("grade") == "poor" and f.get("burden") == "high", "DEFAULT", 90), #if the grade is poor and the burden is high, the verdict is default and the priority= 90
    ("D2", lambda f: f.get("burden") == "high" and f.get("housing") == "unstable", "DEFAULT", 80),#high burden and unstable housing= default
    ("D3", lambda f: f.get("grade")== "poor", "DEFAULT", 70), #poor grade= default but the priority= 70
    ("D4", lambda f: f.get("grade")== "ok","REPAY",60)
]


def forward_chain(borrower):
    facts = dict(borrower) #copying the details into a dictionary to use as a working memory
    
    for name, test, (key,value) in feature_rules: #looping using the feature rules
        if test(facts):
            facts[key] = value #adding the labels
    #creating a list after going through every decision rule and collecting the ones whose test is true.
    fired = [(prio, verdict) for name, test, verdict, prio in decision_rules if test(facts)]  #the priority is stored first then the verdict
    if not fired: #if no rule is applied then 0 is returned
        return 0                                
    verdict = max(fired)[1] #picks the pair with the higest priority                   
    return 1 if verdict == "DEFAULT" else 0 #the verdict is 1 for defaults.


expert_predictions = [forward_chain(row) for row in test.to_dict("records")] #converts the test table into dictionary and collects all the 0s and 1s into a list    
print("EXPERT SYSTEM ", check(test["loan_status"].tolist(), expert_predictions)) #the real answers are converted into a list and then compared with the expert predictions using the check function.

#Algorithm 2 :Rule Induction
def make_conditions(data):
   conds = []
   
   for col in data.columns.drop("loan_status"): #looping through every column except the real answers
        if data[col].dtype == object or str(data[col].dtype).startswith("str"): #checks whether the column holds text
            conds += [(col, "==", v) for v in data[col].unique()] #making a yes/no question to each word so that identical tests don't come
        else:
            for q in [0.1, 0.25, 0.5, 0.75, 0.9]: #how far along the sorted values
                t = data[col].quantile(q) #the cut off value for the current position
                conds += [(col, "<=", t), (col, ">", t)] #the result is either at most t or more than t
   return conds #returns the finished text
 


def mask(data, cond):
    col, op, val = cond #unpacking the column, operator and value of a test
    return (data[col] == val) if op == "==" else (data[col] <= val) if op == "<=" else (data[col] > val) #picking the right comparison using if/else and returning a column of TRUE/FALSE called mask


def learn_one_rule(data, conds, max_len=3, min_cover=32): #creating a single rule
    rule, covered = [], pd.Series(True, index=data.index) #starting an empty rule column that covers everyone
    for _ in range(max_len): #upto max_len times adding one condition each time
        best, best_score = None, -1 #holds the best test, starting with nothing
        for c in conds: #tries every condition
            if c in rule: #skipping any test that is already in the rule
                continue
            m = covered & mask(data, c) #adding the borrowers who are covered with the ones that passed the new tests
            n, de = m.sum(), data.loc[m, "loan_status"].sum() #picking the answer column for the covered rows and finding the borrowers that are covere(n) and are defaulters (de)
            if de < min_cover: #skipping any test backed by less than 32 defaulters
                continue
            score = (de+1) / (n+2)  #using Laplace-corrected precision
            if score > best_score:    #storing the test, if it beats the best score
                best, best_score = c, score 
        if best is None: 
            break #stop adding conditions
        rule.append(best) #adding the test to the rule
        covered &= mask(data, best) #finds the borrowers the new rule covers
    return rule #the finished rule is a list of tests


def learn_rules(data, min_precision=0.5, max_rules=40): #defining a function. Keeping rules that are atleast 60% precise and the max number of rules are 20.
    conds, rules, remaining = make_conditions(data), [], data.copy() #setting up the variables
    while len(rules) < max_rules: #keeps looping until there are 20 rules or until no good rules are found
        rule = learn_one_rule(remaining, conds) #to learn one rule on the borrowers left
        if not rule:  #stop if nothing is found
            break
        m = pd.Series(True, index=remaining.index) #finding which borrowers the finished rule covers and the condition
        for c in rule:
            m &= mask(remaining, c)
        precision = remaining.loc[m, "loan_status"].mean() #finding out the proportion of borrowers that defaulted
        if precision < min_precision: #stop learning the rule if it does not meet the min precision category
            break
        rules.append(rule) #keeping the learned the rules
        remaining = remaining[~m] #remove the borrowers that the rule covered
    return rules


def predict(rules, data):
    pred = pd.Series(0, index=data.index) #starting every borrowers at repaid prediction(0)
    for rule in rules:
        m = pd.Series(True, index=data.index)
        for c in rule:
            m &= mask(data, c) #finding which borrowers passed all its conditions for each learned rule
        pred[m] = 1 #borrowers that match any rule end up as 1, default
    return pred.tolist() #returns the guesses as a list


rules = learn_rules(train) #it learns the rules from the training pile only 

def counts(actual, predicted): #calculating all kinds of guesses
    tg = sum((a == 1 and p == 1) for a, p in zip(actual, predicted)) #caught defaulters
    fa = sum((a == 0 and p == 1) for a, p in zip(actual, predicted))#false alarms
    am = sum((a == 1 and p == 0) for a, p in zip(actual, predicted)) #a miss
    cr = sum((a == 0 and p == 0) for a, p in zip(actual, predicted)) #correct repay guesses
    return tg, fa, am, cr


def plot_matrix(actual, predicted, title, filename): #plotting the confusion matrix as a real chart
    tg, fa, am, cr = counts(actual, predicted)
    matrix = [[cr, fa], [am, tg]]
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Repay", "Default"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Repaid", "Defaulted"])
    ax.set_xlabel("Predicted by the system"); ax.set_ylabel("What actually happened")
    ax.set_title(title)
    biggest = max(max(row) for row in matrix)
    for i in range(2):
        row_total=sum(matrix[i])
        for j in range(2):
            colour = "white" if matrix[i][j] > biggest / 2 else "black" #changing colours of the matrix to distinguish
            ax.text(j, i, f"{matrix[i][j]}\n({matrix[i][j] / row_total:.1%} of row)",
                ha="center", va="center", color=colour, fontsize=10)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
actual = test["loan_status"].tolist() #real answers for the test pile
plot_matrix(actual, expert_predictions, "Expert system", "confusion_expert.png")
plot_matrix(actual, predict(rules, test), "Rule induction", "confusion_induction.png")

print("RULE INDUCTION ", check(test["loan_status"].tolist(), predict(rules, test))) #predicts for the test pile and compares with the real answer and print the scores
print("Number of rules:",len(rules))
print("\nRules learned:")
for i, r in enumerate(rules, 1): #looping through the rules from 1, i= rule number and r= rule
    #printing the rule in readable form
    print(f"R{i}: IF " + " AND ".join(f"{c} {o} {v if isinstance(v, str) else round(v, 2)}" for c, o, v in r) + " THEN DEFAULT") #the conditions are joined the isinstance prints thetext as it is while rounding off the number to 2 decimal points

