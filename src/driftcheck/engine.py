import math                                                   # basic maths tools; we need math.log for PSI
import random                                                 # random picks and shuffles, used by MMD
import numpy as np                                            # fast maths on whole lists and tables of numbers
import pandas as pd                                           # reads CSV files and handles tables (DataFrames)
from scipy import stats                                       # ready-made KS and chi-square tests
from sklearn.ensemble import RandomForestClassifier           # the model that guesses old vs new
from sklearn.model_selection import cross_val_score           # the "fair exam" that grades the model


def psi(table):                                               # PSI: how big is the change? table = [old counts, new counts]
	shares=[]                                                 # empty list; one result per group goes in here
	for i in range(len(table[0])):                            # repeat once for every group (table[0] is the old row)
		o=table[0][i]/sum(table[0])                           # old share of this group (count / total), e.g. 3/5 = 0.6
		n=table[1][i]/sum(table[1])                           # new share of this group
		if o==0:                                              # a share of 0 would break log and division...
			o=0.0001                                          # ...so replace it with a tiny number
		if n==0:                                              # same safety fix for the new share
			n=0.0001
		shares.append((n-o)*math.log(n/o))                    # the PSI formula for this one group, added to the list
	return sum(shares)                                        # add all groups together: that total is the PSI


def number_groups(old, new):                                  # turns a number column into counts per group, so PSI can use it
	edges=np.quantile(old, np.linspace(0, 1, 11))             # 11 cut points that split the OLD values into 10 groups of 10% each
	edges[0]=-np.inf                                          # first group starts at minus infinity: catches anything smaller
	edges[-1]=np.inf                                          # last group ends at plus infinity: catches anything bigger
	return [list(np.histogram(old, edges)[0]), list(np.histogram(new, edges)[0])]   # count old and new values in each group


def category_counts(old, new):                                # turns a text column (like region) into counts per category
	cats=sorted(set(old) | set(new))                          # every category seen in either year, no repeats, alphabetical
	return [[list(old).count(c) for c in cats], [list(new).count(c) for c in cats]]   # count each category, old row then new row


def column_tests(old_df, new_df):                             # checks every column one by one
	results=[]                                                # empty list; one dictionary of results per column
	for col in old_df.columns:                                # repeat for every column name
		old=old_df[col].dropna()                              # this column's old values, with empty cells removed
		new=new_df[col].dropna()                              # this column's new values, with empty cells removed
		if pd.api.types.is_numeric_dtype(old):                # is it a number column?
			test="KS"                                         # yes: use the KS test
			p=stats.ks_2samp(old, new).pvalue                 # run KS and keep the p-value (chance it's just luck)
			table=number_groups(old, new)                     # make group counts for PSI
		else:                                                 # no: it's a text column
			test="Chi2"                                       # use the chi-square test
			table=category_counts(old, new)                   # count each category in both years
			p=stats.chi2_contingency(table).pvalue            # run chi-square and keep the p-value
		value=psi(table)                                      # how big the change is
		results.append({"column": col, "test": test, "p_value": p, "psi": value, "changed": p<0.05 or value>0.2})   # save this column's results; changed if either test says so
	return pd.DataFrame(results)                              # turn the list of dictionaries into a neat table


def to_numbers(old_df, new_df):                               # prepares the data for the two whole-table tests
	both=pd.concat([old_df, new_df])                          # stack old rows on top, new rows below, in one table
	both=pd.get_dummies(both).astype(float)                   # text columns become yes/no columns (region_Beirut = 1 or 0); all numbers become decimals
	both=both.fillna(both.median())                           # fill empty cells with the column's middle value
	both=(both-both.mean())/both.std()                        # put every column on the same scale (centre on 0, same spread)
	return both                                               # give back the prepared table


def classifier_test(both, n_old):                             # can a model tell old rows from new rows? n_old = how many old rows
	rows=both.to_numpy()                                      # turn the table into a plain grid of numbers
	labels=[0]*n_old+[1]*(len(rows)-n_old)                    # answer key: 0 for each old row, 1 for each new row
	model=RandomForestClassifier(random_state=42)             # create the guessing model; 42 makes results repeat exactly
	auc=cross_val_score(model, rows, labels, cv=5, scoring="roc_auc").mean()   # fair exam in 5 rounds, average grade (0.5 = coin flip, 1 = perfect)
	model.fit(rows, labels)                                   # now train on everyone, so we can ask what it relied on
	importance=dict(zip(both.columns, model.feature_importances_))   # pair each column name with how much the model used it
	return auc, importance                                    # give back the grade and the importance per column


def mmd_test(both, n_old, size=300, shuffles=200):            # did the rows change as a whole? size = rows per year, shuffles = random tries
	rows=both.to_numpy()                                      # plain grid of numbers
	random.seed(42)                                           # same random choices every run
	size=min(size, n_old, len(rows)-n_old)                    # use 300 per year, or fewer if a file is smaller
	old_rows=rows[random.sample(range(n_old), size)]          # pick 300 different old rows at random
	new_rows=rows[n_old:][random.sample(range(len(rows)-n_old), size)]   # pick 300 different new rows at random
	sample=np.vstack([old_rows, new_rows])                    # stack them: old first, then new (600 rows)
	dist=((sample[:, None, :]-sample[None, :, :])**2).sum(axis=2)   # distance between every pair of rows, all at once (600 x 600 grid)
	sim=np.exp(-dist/np.median(dist))                         # turn distances into similarity: 1 = identical, near 0 = very different

	def mmd(order):                                           # MMD for a given order of the 600 rows
		a=order[:size]                                        # first 300 positions = group A
		b=order[size:]                                        # last 300 positions = group B
		return sim[np.ix_(a,a)].mean()+sim[np.ix_(b,b)].mean()-2*sim[np.ix_(a,b)].mean()   # A-with-A + B-with-B - 2 x A-with-B

	order=list(range(2*size))                                 # [0, 1, ..., 599]: the real order (old first, then new)
	observed=mmd(order)                                       # the real MMD
	count=0                                                   # how many random splits look at least as different
	for i in range(shuffles):                                 # repeat 200 times
		random.shuffle(order)                                 # mix the rows randomly
		if mmd(order)>=observed:                              # is this random split as different as the real one?
			count+=1                                          # if yes, count it
	return observed, (count+1)/(shuffles+1)                   # give back the real MMD and the p-value (+1 counts the real data as a try)


def check_drift(old_file, new_file):                          # the boss function: runs everything on two CSV files
	old_df=pd.read_csv(old_file)                              # read the old file into a table
	new_df=pd.read_csv(new_file)                              # read the new file into a table
	common=[c for c in old_df.columns if c in new_df.columns] # columns that exist in both files
	old_df=old_df[common]                                     # keep only those columns in the old table
	new_df=new_df[common]                                     # and in the new table

	table=column_tests(old_df, new_df)                        # KS / chi-square + PSI for every column
	both=to_numbers(old_df, new_df)                           # prepare numbers for the whole-table tests
	auc, importance=classifier_test(both, len(old_df))        # run the domain classifier
	mmd_value, mmd_p=mmd_test(both, len(old_df))              # run MMD

	summary={                                                 # pack the whole-table results into one dictionary
		"columns_changed": int(table["changed"].sum()),       # how many columns were flagged (True counts as 1)
		"columns_total": len(table),                          # how many columns were checked
		"classifier_auc": auc,                                # the classifier's grade
		"classifier_changed": auc>0.6,                        # True if over 0.6
		"mmd": mmd_value,                                     # the real MMD number
		"mmd_p": mmd_p,                                       # MMD p-value
		"mmd_changed": mmd_p<0.05,                            # True if under 0.05
		"importance": importance,                             # which columns gave the new data away
	}
	return table, summary                                     # hand back both; nothing is printed here


if __name__=="__main__":                                      # only runs when you type: python engine.py
	table, summary=check_drift("reference.csv", "current.csv")   # run on the example files
	print(table.round(4).to_string(index=False))              # print the per-column table, rounded to 4 decimals
	print()                                                   # empty line
	print(summary["columns_changed"], "of", summary["columns_total"], "columns changed")   # e.g. "2 of 4 columns changed"
	print("Domain classifier AUC:", round(summary["classifier_auc"], 3), "| changed:", summary["classifier_changed"])   # classifier result
	print("MMD p-value:", round(summary["mmd_p"], 4), "| changed:", summary["mmd_changed"])   # MMD result
