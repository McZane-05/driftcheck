import math
import random
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def psi(table):  # how big the change is; table = [old counts, new counts]
	old_total=sum(table[0])
	new_total=sum(table[1])
	shares=[]
	for i in range(len(table[0])):
		o=table[0][i]/old_total or 0.0001  # count -> share; a 0 share would break the log, so it becomes 0.0001
		n=table[1][i]/new_total or 0.0001
		shares.append((n-o)*math.log(n/o))
	return sum(shares)


def number_groups(old, new):  # 10 groups of 10% of the old values each; the outer edges catch anything beyond
	edges=np.quantile(old, np.linspace(0, 1, 11))
	edges[0]=-np.inf
	edges[-1]=np.inf
	return [list(np.histogram(old, edges)[0]), list(np.histogram(new, edges)[0])]


def category_counts(old, new):  # counts every category seen in either year
	old=list(old)
	new=list(new)
	cats=sorted(set(old) | set(new))
	return [[old.count(c) for c in cats], [new.count(c) for c in cats]]


def column_tests(old_df, new_df):  # KS for number columns, chi-square for text, PSI for both
	results=[]
	for col in old_df.columns:
		old=old_df[col].dropna()
		new=new_df[col].dropna()
		if pd.api.types.is_numeric_dtype(old):
			test="KS"
			p=stats.ks_2samp(old, new).pvalue
			table=number_groups(old, new)
		else:
			test="Chi2"
			table=category_counts(old, new)
			p=stats.chi2_contingency(table).pvalue
		value=psi(table)
		results.append({"column": col, "test": test, "p_value": p, "psi": value, "changed": p<0.05 or value>0.2})
	return pd.DataFrame(results)


def to_numbers(old_df, new_df):  # old rows on top, new below; text -> yes/no columns, gaps -> median, same scale for all
	both=pd.get_dummies(pd.concat([old_df, new_df])).astype(float)
	both=both.fillna(both.median())
	return (both-both.mean())/both.std()


def classifier_test(both, n_old):  # can a model tell old rows (0) from new (1)? AUC 0.5 = no, 1 = easily
	rows=both.to_numpy()
	labels=[0]*n_old+[1]*(len(rows)-n_old)
	model=RandomForestClassifier(random_state=42)
	auc=cross_val_score(model, rows, labels, cv=5, scoring="roc_auc").mean()
	model.fit(rows, labels)
	return auc, dict(zip(both.columns, model.feature_importances_))


def mmd_test(both, n_old, size=300, shuffles=200):  # whole rows: real MMD vs MMD of random shuffles
	rows=both.to_numpy()
	random.seed(42)
	size=min(size, n_old, len(rows)-n_old)
	old_rows=rows[random.sample(range(n_old), size)]
	new_rows=rows[n_old:][random.sample(range(len(rows)-n_old), size)]
	sample=np.vstack([old_rows, new_rows])
	dist=((sample[:, None, :]-sample[None, :, :])**2).sum(axis=2)  # similarity between every pair of rows, worked out once
	sim=np.exp(-dist/np.median(dist))

	def mmd(order):
		a=order[:size]
		b=order[size:]
		return sim[np.ix_(a,a)].mean()+sim[np.ix_(b,b)].mean()-2*sim[np.ix_(a,b)].mean()

	order=list(range(2*size))
	observed=mmd(order)
	count=0
	for i in range(shuffles):
		random.shuffle(order)
		if mmd(order)>=observed:
			count+=1
	return observed, (count+1)/(shuffles+1)


def check_drift(old_file, new_file):  # the main function: reads both files, runs every test, returns the results
	old_df=pd.read_csv(old_file)
	new_df=pd.read_csv(new_file)
	common=[c for c in old_df.columns if c in new_df.columns]
	old_df=old_df[common]
	new_df=new_df[common]

	table=column_tests(old_df, new_df)
	both=to_numbers(old_df, new_df)
	auc, importance=classifier_test(both, len(old_df))
	mmd_value, mmd_p=mmd_test(both, len(old_df))

	summary={
		"columns_changed": int(table["changed"].sum()),
		"columns_total": len(table),
		"classifier_auc": auc,
		"classifier_changed": auc>0.6,
		"mmd": mmd_value,
		"mmd_p": mmd_p,
		"mmd_changed": mmd_p<0.05,
		"importance": importance,
	}
	return table, summary


if __name__=="__main__":  # quick demo on the example files
	table, summary=check_drift("reference.csv", "current.csv")
	print(table.round(4).to_string(index=False))
	print()
	print(summary["columns_changed"], "of", summary["columns_total"], "columns changed")
	print("Domain classifier AUC:", round(summary["classifier_auc"], 3), "| changed:", summary["classifier_changed"])
	print("MMD p-value:", round(summary["mmd_p"], 4), "| changed:", summary["mmd_changed"])
